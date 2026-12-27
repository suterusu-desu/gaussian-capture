"""Independent geometric checks for a rigid capture.

All pixels use the same centre convention as K. Tracks have shape (V, P, 2).
An unavailable observation is a pair of NaNs. For independent validation, keep
entire tracks and camera rows out of every fit that they will be used to test.
"""

from __future__ import annotations

import numpy as np


def _calibration(W, K):
    extrinsic = np.asarray(W, dtype=float)
    if (
        extrinsic.ndim != 3
        or not len(extrinsic)
        or extrinsic.shape[1:] not in ((3, 4), (4, 4))
    ):
        raise ValueError("Expected world-to-camera poses of shape (V,3,4) or (V,4,4)")
    r = extrinsic[:, :3, :3]
    if (
        not np.isfinite(extrinsic).all()
        or not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-4)
        or (np.linalg.det(r) < 0).any()
        or (
            extrinsic.shape[1] == 4
            and not np.allclose(extrinsic[:, 3], [0, 0, 0, 1], atol=1e-6)
        )
    ):
        raise ValueError("Expected finite rigid camera poses")
    return extrinsic[:, :3], _intrinsics(K, len(extrinsic))


def _intrinsics(K, count):
    k = np.asarray(K, dtype=float)
    if k.shape == (3, 3):
        k = np.broadcast_to(k, (count, 3, 3))
    if (
        k.shape != (count, 3, 3)
        or not np.isfinite(k).all()
        or np.any(k[:, [0, 1], [0, 1]] <= 0.0)
        or not np.allclose(k[:, [0, 1], [1, 0]], 0.0)
        or not np.allclose(k[:, 2], [0.0, 0.0, 1.0])
    ):
        raise ValueError("Expected finite pinhole intrinsics without skew")
    return k


def _tracks(xy, count):
    obs = np.asarray(xy, dtype=float)
    if obs.ndim != 3 or obs.shape[0] != count or obs.shape[2] != 2 or not obs.shape[1]:
        raise ValueError("Expected non-empty (V,P,2) tracks")
    known = np.isfinite(obs).all(axis=2)
    if not np.all(known | np.isnan(obs).all(axis=2)):
        raise ValueError("Missing observations must use a pair of NaNs")
    return obs, known


def _world(points, count):
    world = np.asarray(points, dtype=float)
    if world.shape != (count, 3) or not np.isfinite(world).all():
        raise ValueError("Expected a fixed finite 3D point for each track")
    return world


def _residuals(W, K, points, xy):
    w, k = _calibration(W, K)
    obs, known = _tracks(xy, len(w))
    p = _world(points, obs.shape[1])
    matrices = k @ w
    q = p @ matrices[:, :, :3].transpose(0, 2, 1) + matrices[:, None, :, 3]
    residual = q[:, :, :2] / np.maximum(q[:, :, 2:], 1e-12) - obs
    residual[known & (q[:, :, 2] <= 0.0)] = np.inf
    return residual


def projection_errors(W, K, points, xy):
    """Euclidean pixel errors. A measured point behind a camera fails with infinity."""
    return np.linalg.norm(_residuals(W, K, points, xy), axis=2)


def loop_closure(W, K, points, xy):
    """Per-track seam error after subtracting the predicted last-to-first step.

    Checks only tracks measured in both end frames. Inspect the circular coverage
    and azimuth gap independently, since a partial orbit can also reproject well.
    """
    if len(W) < 2:
        raise ValueError("Loop closure needs distinct camera rows")
    delta = _residuals(W, K, points, xy)
    both = delta[[0, -1]]
    missing = np.isnan(both).any(axis=(0, 2))
    behind = np.isinf(both).any(axis=(0, 2))
    both[:, behind] = 0.0
    error = np.linalg.norm(both[-1] - both[0], axis=1)
    error[behind] = np.inf
    error[missing] = np.nan
    return error


def silhouette_errors(observed, predicted, support=None):
    """Return symmetric contour p95 in pixels and area IoU on comparable regions.

    A binary support may exclude genuinely incomparable surfaces. Extract each
    contour before applying support so its edge cannot become a false match.
    The symmetric tail is the worse of the two directed percentiles.
    """
    from scipy.ndimage import binary_erosion, distance_transform_edt

    def binary(mask):
        a = np.asarray(mask)
        if a.ndim != 2 or not a.size or not np.isin(a, [0, 1, 255]).all():
            raise ValueError("Expected a nonempty binary image")
        return a.astype(bool)

    x, y = binary(observed), binary(predicted)
    keep = np.ones_like(x) if support is None else binary(support)
    if x.shape != y.shape or keep.shape != x.shape:
        raise ValueError("Silhouette and support images must have the same shape")
    a = x & ~binary_erosion(x) & keep
    b = y & ~binary_erosion(y) & keep
    if not a.any() or not b.any():
        raise ValueError("No comparable silhouette contours")
    forward = float(np.percentile(distance_transform_edt(~b)[a], 95))
    reverse = float(np.percentile(distance_transform_edt(~a)[b], 95))
    return {
        "iou": float((x & y & keep).sum() / ((x | y) & keep).sum()),
        "contour_p95_px": max(forward, reverse),
        "measured_to_model_p95_px": forward,
        "model_to_measured_p95_px": reverse,
    }


def triangulate_tracks(W, K, xy, *, min_parallax_deg=12.0, max_reprojection_px=2.0):
    """Triangulate independent tracks without snapping to a reference surface.

    All supplied observations must fit, with positive depth. Parallax is the
    widest *line* angle, so opposite collinear rays cannot pass. Invalid tracks
    keep their diagnostics and return NaN positions.
    """
    if not 0 < min_parallax_deg <= 90 or not 0 < max_reprojection_px < np.inf:
        raise ValueError("Invalid parallax or reprojection threshold")
    w, k = _calibration(W, K)
    obs, known = _tracks(xy, len(w))
    n = obs.shape[1]
    count = known.sum(axis=0)
    points = np.full((n, 3), np.nan)
    extent = np.zeros(n)
    worst = np.full(n, np.inf)
    cameras = k @ w
    to_world = w[:, :, :3].transpose(0, 2, 1) @ np.linalg.inv(k)
    for j in np.flatnonzero(count >= 2):
        take = known[:, j]
        q = obs[take, j]
        rays = np.einsum(
            "nij,nj->ni", to_world[take], np.column_stack([q, np.ones(len(q))])
        )
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        least = min(
            float(np.abs(rays[i : i + 128] @ rays.T).min())
            for i in range(0, len(rays), 128)
        )
        extent[j] = np.rad2deg(np.arccos(np.clip(least, 0.0, 1.0)))
        if extent[j] + 1e-10 < min_parallax_deg:
            continue
        m = cameras[take]
        a = (m[:, :2] - q[:, :, None] * m[:, 2:]).reshape(-1, 4)
        p, _, rank, _ = np.linalg.lstsq(a[:, :3], -a[:, 3], rcond=None)
        if rank < 3 or not np.isfinite(p).all():
            continue
        for iteration in range(5):
            x = m[:, :, :3] @ p + m[:, :, 3]
            z = x[:, 2:]
            if np.any(z <= 0.0) or not np.isfinite(x).all():
                break
            estimate = x[:, :2] / z
            residual = estimate - q
            if iteration == 4:
                worst[j] = np.linalg.norm(residual, axis=1).max()
                if worst[j] <= max_reprojection_px:
                    points[j] = p
                break
            jac = (m[:, :2, :3] - estimate[:, :, None] * m[:, 2:, :3]) / z[:, :, None]
            update = np.linalg.lstsq(jac.reshape(-1, 3), residual.ravel(), rcond=None)[
                0
            ]
            p -= update
    return {
        "points": points,
        "valid": np.isfinite(points).all(axis=1),
        "parallax_deg": extent,
        "max_error_px": worst,
        "observations": count,
    }


def ring_support(W, passed, *, up=(0.0, -1.0, 0.0)):
    """Coverage and tracking continuity in acquisition order for a closed orbit.

    Returns circular and signed azimuth diagnostics, optical-axis elevations of
    successful rows, and the longest consecutive tracking failure in frames.
    """
    from .orbits import unit_up

    keep = np.asarray(passed)
    if keep.dtype.kind != "b" or keep.shape != (len(W),) or keep.sum() < 2:
        raise ValueError("Expected a boolean vector with at least two successful poses")
    w, _ = _calibration(np.asarray(W)[keep], np.eye(3))
    vertical = unit_up(up)
    aim = -w[:, 2, :3]
    h = aim @ vertical
    planar = aim - h[:, None] * vertical
    size = np.linalg.norm(planar, axis=1)
    if np.any(size < 1e-6):
        raise ValueError("Azimuth is undefined at the pole")
    planar /= size[:, None]
    y = np.cross(vertical, planar[0])
    angles = np.arctan2(planar @ y, planar @ planar[0])
    path = np.rad2deg(np.unwrap(angles))
    circle = np.sort(np.mod(path, 360))
    gap = np.diff(np.r_[circle, circle[0] + 360])
    runs = np.diff(np.r_[-1, np.flatnonzero(keep), len(keep)]) - 1
    return {
        "azimuth_deg": path,
        "elevation_deg": np.rad2deg(np.arcsin(np.clip(h, -1.0, 1.0))),
        "coverage_deg": float(360 - gap.max()),
        "largest_gap_deg": float(gap.max()),
        "travel_deg": float(path[-1]),
        "longest_failure": int(runs.max()),
    }


def _correspondences(world, observed):
    for points in (world, observed):
        if len(points) < 6:
            raise ValueError(
                "At least six measured correspondences are required per pose"
            )
        singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
        if singular[1] <= 1e-6 * singular[0]:
            raise ValueError("Camera correspondences must be non-collinear")
    return np.ascontiguousarray(world), np.ascontiguousarray(observed)


def _estimate(world, observed, k, robust_px):
    import cv2

    try:
        ok, rotation, translation = cv2.solvePnP(
            world, observed, k, None, flags=cv2.SOLVEPNP_SQPNP
        )
    except cv2.error as exc:
        raise ValueError("Unresolved camera pose") from exc
    if not ok:
        raise ValueError("Unresolved camera pose")
    best = None
    loss = np.inf
    for _ in range(8):
        r = cv2.Rodrigues(rotation)[0]
        z = world @ r[2] + translation[2, 0]
        if not (z > 0).all():
            break
        pred, jac = cv2.projectPoints(world, rotation, translation, k, None)
        delta = pred.reshape(-1, 2) - observed
        scale = np.sqrt(1.0 + (delta**2).sum(axis=1) / robust_px**2)
        cost = 2 * robust_px**2 * float((scale - 1.0).mean())
        if not cost < loss:
            break
        best = (r, translation.copy(), pred.reshape(-1, 2), cost)
        loss = cost
        weight = np.repeat(scale ** (-0.5), 2)
        a = weight[:, None] * jac[:, :6]
        change = np.linalg.lstsq(a, delta.ravel() * weight, rcond=None)[0]
        if np.max(np.abs(a @ change)) < 1e-7:
            break
        rotation -= change[:3, None]
        translation -= change[3:, None]
    if best is None:
        raise ValueError("No finite camera pose with positive depth")
    return best


def fit_pose(points, xy, K, *, robust_px=3.0):
    """One robust fixed-intrinsics PnP pose from at least six training landmarks.

    This requires the optional OpenCV dependency. No subject similarity, warp,
    lens distortion or per-frame focal adjustment is estimated.
    """
    if not 0 < robust_px < np.inf:
        raise ValueError("Invalid robust pixel scale")
    obs, valid = _tracks(np.asarray(xy)[None], 1)
    world = _world(points, obs.shape[1])
    inputs = _correspondences(world[valid[0]], obs[0, valid[0]])
    r, t, _, _ = _estimate(*inputs, _intrinsics(K, 1)[0], robust_px)
    w = np.eye(4)
    w[:3, :3], w[:3, 3] = r, t[:, 0]
    return w


def fit_lens(points, xy, K, fit_frames, *, bounds=(0.5, 2.0), robust_px=3.0):
    """Profile one focal scale, refitting rigid poses for each candidate.

    The supplied calibration fixes pixel aspect ratio and principal point.
    Fit the two chronological halves independently as a stability check.
    Returned fractional errors are ratios, and the per-camera sensitivity is
    the change in projected landmarks under a 5% lens change *after* allowing
    the poses to compensate. A flat profile, a minimum on a search bound, or
    sensitivity below the camera-block noise floor is marked unidentifiable.
    This is a conditioning diagnostic, not an independent scale reference.
    """
    from scipy.optimize import minimize_scalar

    obs, valid = _tracks(xy, len(xy))
    world = _world(points, obs.shape[1])
    k = _intrinsics(K, len(obs))
    ids = np.asarray(fit_frames)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) < 4
        or ids.min() < 0
        or ids.max() >= len(obs)
        or len(ids) != len(np.unique(ids))
    ):
        raise ValueError("Choose at least four distinct training rows")
    ids = np.sort(ids)
    if not np.allclose(k[ids], k[ids[0]], rtol=1e-6, atol=1e-6):
        raise ValueError("A shared lens requires one fixed reference calibration")
    if (
        len(bounds) != 2
        or not 0 < bounds[0] < bounds[1] < np.inf
        or not 0 < robust_px < np.inf
    ):
        raise ValueError("Invalid focal scale bounds or robust pixel scale")
    measured = [_correspondences(world[valid[i]], obs[i, valid[i]]) for i in ids]
    reference = k[ids[0]]
    base = float(reference[0, 0])
    low, high = np.log(bounds)

    def evaluate(scale, rows):
        trial = reference.copy()
        trial[[0, 1], [0, 1]] *= scale
        return [_estimate(*measured[i], trial, robust_px) for i in rows]

    def optimize(rows):
        def profile(value):
            try:
                return float(np.mean([x[3] for x in evaluate(np.exp(value), rows)]))
            except ValueError:
                return np.inf

        result = minimize_scalar(
            profile, method="bounded", bounds=(low, high), options={"xatol": 1e-6}
        )
        if not result.success or not np.isfinite(result.fun):
            raise ValueError("Could not estimate a common focal length")
        edge = min(high - result.x, result.x - low) < 1e-4
        return float(np.exp(result.x)), bool(edge)

    rows = np.arange(len(ids))
    scale, hit = optimize(rows)
    halves = []
    for group in np.array_split(rows, 2):
        s, edge = optimize(group)
        halves.append(base * s)
        hit = hit or edge
    selected = evaluate(scale, rows)
    rms = float(np.sqrt(np.mean([v[3] for v in selected])))
    sensitivity = []
    for factor in (0.95, 1.05):
        other = evaluate(scale * factor, rows)
        shifts = [
            np.mean(np.sum((a[2] - b[2]) ** 2, axis=1))
            for a, b in zip(selected, other, strict=True)
        ]
        sensitivity.append(float(np.sqrt(np.mean(shifts))))
    floor = max(1e-4, rms / np.sqrt(len(rows)))
    return {
        "focal_px": base * scale,
        "scale": scale,
        "half_focal_px": halves,
        "half_disagreement": float(abs(halves[0] - halves[1]) / np.mean(halves)),
        "calibration_error": abs(scale - 1),
        "bound_hit": hit,
        "robust_rms_px": rms,
        "sensitivity_px": min(sensitivity),
        "noise_floor_px": float(floor),
        "identifiable": bool(not hit and min(sensitivity) > floor),
    }
