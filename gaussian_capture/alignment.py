# SPDX-License-Identifier: MIT
"""Robust registration against an existing free-space volume.

Optical flow measures correspondences only. A moving take shares a single
rigid correction. Independent photographs retain one pinhole camera each.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ._observations import Observer
from .drift import _calibration
from .orbits import directions, training_indices
from .stills import CalibratedStill
from .tracks import _project


def _unproject(pixels, depth, w, k):
    ray = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(k).T
    return (ray * depth[:, None] - w[:3, 3]) @ w[:3, :3]


def _track(a, b, points, guess, *, window=21, levels=2, still=False):
    """Bidirectional flow on the original sensor grids in OpenCV index units."""
    import cv2

    if not len(points):
        return np.zeros(0, bool), np.empty((0, 2)), np.empty(0)
    p = np.ascontiguousarray(points, np.float32)
    q = np.ascontiguousarray(guess, np.float32)
    opt = {
        "winSize": (window, window),
        "maxLevel": levels,
        "flags": cv2.OPTFLOW_USE_INITIAL_FLOW,
        "minEigThreshold": 1.2e-5,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.016),
    }
    end, ok, forward = cv2.calcOpticalFlowPyrLK(a, b, p, q.copy(), **opt)
    good = (ok[:, 0] == 1) & np.isfinite(end).all(axis=1)
    # Failed flows can have uninitialized coordinates and errors.
    end[~good] = q[~good]
    back, ok, reverse = cv2.calcOpticalFlowPyrLK(b, a, end, p.copy(), **opt)
    good &= (ok[:, 0] == 1) & np.isfinite(back).all(axis=1)
    good &= (end >= 2).all(axis=1) & (end < np.array(b.shape[::-1]) - 2).all(axis=1)
    cycle = np.linalg.norm(np.where(good[:, None], back, p) - p, axis=1)
    motion = np.linalg.norm(end - q, axis=1)
    error = 0.5 * (np.where(good, forward[:, 0], 0) + np.where(good, reverse[:, 0], 0))
    good &= np.isfinite(error) & (error >= 0)
    if still:
        good &= (cycle < 3.6) & (motion < 63) & (error < 40)
        weight = (1 + (cycle[good] / 1.3) ** 2) ** -0.77
        weight *= (1 + (error[good] / 11.4) ** 2) ** -0.6
        weight /= 1 + (motion[good] / 29) ** 4
    else:
        good &= (cycle < 1.35) & (motion < 16) & (error < 21)
        weight = np.exp(-0.047 * error[good])
    return good, end[good] + 0.5, weight


def _corners(gray, mask, *, grid=False):
    import cv2

    detected = cv2.goodFeaturesToTrack(
        gray,
        8500 if grid else 1900,
        0.0006 if grid else 0.0004,
        5 if grid else 6,
        mask=mask.astype("u1"),
    )
    points = np.empty((0, 2), int) if detected is None else detected[:, 0].astype(int)
    if grid:
        y, x = np.mgrid[4 : gray.shape[0] : 9, 4 : gray.shape[1] : 9]
        points = np.vstack((points, np.column_stack((x[mask[y, x]], y[mask[y, x]]))))
    return points


def _spread(count, limit):
    return np.linspace(0, count - 1, min(limit, count)).round().astype(int)


def _solve_drift(matches, W, K, focus):
    # Each row contains world XYZ, target UV, confidence and target camera ID.
    if not matches:
        raise ValueError("No cross-take matches")
    rows = np.vstack(matches)
    if len(rows) < 60 or len(np.unique(rows[:, 6])) < 2:
        raise ValueError("Need cross-take features in at least two moving cameras")
    rows = rows[_spread(len(rows), 22_000)]
    points, pixels, confidence = rows[:, :3], rows[:, 3:5], rows[:, 5]
    if focus is not None:
        box = np.asarray(focus, dtype=float)
        if (
            box.shape != (6,)
            or not np.isfinite(box).all()
            or np.any(box[:3] >= box[3:])
        ):
            raise ValueError("Expected increasing XYZ bounds of a stable region")
        inside = ((points > box[:3]) & (points < box[3:])).all(1)
        if inside.sum() < 12:
            raise ValueError("Insufficient matches inside focus box")
        # Give textured rigid regions more influence while retaining a vote
        # for silhouettes and outer detail with different apparent depths.
        confidence[~inside] /= np.sqrt(3)
    ids = rows[:, 6].astype(int)
    r, t, k = W[ids, :3, :3].astype(float), W[ids, :3, 3], K[ids]
    origin = np.median(points, axis=0)
    offset = points - origin
    radius = np.median(np.linalg.norm(offset, axis=1))
    if radius < 1e-10 or np.linalg.matrix_rank(offset) < 2:
        raise ValueError("Degenerate cross-take support")
    z = np.einsum("ij,ij->i", r[:, 2], points) + t[:, 2]
    units = np.median(z / np.sqrt(k[:, 0, 0] * k[:, 1, 1]))
    if not 0 < units < np.inf:
        raise ValueError("Invalid projected depth for crossing cameras")

    def transform(p):
        result = np.eye(4)
        result[:3, :3] = Rotation.from_rotvec(p[:3] * units / radius).as_matrix()
        result[:3, 3] = origin + p[3:] * units - result[:3, :3] @ origin
        return result

    def residual(p):
        motion = transform(p)
        moved = points @ motion[:3, :3].T + motion[:3, 3]
        y = np.einsum("nij,nj->ni", r, moved) + t
        pixel = y[:, :2] / np.maximum(y[:, 2:], units * 1e-6)
        pred = pixel * k[:, [0, 1], [0, 1]] + k[:, :2, 2]
        return np.r_[((pred - pixels) * confidence[:, None]).ravel(), 3 * p]

    bound = np.r_[np.full(3, np.deg2rad(10) * radius / units), np.full(3, 32.0)]
    fit = least_squares(
        residual, np.zeros(6), loss="soft_l1", f_scale=1.25, bounds=(-bound, bound)
    )
    if not fit.success or fit.active_mask.any():
        raise ValueError("Unresolved cross-take correction at the search limit")
    return transform(fit.x)


def _crossing(source, targets, W, K, get_view, max_angle):
    # Spread across the intersection of two paths, including sparse sweeps.
    # Nearby integer frame numbers need not represent similar camera rays.
    a, b = directions(W[source]), directions(W[targets])
    cosine = b @ a.T
    overlap = cosine >= np.cos(np.deg2rad(max_angle))
    available = np.flatnonzero(overlap.any(axis=1))
    for row in available[_spread(len(available), 32)]:
        j = targets[row]
        dst, depth, valid, _ = get_view(j)
        cols = np.flatnonzero(overlap[row])
        cols = cols[np.argsort(-cosine[row, cols], kind="stable")]
        for i in source[cols[_spread(len(cols), 4)]]:
            src, z, _, points = get_view(i)
            x, y = points.T
            world = _unproject(points + 0.5, z[y, x], W[i], K[i])
            initial, expected = _project(world, W[j], K[j])
            inside = (
                (expected > 0)
                & (initial >= 6).all(1)
                & (initial < np.array(dst.shape[::-1]) - 6).all(1)
            )
            ids = np.flatnonzero(inside)
            u, v = initial[ids].astype(int).T
            tolerance = 16 * expected[ids] / np.sqrt(K[j, 0, 0] * K[j, 1, 1])
            visible = valid[v, u] & (np.abs(expected[ids] - depth[v, u]) < tolerance)
            ids = ids[visible]
            ok, uv, weight = _track(src, dst, points[ids], initial[ids] - 0.5)
            if ok.any():
                yield np.column_stack((world[ids[ok]], uv, weight, np.full(len(uv), j)))


def check_images(bundle, frames):
    width, height = bundle.resolution
    if frames.shape != (bundle.num_views, height, width, 3) or frames.dtype != np.uint8:
        raise ValueError(
            "Expected one original uint8 RGB image per camera in bundle order"
        )


def refine_drift(
    bundle,
    frames,
    *,
    reference=None,
    focus=None,
    max_angle=24.0,
    device="cpu",
    observer=None,
):
    """Return corrected W. Fit one rigid transform per moving training take.

    The first take anchors the world by default. A (min XYZ, max XYZ) focus
    box can favour rigid interior features. Neither matching nor calibration
    reads a reserved image. No provisionally refined pose escapes on failure.
    """
    import cv2

    check_images(bundle, frames)
    if not 0 < max_angle <= 45:
        raise ValueError("Expected an overlap angle in (0,45] degrees")
    train = training_indices(bundle.num_views, bundle.splits)
    tracks = bundle.take_ids
    active = set(tracks[train].tolist())
    labels = [label for label in dict.fromkeys(tracks.tolist()) if label in active]
    reference = labels[0] if reference is None else reference
    if len(labels) < 2 or reference not in labels:
        raise ValueError("Choose a reference among at least two calibrated takes")
    W, K = bundle.W.copy(), bundle.K
    _calibration(W[train], K[train])
    observe = observer if observer is not None else Observer(bundle, device=device)
    sources = train[tracks[train] == reference]
    if len(sources) < 2:
        raise ValueError("The reference take needs multiple training cameras")
    for label in labels:
        if label == reference:
            continue
        targets = train[tracks[train] == label]

        @lru_cache(maxsize=12)
        def get_view(i):
            frame = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
            shot = observe(W[i], K[i], bundle.resolution)
            valid = (shot.alpha > 0.91) & (shot.depth > 0)
            return frame, shot.depth.copy(), valid, _corners(frame, valid)

        rows = list(_crossing(sources, targets, W, K, get_view, max_angle))
        get_view.cache_clear()
        change = _solve_drift(rows, W, K, focus)
        W[targets] = W[targets] @ change
    return W


def _texture(rgb):
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fine = cv2.GaussianBlur(gray, (0, 0), 1).astype(np.float32)
    coarse = cv2.GaussianBlur(gray, (0, 0), 12)
    return np.clip(128 + 1.8 * (fine - coarse) + 0.55 * (fine - 128), 0, 255).astype(
        "u1"
    )


@dataclass(frozen=True)
class _Pinhole:
    """Pose and magnification around visible material, or a local lens fit."""

    view: CalibratedStill
    pivot: np.ndarray
    sensor_only: bool

    def camera(self, p):
        w, k = self.view.W.copy(), self.view.K.copy()
        pixels = 0.03 * max(self.view.resolution)
        if self.sensor_only:
            # Correct roll, principal point and focal length in the original
            # sensor convention, including non-square pixels and off-axis crops.
            r = Rotation.from_rotvec([0, 0, p[3] * 0.05]).as_matrix()
            w[:3] = r @ w[:3]
            c = k[:2, 2] - self.pivot
            xy = k[:2, :2] @ r[:2, :2] @ np.linalg.solve(k[:2, :2], c)
            zoom = np.exp(0.06 * p[2])
            k[:2, 2] = self.pivot + pixels * p[:2] + zoom * xy
        else:
            r = Rotation.from_rotvec(np.deg2rad(p[:3] * [4, 4, 2.5])).as_matrix()
            # Compensate a small axial camera change with the corresponding
            # focal change. This leaves the pivot fixed even for macro crops.
            distance = np.exp(0.14 * p[6])
            zoom = distance * np.exp(0.056 * p[5])
            w[:3, :3] = r @ w[:3, :3]
            w[:3, 3] = r @ (w[:3, 3] - self.pivot) + distance * self.pivot
            w[:2, 3] += p[3:5] * pixels * self.pivot[2] / np.diag(k)[:2]
        k[:2, :2] *= zoom
        return w, k

    def step(self, points, uv, weights, p, factors):
        if len(points) > 8000:
            take = _spread(len(points), 8000)
            points, uv, weights = points[take], uv[take], weights[take]

        def objective(q):
            w, k = self.camera(q)
            xy, _ = _project(points, w, k)
            residual = (xy * factors - uv) * weights[:, None]
            return np.r_[residual.ravel(), 1.9 * q, 5 * (q - p)]

        bounds = (np.maximum(-2.5, p - 1.25), np.minimum(2.5, p + 1.25))
        fit = least_squares(
            objective, p, loss="soft_l1", f_scale=2.4, bounds=bounds, max_nfev=24
        )
        if not fit.success or not np.isfinite(fit.x).all():
            raise ValueError("Divergent still calibration")
        return fit.x


def register_still(
    bundle,
    view,
    *,
    mode="camera",
    region=None,
    max_side=1792,
    device="cpu",
    observer=None,
):
    """Refine a supplied pinhole seed against the neutral volume.

    Use mode='sensor' for a detail shot with a trusted 3D position. Region
    selects shared image content in full-resolution (left, top, right, bottom)
    coordinates. Masked-out pixels and low-opacity rays cannot vote.
    """
    import cv2

    if mode not in ("camera", "sensor") or type(max_side) is not int or max_side < 64:
        raise ValueError(
            "Choose camera or sensor mode and a positive pyramid limit >=64"
        )
    view.check_files()
    width, height = view.resolution
    if min(width, height) < 32:
        raise ValueError("A still is too small to register")
    rect = np.asarray([0, 0, width, height] if region is None else region, dtype=float)
    if (
        rect.shape != (4,)
        or not np.isfinite(rect).all()
        or np.any(rect[:2] < 0)
        or np.any(rect[2:] > view.resolution)
        or np.any(rect[2:] <= rect[:2])
    ):
        raise ValueError("Invalid full-resolution registration region")
    with Image.open(view.image) as source:
        image = np.asarray(source.convert("RGB"))
    matte = None
    if view.matte is not None:
        with Image.open(view.matte) as mask:
            matte = np.asarray(mask.convert("L"))
    observe = observer if observer is not None else Observer(bundle, device=device)
    params = np.zeros(4 if mode == "sensor" else 7)
    model = None
    w, k = view.W, view.K
    limit = min(max(view.resolution), max_side)
    for side, repeats, window, layers in (
        (704, 5, 33, 3),
        (1280, 4, 31, 2),
        (limit, 3, 25, 1),
    ):
        scale = min(limit, side) / max(view.resolution)
        size = tuple(max(1, round(s * scale)) for s in view.resolution)
        factors = np.asarray(size) / view.resolution
        target = _texture(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
        area = np.zeros(size[::-1], bool)
        x, y, u, v = np.rint(rect * np.tile(factors, 2)).astype(int)
        area[y:v, x:u] = True
        if matte is not None:
            area &= cv2.resize(matte, size, interpolation=cv2.INTER_AREA) > 127
        for step in range(repeats):
            lens = np.diag([*factors, 1]) @ k
            shot = observe(w, lens, size)
            source = _texture(np.clip(255 * shot.rgb + 0.5, 0, 255).astype("u1"))
            points = _corners(
                source, area & (shot.alpha > 0.78) & (shot.depth > 0), grid=True
            )
            ok, uv, weights = _track(
                source,
                target,
                points,
                points,
                window=window,
                levels=layers if step == 0 else max(1, layers - 1),
                still=True,
            )
            valid = area[uv[:, 1].astype(int), uv[:, 0].astype(int)]
            pos, uv, weights = points[ok][valid], uv[valid], weights[valid]
            if (
                len(pos) < 60
                or weights.sum() < 12
                or np.linalg.matrix_rank(pos - pos.mean(0)) < 2
            ):
                raise ValueError(
                    f"Insufficient shared texture to register still {view.id!r}"
                )
            z = shot.depth[pos[:, 1], pos[:, 0]]
            world = _unproject(pos + 0.5, z, w, lens)
            if model is None:
                pivot = (rect[:2] + rect[2:]) * 0.5
                if mode == "camera":
                    pivot = np.median(world @ w[:3, :3].T + w[:3, 3], axis=0)
                model = _Pinhole(view, pivot, mode == "sensor")
            params = model.step(world, uv, weights, params, factors)
            w, k = model.camera(params)
            motion = _project(world, w, k)[0] * factors - (pos + 0.5)
            if np.percentile(np.linalg.norm(motion, axis=1), 90) < 0.1:
                break
        if side >= limit:
            break
    if np.max(np.abs(params)) > 2.499:
        raise ValueError(f"Still {view.id!r} reached its camera search limit")
    return replace(view, W=w, K=k)
