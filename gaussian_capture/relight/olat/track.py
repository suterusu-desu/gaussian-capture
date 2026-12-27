# SPDX-License-Identifier: MIT
"""Direct, bounded rigid registration of a moving-light clip to a known object.

Coordinates use CV cameras with (0,0) at the centre of the first pixel.
Silhouettes and tracks must be independent observations. A projection of the
proxy cannot check whether the object changed in the recording.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ...rays import TriangleRays
from .surface import Surface, finite, unit


@dataclass(frozen=True)
class Gates:
    landmark_px: float = 2.0
    contour_px: float = 4.0
    iou: float = 0.94
    rotation_deg: float = 3.0
    translation_radii: float = 0.08
    min_fraction: float = 0.65

    def __post_init__(self):
        if not (
            0 < self.iou <= 1
            and 0 < self.min_fraction <= 1
            and 0 < self.rotation_deg < 90
            and 0 < self.translation_radii < 1
            and 0 < self.landmark_px < np.inf
            and 0 < self.contour_px < np.inf
        ):
            raise ValueError("invalid tracking limits")


@dataclass(frozen=True)
class Tracking:
    K: np.ndarray
    W: np.ndarray
    markers: np.ndarray
    tracks: np.ndarray
    masks: np.ndarray
    support: np.ndarray | None = None
    held_frames: np.ndarray | None = None

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            required = ("K", "W", "markers", "tracks", "masks")
            if not all(k in z for k in required):
                raise ValueError("tracking requires " + ", ".join(required))
            return cls(
                *(z[k] for k in required),
                support=z.get("support"),
                held_frames=z.get("held_frames"),
            )

    def save(self, path):
        """Write numeric arrays only, omitting an unspecified measurement window."""
        if not str(path).lower().endswith(".npz"):
            raise ValueError("expected a numeric tracking .npz")
        self.validate()
        with open(path, "xb") as target:
            np.savez_compressed(
                target, **{k: v for k, v in vars(self).items() if v is not None}
            )

    def validate(self):
        masks = np.asarray(self.masks)
        if (
            masks.ndim != 3
            or not len(masks)
            or min(masks.shape[1:]) < 16
            or masks.dtype.kind not in "bufi"
            or not np.isfinite(masks).all()
            or masks.min() < 0
            or masks.max() > 1
        ):
            raise ValueError("expected observed (T,H,W) foreground masks in [0,1]")
        t = len(masks)

        def cameras(data, n):
            a = np.asarray(data, float)
            if a.shape == (n, n):
                a = np.broadcast_to(a, (t, n, n))
            return finite(a, (t, n, n), "camera")

        k = cameras(self.K, 3)
        w = cameras(self.W, 4)
        if (
            not np.allclose(k[:, 2], [0, 0, 1])
            or not np.allclose(k[:, 1, 0], 0)
            or np.min(k[:, [0, 1], [0, 1]]) <= 0
        ):
            raise ValueError("invalid intrinsics")
        rot = w[:, :3, :3]
        if (
            not np.allclose(w[:, 3], [0, 0, 0, 1])
            or not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=2e-5)
            or (np.linalg.det(rot) < 0.9999).any()
        ):
            raise ValueError("world-to-camera matrices must be rigid")
        m = finite(self.markers, (len(self.markers), 3), "world landmarks")
        xy = np.asarray(self.tracks, float)
        if len(m) < 6 or xy.shape != (t, len(m), 2):
            raise ValueError("need at least six landmarks with (T,L,2) tracks")
        if np.isinf(xy).any() or (np.isnan(xy[..., 0]) != np.isnan(xy[..., 1])).any():
            raise ValueError("mark an absent track by a pair of NaNs")
        support = self.support
        if support is not None:
            region = np.asarray(support)
            if region.shape != masks.shape or region.dtype.kind not in "bufi":
                raise ValueError("support must match the observed masks")
            if region.dtype != bool:
                for span in region:
                    if not ((span == 0) | (span == 1)).all():
                        raise ValueError("expected binary measurement support")
            support = region.astype(bool, copy=False)
            # Missing image regions cannot constrain registration or shape.
            xy = xy.copy()
            for j, valid in enumerate(support):
                used = np.isfinite(xy[j]).all(1)
                uv = xy[j, used, ::-1].T
                if len(uv[0]):
                    seen = ndimage.map_coordinates(valid, uv, order=0)
                    xy[j, np.flatnonzero(used)[~seen]] = np.nan
        held = self.held_frames
        if held is not None:
            held = np.asarray(held)
            if held.shape != (t,) or held.dtype != bool or held.all():
                raise ValueError(
                    "held_frames must be a boolean per frame with at least one training exposure"
                )
        return Tracking(
            k, w, m, xy, masks if masks.dtype == bool else masks >= 0.5, support, held
        )


@dataclass
class Registration:
    W: np.ndarray
    accepted: np.ndarray
    landmark_px: np.ndarray
    contour_px: np.ndarray
    iou: np.ndarray
    angle_deg: np.ndarray
    shift_radii: np.ndarray


def eye(w):
    return -w[:3, :3].T @ w[:3, 3]


def project(k, w, x):
    camera = x @ w[:3, :3].T + w[:3, 3]
    hom = camera @ k.T
    return hom[..., :2] / hom[..., 2:].clip(1e-12), hom[..., 2]


def silhouette(rays, k, w, shape, stride=1):
    """A two-sided ray mask on a regular sub-grid, without backface holes."""
    yy, xx = np.mgrid[stride // 2 : shape[0] : stride, stride // 2 : shape[1] : stride]
    grid = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)], axis=1)
    directions = grid @ np.linalg.inv(k).T @ w[:3, :3]
    hit = rays.first_hit(eye(w), directions)[0]
    return (hit >= 0).reshape(yy.shape)


def _silhouette_quality(measured, fitted, stride, support=None):
    def outline(mask):
        return mask & ~ndimage.binary_erosion(mask)

    if min(measured.sum(), fitted.sum()) < 64 or np.all(measured) or np.all(fitted):
        return 0.0, np.inf
    # Extract both outlines *before* restricting their domain, so a cut in
    # the support mask cannot masquerade as a matched object boundary.
    a, b = outline(measured), outline(fitted)
    if support is not None:
        keep = ndimage.binary_erosion(support)
        for obj in (measured, fitted, a, b):
            if np.count_nonzero(obj & keep) < max(8, 0.5 * np.count_nonzero(obj)):
                return 0.0, np.inf
        a, b = a & keep, b & keep
        measured, fitted = measured & keep, fitted & keep
    overlap = (measured & fitted).sum() / (measured | fitted).sum()

    def gap(p, q):
        return np.percentile(ndimage.distance_transform_edt(~q)[p], 95)

    return overlap, stride * max(gap(a, b), gap(b, a))


def _fit(k, nominal, surface, markers, xy, gates):
    observed = np.isfinite(xy).all(1)
    if observed.sum() < max(6, len(markers) * 0.5):
        return None
    uv, p = xy[observed], markers[observed]
    # Reject tiny and collinear sets even if their reprojection residual is zero.
    if np.linalg.svd(p - p.mean(0), compute_uv=False)[
        1
    ] < 0.045 * surface.radius * np.sqrt(len(p)) or np.linalg.svd(
        uv - uv.mean(0), compute_uv=False
    )[1] < 2 * np.sqrt(len(p)):
        return None
    center = nominal[:3, :3] @ surface.center + nominal[:3, 3]

    def pose(z):
        w = np.eye(4)
        w[:3, :3] = Rotation.from_rotvec(z[:3]).as_matrix() @ nominal[:3, :3]
        w[:3, 3] = center + z[3:] * surface.radius - w[:3, :3] @ surface.center
        return w

    def residual(z):
        return (project(k, pose(z), p)[0] - uv).ravel()

    if project(k, nominal, p)[1].min() <= 0:
        return None
    opt = least_squares(
        residual,
        np.zeros(6),
        loss="soft_l1",
        f_scale=gates.landmark_px / 2,
        max_nfev=40,
    )
    if not opt.success:
        return None
    w = pose(opt.x)
    error = np.linalg.norm(residual(opt.x).reshape(-1, 2), axis=1)
    if project(k, w, p)[1].min() <= 0:
        return None
    return (
        w,
        np.percentile(error, 90),
        np.rad2deg(np.linalg.norm(opt.x[:3])),
        np.linalg.norm(opt.x[3:]),
    )


def register(surface: Surface, tracking: Tracking, gates=Gates(), *, rays=None):
    """Reject nonrigid drift even when silhouette alignment looks plausible."""
    tr = tracking.validate()
    rays = rays or TriangleRays(surface.vertices, surface.triangles)
    n = len(tr.W)
    w = tr.W.copy()
    ok = np.zeros(n, bool)
    shift, angle, landmark, contour = np.full((4, n), np.inf)
    iou = np.zeros(n)
    # Test the measured and rendered masks at identical pixel centres.
    stride = min(
        max(1, int(gates.contour_px / 1.5)), max(1, max(tr.masks.shape[1:]) // 240)
    )
    take = slice(stride // 2, None, stride)
    for i in range(n):
        k = tr.K[i]
        fit = _fit(k, tr.W[i], surface, tr.markers, tr.tracks[i], gates)
        if fit is None:
            continue
        w[i], landmark[i], angle[i], shift[i] = fit
        if (
            angle[i] > gates.rotation_deg
            or shift[i] > gates.translation_radii
            or landmark[i] > gates.landmark_px
        ):
            continue
        fitted = silhouette(rays, k, w[i], tr.masks[i].shape, stride)
        iou[i], contour[i] = _silhouette_quality(
            tr.masks[i, take, take],
            fitted,
            stride,
            None if tr.support is None else tr.support[i, take, take],
        )
        ok[i] = contour[i] <= gates.contour_px and iou[i] >= gates.iou
    if ok.mean() < gates.min_fraction:
        raise ValueError(
            f"registration rejected: {ok.sum()}/{n} frames pass both tracking "
            f"and silhouette gates (median landmark {np.median(landmark):.2f}px, "
            f"IoU {np.median(iou):.3f}, contour {np.median(contour):.2f}px)"
        )
    return Registration(w, ok, landmark, contour, iou, angle, shift)


def bulb_cue(linear, mask):
    """Candidate centre of an isolated, bright, round emitter outside the proxy.

    An image cue only constrains the lamp to a half-ray. Its association is
    checked again against the radiometric solution before it receives weight.
    """
    bright = linear.min(-1) > 0.82
    if not bright.any():
        return np.full(2, np.nan)
    h, w = mask.shape
    foreground = ndimage.binary_dilation(mask, iterations=2)
    labels, n = ndimage.label(bright & ~foreground)
    candidates = []
    for idx, (y, x) in enumerate(ndimage.find_objects(labels, n), start=1):
        rows, cols = y.stop - y.start, x.stop - x.start
        if min(y.start, x.start, h - y.stop, w - x.stop) < 1:
            continue
        if min(rows, cols) < max(3, 0.68 * max(rows, cols)) or max(
            rows, cols
        ) > 0.12 * min(w, h):
            continue
        ys, xs = np.where(labels[y, x] == idx)
        if len(xs) >= 0.58 * rows * cols:
            candidates.append([x.start + xs.mean(), y.start + ys.mean()])
    return np.asarray(candidates[0]) if len(candidates) == 1 else np.full(2, np.nan)


@dataclass
class Measurements:
    linear: np.ndarray
    weight: np.ndarray
    camera: np.ndarray
    cues: np.ndarray
    K: np.ndarray
    registration: Registration
    anchors: np.ndarray | None = None
    cuts: np.ndarray | None = None
    sample_indices: np.ndarray | None = None

    def clip_starts(self):
        cuts = np.asarray(self.cuts) if self.cuts is not None else np.array([0])
        if (
            cuts.ndim != 1
            or cuts.dtype.kind not in "iu"
            or not len(cuts)
            or cuts[0] != 0
            or not np.all(cuts[1:] > cuts[:-1])
            or cuts[-1] >= len(self.linear)
        ):
            raise ValueError("invalid clip offsets")
        return cuts.astype(np.int64)


def reprojection(surface, tracking, registration):
    """Compact ray constraints for landmarks exactly coincident with samples.

    Accumulate three whitened rows per point. A stationary camera contributes
    two independent directions only. Normalize over frames so repeating an
    identical measurement cannot make a pose constraint arbitrarily strong.
    Free-space or off-vertex markers are used for tracking only.
    """
    from scipy.spatial import cKDTree

    tr = tracking.validate()
    distance, ids = cKDTree(surface.points).query(tr.markers)
    valid = distance <= surface.radius * 1.0e-6
    if len(np.unique(ids[valid])) != valid.sum():
        raise ValueError("ambiguous duplicate tracking landmarks")
    rows = np.zeros((len(surface.indices), 3, 4))
    if not valid.any():
        return rows
    p = tr.markers[valid]
    h = np.zeros((len(p), 3, 3))
    b = np.zeros_like(p)
    for t in np.flatnonzero(registration.accepted):
        k, w = tr.K[t], registration.W[t]
        xy, z = project(k, w, p)
        delta = tr.tracks[t, valid] - xy
        take = np.isfinite(delta).all(1) & (z > 0)
        j = ((k[:2] - xy[take, :, None] * k[2]) @ w[:3, :3]) / z[take, None, None]
        err = delta[take]
        robust = 1.0 / (1.0 + (err * err).sum(1) / 4.0)
        jt = j.transpose(0, 2, 1) * robust[:, None, None]
        h[take] += jt @ j
        b[take] += (jt @ err[:, :, None])[:, :, 0]
    lam, rot = np.linalg.eigh(h)
    root = np.sqrt(lam.clip(0))
    informed = lam > lam[:, -1:] * 1.0e-5
    scale = np.sqrt(max(1, registration.accepted.sum()))
    rows[ids[valid], :, :3] = (
        rot.transpose(0, 2, 1) * (root * informed)[:, :, None]
    ) / scale
    projected = (rot.transpose(0, 2, 1) @ b[:, :, None])[:, :, 0]
    rows[ids[valid], :, 3] = (
        np.where(informed, projected / root.clip(1.0e-12), 0) / scale
    )
    return rows


def sample(
    surface: Surface,
    frames,
    tracking: Tracking,
    gates=Gates(),
    *,
    rays=None,
    detect=True,
):
    """Bilinear linear-light samples. Unsampled, occluded and clipped pixels have zero weight."""
    tr = tracking.validate()
    rays = rays or TriangleRays(surface.vertices, surface.triangles)
    reg = register(surface, tr, gates, rays=rays)
    t, h, width = tr.masks.shape
    xyz, normals = surface.points, surface.orientation
    rgb = np.zeros((t, len(xyz), 3), dtype=np.float32)
    weight = np.zeros((t, len(xyz)), np.float32)
    camera = np.array([eye(w) for w in reg.W])
    cues = np.full((t, 2), np.nan)
    count = 0
    for i, im in enumerate(frames):
        frame = np.asarray(im)
        if (
            i >= t
            or frame.shape != (h, width, 3)
            or not np.isfinite(frame).all()
            or frame.min() < 0
            or frame.max() > 1
        ):
            raise ValueError(
                "expected one finite linear RGB image in [0,1] per tracking frame"
            )
        count += 1
        if not reg.accepted[i]:
            continue
        if detect:
            cues[i] = bulb_cue(frame, tr.masks[i])
        xy, depth = project(tr.K[i], reg.W[i], xyz)
        facing = (unit(camera[i] - xyz) * normals).sum(-1)
        take = np.flatnonzero(
            (depth > 0)
            & (facing > 0.12)
            & (xy.min(1) >= 1)
            & (xy[:, 0] <= width - 2)
            & (xy[:, 1] <= h - 2)
        )
        take = take[rays.visible(camera[i], xyz[take])]
        coords = xy[take, ::-1].T
        values = np.array(
            [
                ndimage.map_coordinates(c, coords, order=1)
                for c in frame.transpose(2, 0, 1)
            ]
        ).T
        foreground = ndimage.map_coordinates(tr.masks[i], coords, order=0)
        if tr.support is not None:
            # Require all four bilinear neighbours inside the observed region.
            y, x = np.floor(coords).astype(int)
            zone = tr.support[i]
            foreground &= (
                zone[y, x] & zone[y + 1, x] & zone[y, x + 1] & zone[y + 1, x + 1]
            )
        rgb[i, take] = values
        weight[i, take] = (
            foreground
            * (values.max(1) < 0.975)
            * np.clip((facing[take] - 0.12) / 0.45, 0.0, 1.0)
        )
    if count != t:
        raise ValueError("clip/track frame count mismatch")
    return Measurements(
        rgb,
        weight,
        camera,
        cues,
        tr.K,
        reg,
        reprojection(surface, tr, reg),
        sample_indices=surface.indices.copy(),
    )


def combine(measurements):
    """Pool fixed-view or lightly tracked clips with a shared surface order.

    Compress the stacked landmark equations by orthogonal projection. The
    two unobservable depths from distinct cameras may jointly constrain
    displacement, but a repeated view cannot introduce a new dimension.
    """
    from dataclasses import fields

    items = list(measurements)
    if not items:
        raise ValueError("expected at least one moving-light observation")
    if len({u.linear.shape[1:] for u in items}) != 1:
        raise ValueError("clip sample orders must agree")
    order = items[0].sample_indices
    if any(not np.array_equal(u.sample_indices, order) for u in items):
        raise ValueError("clip sample orders must agree")
    starts = np.cumsum([0] + [len(u.linear) for u in items[:-1]])
    cuts = np.concatenate(
        [q + u.clip_starts() for q, u in zip(starts, items, strict=True)]
    )
    registration = Registration(
        **{
            f.name: np.concatenate([getattr(u.registration, f.name) for u in items])
            for f in fields(Registration)
        }
    )
    rows = [u.anchors for u in items if u.anchors is not None]
    anchors = None
    if rows:
        system = np.concatenate(rows, axis=1)
        q, r = np.linalg.qr(system[:, :, :3], mode="reduced")
        anchors = np.concatenate((r, q.transpose(0, 2, 1) @ system[:, :, 3:]), axis=2)
    data = {
        f.name: np.concatenate([getattr(u, f.name) for u in items])
        for f in fields(Measurements)
        if f.name not in {"anchors", "registration", "cuts", "sample_indices"}
    }
    return Measurements(
        **data,
        registration=registration,
        anchors=anchors,
        cuts=cuts,
        sample_indices=order,
    )
