# SPDX-License-Identifier: MIT
"""Recover sub-pixel thickness only at photographically unsupported streaks.

Classic rasterization adds a screen covariance in pixels at every projection.
At capture scale this can be almost the whole width of an edge-on sheet.
Under magnification the same pixel filter covers much less of the object.
Use calibrated higher resolution photographs to locate the unsupported
detail and restore part of the missing variance to the actual 3D primitive.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from ._observations import Observer, _kernel, _Projection
from .drift import _calibration
from .fringe import _ramp
from .orbits import training_indices

# Two 19-pixel convolutions and the local 5-pixel match contribute to a
# single derivative sample. Use the same support for masks and tile halos.
_HALO = 2 * 9 + 2


def _pitch(bundle):
    """Conservative world units per pixel at the finest training observation."""
    x = bundle.splats["x"]
    width, height = bundle.resolution
    ids = training_indices(bundle.num_views, bundle.splits)
    _calibration(bundle.W[ids], bundle.K[ids])
    best = np.full(len(x), np.inf)
    for j in ids:
        w, k = bundle.W[j], bundle.K[j]
        p = x @ w[:3, :3].T + w[:3, 3]
        depth = p[:, 2]
        u, v = p[:, :2].T / np.where(depth > 0, depth, 1)
        col = u * k[0, 0] + k[0, 2]
        row = v * k[1, 1] + k[1, 2]
        inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
        # Upper bound on ||d(pixel)/d(world)||, including oblique rays.
        # Including occluded observations can only lower the correction.
        limit = max(k[0, 0], k[1, 1]) * np.sqrt(1 + u * u + v * v)
        np.minimum(best, depth / limit, out=best, where=inside & (depth > 0))
    best[~np.isfinite(best)] = 0
    return best


def _discrepancy(image, photo):
    """Signed local contrast absent even in a 5-pixel neighbourhood."""
    import cv2

    def high(x):
        return x - cv2.GaussianBlur(x, (19, 19), 2.6)

    shown = high(image)
    actual = high(photo)
    area = np.ones((5, 5), "u1")
    # Unlike a direct RGB residual this tolerates small alignment, exposure
    # and white balance differences. Allow one code value of quantization.
    lo = cv2.erode(actual, area) - 1 / 255
    hi = cv2.dilate(actual, area) + 1 / 255
    error = shown - np.clip(shown, lo, hi)
    # The interior transpose of the high-pass operator for the error
    # derivative. The outer image edge uses the same reflection convention
    # as the forward pass. Internal tile boundaries are discarded.
    return np.abs(shown).mean(2), np.abs(error).mean(2), high(error)


def _measure(projection, cloud, photo, matte, background, *, tile=1024):
    """Measure mass, contrast, unexplained contrast, its adjoint and coverage.

    Tiles share the exact full-frame ellipses and stable depth order. Keep a
    halo for both convolutions. Only the disjoint tile interiors cast votes.
    """
    import cv2

    height, width = photo.shape[:2]
    measurements = np.zeros((projection.count, 5))
    if not len(projection._ids):
        return measurements
    _, fields = projection.fields(cloud)
    _, uv, _, _, _, order = fields
    x, y = uv.T
    rx, ry = projection._bound
    scan = _kernel()
    pad = _HALO
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            right, bottom = min(left + tile, width), min(top + tile, height)
            l, t = max(left - pad, 0), max(top - pad, 0)
            r, b = min(right + pad, width), min(bottom + pad, height)
            hit = (x + rx >= l) & (x - rx < r) & (y + ry >= t) & (y - ry < b)
            indices = order[hit[order]]
            if not len(indices):
                continue
            depth, pos, conic, opacity, rgb = (a[indices] for a in fields[:5])
            pos -= np.asarray([l, t], dtype=pos.dtype)
            local = depth, pos, conic, opacity, rgb, np.arange(len(indices))
            empty = np.empty((b - t, r - l, 0), "f")
            frame, alpha, _, _ = scan(*local, empty, None, None)
            shown = frame[..., :3] + (1 - alpha[..., None]).astype("f") * background
            original = photo[t:b, l:r].astype("f") / 255
            contrast, excess, gradient = _discrepancy(shown, original)
            mask = np.zeros(alpha.shape, "f")
            mask[top - t : bottom - t, left - l : right - l] = 1
            if matte is not None:
                mask *= matte[t:b, l:r] / np.float32(255)
            # An isolated filament can be opaque at its peak. Probe the
            # neighbourhood's minimum alpha so open sides still protect it.
            coverage = cv2.erode(alpha.astype("f"), np.ones((5, 5), "u1"))
            probes = np.stack(
                (mask, mask * contrast, mask * excess, mask * coverage), axis=2
            )
            target = shown - mask[..., None] * gradient
            _, _, votes, slope = scan(*local, probes, shown, target)
            sites = projection._ids[indices]
            measurements[sites, :3] += votes[:, :3]
            measurements[sites, 3] += slope
            measurements[sites, 4] += votes[:, 3]
    return measurements


def _evidence(bundle, view, pitch, eps2d, background):
    cloud = bundle.splats
    projection = _Projection(
        *(cloud[k] for k in "xqso"),
        view.W,
        view.K,
        eps2d=eps2d,
        near_plane=1e-6,
    )
    signal = np.zeros((bundle.num_splats, 2))
    if not len(projection._ids):
        return signal
    ids = projection._ids
    # A crop alone supplies no new spatial information. Demand magnification
    # on both sensor axes relative to the best primary sample at this site.
    zoom = min(view.K[0, 0], view.K[1, 1]) * pitch[ids] / projection._depth
    if np.max(zoom) <= 2:
        return signal
    with Image.open(view.image) as source:
        photo = np.asarray(source.convert("RGB"))
    matte = None
    if view.matte is not None:
        import cv2

        with Image.open(view.matte) as source:
            matte = np.asarray(source.convert("L"))
        # Do not allow masked-out texture to influence a vote through the
        # contrast filter on the other side of the boundary.
        matte = cv2.erode(matte, np.ones((2 * _HALO + 1,) * 2, "u1"))
    mass, detail, residual, gradient, coverage = _measure(
        projection, cloud, photo, matte, background
    )[ids].T
    a, b, c = (v.astype(float) for v in projection._conic)
    spread = np.hypot(a - c, 2 * b)
    aspect = np.sqrt((a + c + spread) / np.maximum(a + c - spread, 1e-20))
    # Require a pencil-thin projection or a positive derivative through the
    # entire stack. Opposite-colour layers can form a single false streak.
    area = np.maximum(mass, 0.1)
    line = _ramp((aspect - 1.5) / 2)
    cause = _ramp((gradient / area) / 0.00035)
    excess = residual / np.maximum(detail, 1e-7)
    visible = _ramp((mass - 0.2) / 1.0) * _ramp((zoom - 2) / 1.5)
    opaque = coverage / area
    interior = _ramp((opaque - 0.52) / 0.38)
    excess_strength = _ramp((residual / area - 0.00005) / 0.00055)
    rejected = excess_strength * _ramp((excess - 0.015) / 0.12)
    signal[ids, 0] = visible * interior * np.maximum(line, cause) * rejected
    # A second camera resolving the same thin feature is counter-evidence.
    supported = _ramp((detail / area - 0.01) / 0.03) * _ramp((0.05 - excess) / 0.04)
    exposed = _ramp((0.60 - opaque) / 0.38)
    signal[ids, 1] = visible * np.maximum(line * supported, exposed)
    return signal


def _adjust(cloud, pitch, confidence, eps2d):
    result = cloud.copy()
    s = cloud["s"]
    axes = np.sort(s, axis=1)
    # Leave point-like texture and resolved fibres alone. The only axes
    # that may expand are smaller than the original low-pass footprint.
    long = _ramp((axes[:, 2] / np.maximum(pitch, 1e-20) - 0.32) / 0.65)
    shape = _ramp((axes[:, 2] / axes[:, 0] - 3) / 4)
    strength = confidence * shape * long
    variance = eps2d * pitch**2
    mask = (strength > 0) & (axes[:, 0] ** 2 < variance)
    if not mask.any():
        return result
    old = s[mask].astype(float) ** 2
    floor = variance[mask, None]
    new = old + strength[mask, None] * np.maximum(floor - old, 0)
    # Preserve the integrated density of the effective 3D ellipsoid at the
    # training bandwidth. This is a capture-space invariant, not an assertion
    # that the nonlinear compositing of every ray remains identical.
    gain = np.sqrt(np.prod((old + floor) / (new + floor), axis=1))
    result["s"] = s.copy()
    result["s"][mask] = np.sqrt(new)
    result["o"] = cloud["o"].copy()
    opacity = cloud["o"][mask]
    result["o"][mask] = opacity * gain.reshape(opacity.shape)
    # Source row lineage still holds, but previous visibility measurements
    # refer to a different field. A subsequent fringe pass can remeasure it.
    result.pop("fringe_fraction", None)
    result.pop("fringe_views", None)
    return result


def resolve_detail(bundle, view_ids, *, eps2d=0.15, background=0.8, progress=None):
    """Return calibrated splats with unsupported sub-pixel streaks corrected.

    Name independent, registered photographs of the same static subject.
    This CPU pass uses the classic rasterization convention. Supply the same
    screen variance used for the primary fit, in squared pixels. A masked
    photograph restricts the measurement to its foreground. No primary
    photograph or reserved camera participates in the detail measurements.
    Unchanged arrays are shared with the input bundle.
    """
    if isinstance(view_ids, str):
        raise TypeError("Supply a sequence of calibrated detail view IDs")
    wanted = list(view_ids)
    if not wanted or len(wanted) != len(set(wanted)):
        raise ValueError("Expected one or more distinct detail view IDs")
    by_id = {v.id: v for v in bundle.stills}
    if set(wanted) - by_id.keys():
        raise ValueError("Unknown detail view ID")
    if bundle.frame_paths:
        if len(bundle.frame_paths) != bundle.num_views:
            raise ValueError("Expected a frame path for each camera")
        train = set(training_indices(bundle.num_views, bundle.splits))
        held = {p.resolve() for j, p in enumerate(bundle.frame_paths) if j not in train}
        for key in wanted:
            v = by_id[key]
            if v.image in held or v.matte in held:
                raise ValueError("A reserved image cannot provide detail evidence")
    if not 0 < eps2d < np.inf:
        raise ValueError("Expected positive finite primary screen variance")
    plate = np.asarray(background, dtype=np.float32)
    if plate.shape not in ((), (3,)) or not ((plate >= 0) & (plate <= 1)).all():
        raise ValueError("Expected scalar or RGB background in [0,1]")
    Observer(bundle, eps=eps2d)
    if any(bundle.splats[field].dtype.kind != "f" for field in ("s", "o")):
        raise TypeError("Detail refinement requires floating scales and opacity")
    for key in wanted:
        by_id[key].check_files()
    pitch = _pitch(bundle)
    evidence = np.zeros((bundle.num_splats, 2))
    denominator = max(1.0, max(by_id[key].weight for key in wanted))
    for key in wanted:
        if progress:
            progress(f"Measuring native detail in {key}")
        view = by_id[key]
        votes = _evidence(bundle, view, pitch, eps2d, plate)
        evidence = np.maximum(evidence, (view.weight / denominator) * votes)
    if not np.isfinite(evidence).all():
        raise FloatingPointError("Nonfinite detail measurement")
    confidence = evidence[:, 0] * (1 - evidence[:, 1])
    result = _adjust(bundle.splats, pitch, confidence, eps2d)
    if progress:
        changed = (result["s"] != bundle.splats["s"]).any(axis=1).sum()
        progress(f"Adjusted widths of {changed} of {bundle.num_splats} primitives")
    return result
