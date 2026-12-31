"""Fuse visible, opaque layers of a calibrated Gaussian volume into oriented points."""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import binary_opening, distance_transform_edt, label

from .surface import Surface, _smooth, beside_jump, crossings, fuse, limits
from .visibility import fingerprint, observation_ids


def depth_features(z, rgb, start, step, bins):
    """Linear splatting preserves the first moment between adjacent bins."""
    at = ((z - start) / step).clamp(0, bins - 1)
    index = at.long().clamp_max(bins - 2)
    fraction = at - index
    weights = z.new_zeros(len(z), bins)
    weights.scatter_(1, index[:, None], (1 - fraction)[:, None])
    weights.scatter_(1, index[:, None] + 1, fraction[:, None])
    return torch.cat((rgb, weights), 1)


def depth_layer(image, alpha, start, step, voxel):
    """Integrate just the layer around half opacity, separating rear leaks.

    An expected depth can be millimetres too deep from only one percent of
    light transmitted to the opposite side of the subject. Retain a dominant,
    narrow layer, reject translucent rays and avoid averaging across jumps.
    """
    values = image / alpha[..., None].clamp_min(1e-6)
    hist = values[..., 3:]
    mid = (hist.cumsum(-1) < 0.5).sum(-1)
    offsets = torch.arange(hist.shape[-1], device=image.device) - mid[..., None]
    local = hist * (offsets.abs() <= 1)
    mass = local.sum(-1)
    delta = (local * offsets).sum(-1) / mass.clamp_min(1e-6)
    depth = start + (mid + delta) * step
    known = (alpha > 0.97) & (depth > 0) & (mass > 0.65)
    jump = beside_jump(depth[None], known[None], limit=4 * voxel, reach=1)[0]
    trust = (known & ~jump) * mass.square()
    clear, mass = _smooth(depth, trust, 1.0)
    return clear, trust * (mass > 0.05), values[..., :3]


def training_views(bundle, maximum):
    """Space the work over the actual training sequence, preserving frame IDs."""
    ids = observation_ids(bundle)
    if min(maximum, len(ids)) < 3:
        raise ValueError("Need at least three training cameras")
    count = min(maximum, len(ids))
    return ids[np.arange(count) * len(ids) // count]


def outline_lines(inside, count=128):
    """Supporting lines of the principal component at half opacity.

    Pixel centres are at half integers. The half-pixel shift estimates the
    boundary between foreground and background. Omit lines cut by the frame.
    """
    components, total = label(binary_opening(inside))
    if not total:
        raise ValueError("No connected opaque silhouette")
    largest = np.bincount(components.ravel())[1:].argmax() + 1
    mask = components == largest
    rows = np.flatnonzero(mask.any(1))
    x = np.r_[mask.argmax(1)[rows], mask.shape[1] - 1 - mask[:, ::-1].argmax(1)[rows]]
    xy = np.column_stack((x, np.tile(rows, 2))) + 0.5
    angle = np.arange(count) * (2 * np.pi / count)
    normal = np.column_stack((np.cos(angle), np.sin(angle)))
    projection = normal @ xy.T
    extent = projection.max(1) + 0.5
    touch = xy[projection.argmax(1)]
    clipped = ((touch < 1) | (touch > np.array(mask.shape[::-1]) - 1)).any(1)
    lines = np.column_stack((normal, -extent))
    lines[clipped] = 0
    return lines


@torch.no_grad()
def measure(
    bundle, *, voxel=0.8, maximum=128, device="cuda", rasterize=None, outlines=None
):
    """Use the same footprint and transmittance as the RGB renderer.

    Neither the input photographs, any earlier surface nor the sparse
    calibration points supply depths. Colour here is composited DC only.
    """
    ids = training_views(bundle, maximum)
    if not np.isfinite(voxel) or voxel <= 0:
        raise ValueError("Expected a positive voxel size")
    if rasterize is None:
        from .raster import ensure_gsplat

        rasterize = ensure_gsplat()[0]

    def cast(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    x, q, s, o, c = (cast(bundle.splats[key]) for key in "xqsoc")
    w, k = cast(bundle.W), cast(bundle.K)
    support = x[o > 0.05]
    if not len(support):
        raise ValueError("No substantial opacity")
    low = support.amin(0).cpu().numpy() - 6 * voxel
    high = support.amax(0).cpu().numpy() + 6 * voxel

    def maps():
        for j in ids:
            view = w[j]
            z = x @ view[2, :3] + view[2, 3]
            start = z.min()
            bins = 93
            step = ((z.max() - start) / (bins - 1)).clamp_min(voxel)
            features = depth_features(z, c, start, step, bins)
            image, alpha, _ = rasterize(
                x,
                q,
                s,
                o,
                features,
                view[None],
                k[j : j + 1],
                *bundle.resolution,
                packed=False,
                eps2d=0.15,
                near_plane=1.0,
                far_plane=5000.0,
            )
            coverage = alpha[0, ..., 0]
            layer = depth_layer(image[0], coverage, start, step, voxel)
            if not (coverage >= 0.5).any():
                raise ValueError("Empty training view")
            inside = (coverage >= 0.5).cpu().numpy()
            if outlines is not None:
                outlines.append(outline_lines(inside))
            outside = distance_transform_edt(~inside)
            yield view, k[j], *layer, cast(outside)

    volume, bound, start, step = fuse(
        maps(), low, high, voxel=voxel, band=4 * voxel, device=device
    )
    skin = crossings(volume, bound, start, step)
    rim = limits(bound, start, step, skin.position)
    return Surface(
        *(
            np.concatenate(pair)
            for pair in zip(vars(skin).values(), vars(rim).values(), strict=True)
        )
    )


def write_surface(source, out, *, maximum=128, **options):
    """Record the exact geometry, cameras, split and contributing view IDs."""
    from .bundle import read_bundle

    b = read_bundle(source)
    outlines = []
    surface = measure(b, maximum=maximum, outlines=outlines, **options)
    surface.save(
        out,
        geometry=fingerprint(b),
        views_used=training_views(b, maximum),
        outlines=outlines,
    )
    return surface
