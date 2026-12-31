"""Regularize the directional colour of opaque subjects at moving outlines.

On an inconsistent silhouette one lobe can explain a patch of background
in one view and be many times brighter than the measured foreground in
another. Measure which primitives actually composite there, then estimate
their colour from the opaque interiors in *other* views of the same volume.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def diffuse_fit(gram, rhs):
    """Fit RGB = mean + gradient dot (direction - mean direction).

    Ridge on the slopes keeps unobserved angles from extrapolating wildly.
    The constant is unpenalized. Encode the three slopes in real SH order.
    """
    mass = gram[:, :1, :1].clamp_min(1e-8)
    direction = gram[:, 1:, :1] / mass
    mean = rhs[:, :1] / mass
    covariance = gram[:, 1:, 1:] / mass - direction @ direction.mT
    cross = rhs[:, 1:] / mass - direction @ mean
    slope = torch.linalg.solve(
        covariance + 0.05 * torch.eye(3, device=gram.device, dtype=gram.dtype), cross
    )
    color = (mean - direction.mT @ slope).squeeze(1)
    harmonics = torch.stack((-slope[:, 1], slope[:, 2], -slope[:, 0]), 1)
    return color.clamp(0, 1), harmonics / 0.4886025119029199


def edge_statistics(field, pair, cameras, lenses, target, background, rasterize):
    """Accumulate visible area and directional moments in training views."""
    x, q, s, o = field[:4]
    gram = x.new_zeros(len(x), 4, 4)
    rhs = x.new_zeros(len(x), 4, 3)
    area = x.new_zeros(len(x), 2)
    probe = x.new_zeros(len(x), 6, requires_grad=True)
    for j in pair.indices:
        w = cameras[j]
        photo = pair.frames[pair.indices[j]].float() / 255
        h, width = photo.shape[:2]
        coverage, trust = pair.matte(j, target(j), background)
        with torch.enable_grad():
            render, alpha, _ = rasterize(
                x,
                q,
                s,
                o,
                probe,
                w[None],
                lenses[j : j + 1],
                width,
                h,
                packed=False,
                eps2d=0.15,
                near_plane=1.0,
                far_plane=5000.0,
            )
            # An ignored backdrop ray still tells us this is an unstable edge.
            # Only the eroded, opaque region supplies foreground RGB.
            thin = torch.minimum(coverage, alpha[0].detach()) < 0.60
            edge = F.max_pool2d(thin.permute(2, 0, 1).float(), 5, 1, 2).permute(1, 2, 0)
            solid = trust * (1 - edge) * (coverage > 0.97)
            sample = torch.cat((torch.ones_like(edge), edge, solid, solid * photo), -1)
            hit = torch.autograd.grad(render[0], probe, grad_outputs=sample)[0]
        area += hit[:, :2]
        ray = F.normalize(x + w[:3, 3] @ w[:3, :3], dim=1)
        basis = torch.cat((torch.ones_like(ray[:, :1]), ray), 1)
        gram += (basis * hit[:, 2:3])[:, :, None] * basis[:, None, :]
        rhs += basis[:, :, None] * hit[:, None, 3:]
    return area, gram, rhs


@torch.no_grad()
def opaque_rim(field, pair, cameras, lenses, target, background):
    """Replace only exposed, observed colour. Positions and coverage are fixed."""
    from .raster import ensure_gsplat

    area, gram, rhs = edge_statistics(
        field, pair, cameras, lenses, target, background, ensure_gsplat()[0]
    )
    fraction = area[:, 1] / area[:, 0].clamp_min(1e-8)
    blend = ((fraction - 0.025) / 0.07).clamp(0, 1)
    blend *= (gram[:, 0, 0] / 0.25).clamp(0, 1)
    if len(field) == 5:
        mean = (rhs[:, 0] / gram[:, :1, 0].clamp_min(1e-8)).clamp(0, 1)
        return [*field[:4], torch.lerp(field[4], mean, blend[:, None])]
    color, sh = diffuse_fit(gram, rhs)
    rgb = torch.lerp(field[4], color, blend[:, None])
    h = field[5]
    low = torch.zeros_like(h)
    low[:, :3] = sh
    return [*field[:4], rgb, torch.lerp(h, low, blend[:, None, None])]


def condition_detail(field, area, gram, rhs):
    """Condition exposed colors without changing a single footprint or row.

    When no interior ray supports the lobe, keep its DC and damp angular
    extrapolation. Fully hidden splats have zero measured exposure.
    """
    fraction = area[:, 1] / area[:, 0].clamp_min(1e-7)
    amount = ((fraction - 0.06) / 0.28).clamp(0, 1)
    confidence = (gram[:, 0, 0] / 0.75).clamp(0, 1)
    color, low = diffuse_fit(gram, rhs)
    rgb = torch.lerp(field[4], color, (amount * confidence)[:, None])
    result = [*field[:4], rgb]
    if len(field) > 5:
        fit = torch.zeros_like(field[5])
        fit[:, :3] = low * confidence[:, None, None]
        result.append(torch.lerp(field[5], fit, amount[:, None, None]))
    return result


def angular_color(field, reference, cameras, lenses, pair, background, steps):
    """Fit broad color through a placed still and the original training orbit.

    The high-frequency ownership mask of closeup must not cut holes in a
    low-frequency color target. The soft, pooled error averages over detail
    shifts. Keep all geometric parameters and DC fixed.
    """
    import numpy as np
    from PIL import Image

    from .cutout import coverage
    from .freespace import _draw_freespace
    from .losses import at_rate, make_optimizer

    def cast(value):
        return torch.as_tensor(value, dtype=field[0].dtype, device=field[0].device)

    width, height = reference.resolution
    scale = min(1, 1024 / max(width, height))
    size = (round(width * scale), round(height * scale))
    if min(size) < 16:
        raise ValueError("Still too small to measure broad color")
    k = cast(reference.K.copy())
    k[0] *= size[0] / width
    k[1] *= size[1] / height
    with Image.open(reference.image) as photo:
        raw = np.array(photo.convert("RGB").resize(size, Image.Resampling.LANCZOS))
    target = cast(raw) / 255
    inside = cast(coverage(raw)[0]) > 0.98
    valid = 1 - F.max_pool2d((~inside).float()[None, None], 15, 1, 7)[0, 0]
    h = field[-1].detach().clone()
    opt = make_optimizer([(h, 0.0035)])
    data = [*field[:-1], h]
    rng = np.random.default_rng(104)
    ids = np.asarray(list(pair.indices))
    dims = (pair.frames.shape[2], pair.frames.shape[1])
    w = cast(reference.W.copy())
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        at_rate(opt, 0.1 + 0.9 * np.cos(0.5 * np.pi * i / steps) ** 2)
        pred, a = _draw_freespace(data, w, k, background, res=size, with_alpha=True)
        error = (pred - target) * valid[:, :, None] * (a.detach() > 0.995)
        mean = F.avg_pool2d(error.permute(2, 0, 1), 5, 1, 2)
        (mean.square() + 0.0001).sqrt().mean().backward()
        if i == 0:
            if not (valid.bool() & (a[..., 0] > 0.995)).any():
                raise ValueError("Still has no opaque overlap")
            active = h.grad.abs().sum((1, 2)) > 1e-12
        j = int(rng.choice(ids))
        video, alpha = _draw_freespace(
            data,
            cameras[j],
            lenses[j],
            background,
            res=dims,
            with_alpha=True,
        )
        photo = pair.frames[pair.indices[j]].float() / 255
        miss = ((video - photo).square() + 0.0001).sqrt()
        (1.5 * (miss * (alpha.detach() > 0.995)).mean()).backward()
        h.grad.mul_(active[:, None, None])
        opt.step()
    return [*field[:-1], h.detach()]


def balance(
    source,
    targets,
    photos,
    background,
    out,
    *,
    still=None,
    steps=360,
    device="cuda",
    export_ply=True,
):
    """A color-only pass for an opaque scene after detail optimization."""
    from pathlib import Path

    import numpy as np

    from .backing import PhotographicBacking
    from .bundle import read_bundle
    from .raster import ensure_gsplat
    from .refine import write_refinement
    from .visibility import fingerprint, observation_ids

    if Path(out).exists():
        raise FileExistsError("Use a new bundle path")
    b = read_bundle(source)
    if b.sh_degree not in (0, 3) or not all(
        np.isfinite(x).all() for x in b.splats.values()
    ):
        raise ValueError("Expected finite DC or degree-three splats")
    if still is not None:
        reference = next((v for v in b.stills if v.id == still), None)
        if reference is None or not b.sh_degree or steps < 1:
            raise ValueError("Supply a registered still, SH and positive steps")
    frames = np.load(targets, mmap_mode="r", allow_pickle=False)
    width, height = b.resolution
    if frames.shape != (b.num_views, height, width, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected aligned composited RGB uint8 frames")
    if np.shape(background) != (3,) or not all(0 <= v <= 1 for v in background):
        raise ValueError("Expected RGB background in [0,1]")

    def cast(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    names = "xqsocH" if b.sh_degree else "xqsoc"
    fields = [cast(b.splats[key]) for key in names]
    pair = PhotographicBacking(
        np.load(photos, mmap_mode="r", allow_pickle=False),
        frames.shape,
        observation_ids(b),
        device,
    )
    w, k, bg = cast(b.W), cast(b.K), cast(background)
    stats = edge_statistics(
        fields,
        pair,
        w,
        k,
        lambda j: cast(np.array(frames[j])) / 255,
        bg,
        ensure_gsplat()[0],
    )
    result = condition_detail(fields, *stats)
    del stats
    if still is not None:
        result = angular_color(result, reference, w, k, pair, bg, steps)
    splats = dict(b.splats)
    for key, value in zip(names[4:], result[4:], strict=True):
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite balanced colors")
        splats[key] = value.cpu().numpy()
    meta = dict(b.manifest.get("metadata", {}))
    meta["balance"] = {
        "geometry": fingerprint(b),
        "still": still,
        "steps": steps if still else 0,
    }
    return write_refinement(b, out, splats, meta, export_ply)
