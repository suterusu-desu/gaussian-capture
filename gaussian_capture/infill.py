# SPDX-License-Identifier: MIT
"""Fill missing optical depth on a measured surface, preserving the source field."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .backing import PhotographicBacking
from .visibility import observation_ids


def foreground(matte, trust, radius=2):
    """Require an opaque, reliable neighbourhood on the two backdrops."""
    good = (matte > 0.95) & (trust > 0.8)
    bad = F.pad((~good[..., 0]).float()[None], (radius,) * 4, value=1)
    return (F.max_pool2d(bad, 2 * radius + 1, 1)[0] == 0)[..., None]


def project(points, view, lens, size):
    """Project onto a half-pixel centred image. Never clamp an outside ray to a valid one."""
    height, width = size
    xyz = points @ view[:3, :3].T + view[:3, 3]
    uv = xyz @ lens.T
    uv = uv[:, :2] / uv[:, 2:].clamp_min(1e-6)
    scale = points.new_tensor([width, height])
    valid = (xyz[:, 2] > 0) & (uv >= 0.5).all(1) & (uv <= scale - 0.5).all(1)
    return 2 * uv / scale - 1, valid


def sample(image, grid):
    return F.grid_sample(
        image.permute(2, 0, 1)[None], grid[None, None], align_corners=False
    )[0, :, 0].T


def support(measured, parent, trust, opaque):
    """Marginal benefit and risk of inserting opacity, independent of the ordering of the layers."""
    through = 1.0 - parent
    gain = (measured - parent).relu() * through * trust * opaque
    # Empty rays still carry risk if their current alpha is zero.
    risk = (1.0 - measured) * trust * through
    return torch.cat((gain, risk, opaque.float()), dim=-1)


def correction_loss(insert, parent, measured, trust, opaque, spill):
    """Loss on the exact change in total coverage, with no trainable source colours or geometry."""
    delta = (1.0 - parent) * insert
    # Only reward added density on corroborated foreground. Mixed rays can veto an overshoot.
    room = (measured - parent).relu()
    charge = (1.0 - measured) * delta + (delta - room).relu().square()
    reward = delta * (2 * room - delta) * opaque
    return ((spill * charge - reward) * trust).sum()


def _validate(bundle, ids, points, normals, visible):
    train = observation_ids(bundle)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) != len(np.unique(ids))
        or len(ids) < 3
        or not np.isin(ids, train).all()
    ):
        raise ValueError("Expected distinct training cameras")
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or normals.shape != points.shape
        or not np.isfinite(points).all()
        or not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-4)
        or visible.dtype != np.bool_
        or visible.shape != (len(ids), len(points))
    ):
        raise ValueError(
            "Expected surface points, unit outward normals and per-camera visibility"
        )


@torch.no_grad()
def observations(
    bundle, frames, photos, background, ids, points, normals, visible, *, device
):
    """Accumulate first-hit foreground evidence and save only the parent rays needed for the solve.

    IDs and rows of visibility must be in the same order. Visibility is for the surface
    anchors. A background contradiction vetoes even a back-facing anchor, since the
    proposed layer could be visible through a hole on the opposite side.
    """
    from .freespace import _draw_freespace

    ids, points, normals, visible = map(np.asarray, (ids, points, normals, visible))
    _validate(bundle, ids, points, normals, visible)
    w, h = bundle.resolution
    if frames.shape != (bundle.num_views, h, w, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected aligned RGB uint8 composites")
    backing = PhotographicBacking(photos, frames.shape, ids, device)

    def cast(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    x, n, bg = map(cast, (points, normals, background))
    field = [cast(bundle.splats[k]) for k in "xqsocH" if k in bundle.splats]
    cameras, lenses = cast(bundle.W), cast(bundle.K)
    accum = x.new_zeros(len(x), 9)
    cache = []
    for row, i in enumerate(ids):
        view, lens = cameras[i], lenses[i]
        goal = cast(np.array(frames[i])) / 255
        matte, trust = backing.matte(i, goal, bg)
        opaque = foreground(matte, trust)
        _, alpha = _draw_freespace(field, view, lens, bg, res=(w, h), with_alpha=True)
        grid, valid = project(x, view, lens, (h, w))
        seen = valid & torch.as_tensor(visible[row], device=device)
        score = support(matte, alpha, trust, opaque)
        gain, risk, solid = sample(score, grid).T
        eligible = seen & (solid > 0.95)
        rgb = sample(goal, grid)
        # Prioritize views that see a hole. A small amount of diffuse support from
        # the other visible cameras keeps isolated underexposures from dominating.
        weight = (gain + 0.005) * eligible
        accum[:, 0] += gain * eligible
        accum[:, 1] += risk * valid
        accum[:, 2] += eligible
        accum[:, 3] += seen
        accum[:, 4] += eligible & (gain > 0.01)
        accum[:, 5] += weight
        accum[:, 6:] += weight[:, None] * rgb
        cache.append(torch.cat([alpha, matte, trust, opaque], -1).half())
    return x, n, accum, torch.stack(cache), cameras[ids], lenses[ids]


def tangent_quaternions(normals):
    """Rotate the short, local z axis to the surface normal, including the antipode."""
    v = torch.stack((-normals[:, 1], normals[:, 0], torch.zeros_like(normals[:, 0])), 1)
    q = torch.cat((1 + normals[:, 2:], v), 1)
    q[q.norm(dim=1) < 1e-6] = q.new_tensor([0, 1, 0, 0])
    return F.normalize(q, dim=1)


def solve(evidence, *, spacing, offsets=(1.5, 5.0), spill=2.0, epochs=4, seed=913):
    """Optimize opacity alone, behind the visible surface, on the same cameras as observations().

    Returns source site indices, inward distances and the new layer in x,q,s,o,c order.
    The distance multipliers are expressed in units of sample spacing.
    """
    from .raster import ensure_gsplat

    if (
        not np.isfinite(spacing)
        or spacing <= 0
        or not len(offsets)
        or not np.all(np.isfinite(offsets))
        or min(offsets) < 0
        or not np.isfinite(spill)
        or spill <= 0
        or epochs < 1
    ):
        raise ValueError(
            "Expected positive spacing, spill weight and epochs and finite inward offsets"
        )
    points, normals, evidence_sum, cache, cameras, lenses = evidence
    gain, _, solid, seen, count, weight = evidence_sum[:, :6].T
    mask = (count >= 3) & (solid >= 0.65 * seen) & (gain > 0.08) & (weight > 0)
    idx = torch.where(mask)[0].repeat(len(offsets))
    if not len(idx):
        raise ValueError("No repeated, visible coverage deficit")
    distance = (
        points.new_tensor(offsets).repeat_interleave(len(idx) // len(offsets)) * spacing
    )
    x = points[idx] - normals[idx] * distance[:, None]
    q = tangent_quaternions(normals[idx])
    s = x.new_tensor([0.94, 0.94, 0.36]).expand_as(x).contiguous() * spacing
    c = evidence_sum[idx, 6:] / weight[idx, None]
    rasterization, _ = ensure_gsplat()
    logit = x.new_full((len(x),), -2.0, requires_grad=True)
    opt = torch.optim.Adam([logit], lr=0.15)
    rng = np.random.default_rng(seed)
    h, w = cache.shape[1:3]
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = 0.15 / (1 + 0.3 * epoch)
        for i in rng.permutation(len(cache)):
            opt.zero_grad(set_to_none=True)
            opacity = logit.sigmoid()
            _, insert, _ = rasterization(
                x,
                q,
                s,
                opacity,
                c,
                cameras[i : i + 1],
                lenses[i : i + 1],
                w,
                h,
                packed=False,
                eps2d=0.15,
                near_plane=1.0,
                far_plane=5000.0,
            )
            loss = correction_loss(insert[0], *cache[i].float().split(1, -1), spill)
            (loss + 1e-4 * opacity.sum()).backward()
            opt.step()
            # Below the kernel cutoff there is no gradient to recover opacity.
            with torch.no_grad():
                logit.clamp_(-5.2, 4.0)
    with torch.no_grad():
        opacity = logit.sigmoid()
        if not torch.isfinite(opacity).all():
            raise ValueError("Nonfinite opacity solve")
        keep = opacity > 0.015
        return idx[keep], distance[keep], [v[keep] for v in (x, q, s, opacity, c)]
