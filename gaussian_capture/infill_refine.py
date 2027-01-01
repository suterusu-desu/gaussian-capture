# SPDX-License-Identifier: MIT
"""Refit visible infill colour and redistribute opacity without moving the source field."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .backing import PhotographicBacking, local_plate
from .infill import foreground
from .losses import matte_loss, robust
from .opaque import diffuse_fit
from .visibility import observation_ids


def _moments(field, count, cameras, lenses, ids, pair, frame, bg, raster):
    """Transpose the sorted compositor, including the obstruction by the old layer."""
    x, q, s, o = field[:4]
    n = len(x) - count
    probe = x.new_zeros((len(x), 6), requires_grad=True)
    gram = x.new_zeros(count, 4, 4)
    rhs = x.new_zeros(count, 4, 3)
    mass = x.new_zeros(n, 2)
    for j in ids:
        goal = frame(j)
        matte, trust = pair.matte(j, goal, bg)
        fg = foreground(matte, trust).float()
        ext = foreground(1 - matte, trust).float()
        photo = pair.frames[pair.indices[j]].float() / 255
        h, w = goal.shape[:2]
        pix = raster(
            x,
            q,
            s,
            o,
            probe,
            cameras[j : j + 1],
            lenses[j : j + 1],
            w,
            h,
            packed=False,
            eps2d=0.15,
            near_plane=1.0,
            far_plane=5000.0,
        )[0]
        signal = torch.cat([torch.ones_like(fg), ext, fg, fg * photo], -1)
        hit = torch.autograd.grad(pix[0], probe, grad_outputs=signal)[0]
        mass += hit[:n, :2]
        view = cameras[j]
        ray = F.normalize(x[n:] + view[:3, 3] @ view[:3, :3], dim=1)
        basis = torch.cat([torch.ones_like(ray[:, :1]), ray], 1)
        gram += hit[n:, 2:3, None] * basis[:, :, None] * basis[:, None, :]
        rhs += basis[:, :, None] * hit[n:, None, 3:]
    return mass, gram, rhs


def _eligible(mask, mass):
    """Require both absolute and relative evidence of visible exterior spill."""
    if mask.shape != mass[:, 0].shape or mask.dtype != torch.bool:
        raise ValueError("Expected one boolean permission per source row")
    return torch.where(mask & (mass[:, 1] > 0.04) & (mass[:, 1] > 0.05 * mass[:, 0]))[0]


def _paired_error(pic, alpha, prior, goal, photo, delta, matte, trust):
    """Avoid trading an opening elsewhere for better coverage here."""
    solid = foreground(matte, trust)
    conf = solid * trust
    empty = foreground(1 - matte, trust)
    target = torch.where(solid, torch.maximum(matte, prior), matte)
    light = pic + (1 - alpha) * delta
    err = robust(pic - goal, 0.01) + robust(light - photo, 0.01)
    coverage = matte_loss(alpha, target, trust + conf * 6.0 + empty * 1.6)
    wrong_way = (
        4 * conf * (prior - alpha).relu() + 3 * empty * (alpha - prior).relu()
    ).sum()
    return (
        (err * trust * (1 + conf)).sum() / 3
        + 0.8 * coverage * alpha.numel()
        + wrong_way
    )


def condition(
    bundle,
    layer,
    allowed,
    frames,
    photos,
    background,
    moment_ids,
    *,
    epochs=2,
    seed=4321,
    device="cuda",
):
    """Fit an infill layer in the original scene, returning new rows plus sparse old-opacity edits.

    The layer is in x,q,s,o,c order. Supply an explicit boolean mask limiting which
    original rows may be attenuated. The returned moments, source indices and frame
    order allow callers to audit every edit. The input bundle stays unchanged.
    """
    from .freespace import _draw_freespace
    from .raster import ensure_gsplat

    train = observation_ids(bundle)
    ids = np.asarray(moment_ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) < 3
        or len(np.unique(ids)) != len(ids)
        or not np.isin(ids, train).all()
    ):
        raise ValueError("Expected distinct training views for moments")
    if not isinstance(epochs, int) or epochs < 1 or "H" not in bundle.splats:
        raise ValueError("Expected a positive epoch count and a degree-three source")
    width, height = bundle.resolution
    if frames.shape != (bundle.num_views, height, width, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected aligned RGB uint8 composites")

    def cast(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32).detach()

    base = [cast(bundle.splats[k]) for k in "xqsocH"]
    extra = [cast(a) for a in layer]
    if len(extra) != 5 or not len(extra[0]):
        raise ValueError("Expected nonempty x,q,s,o,c infill")
    n, m = len(base[0]), len(extra[0])
    if (
        any(
            b.shape != (m, *a.shape[1:]) or not torch.isfinite(b).all()
            for a, b in zip(base[:5], extra, strict=True)
        )
        or (extra[2] <= 0).any()
        or ((extra[3] <= 0) | (extra[3] >= 1)).any()
        or (extra[1].norm(dim=1) < 1e-6).any()
    ):
        raise ValueError("Invalid infill parameters")
    joint = [torch.cat([a, b]) for a, b in zip(base[:5], extra, strict=True)]
    x, q, s, o, c = joint
    cameras, lenses, bg = map(cast, (bundle.W, bundle.K, background))
    pair = PhotographicBacking(photos, frames.shape, train, device)

    def frame(j):
        return cast(np.array(frames[j])) / 255

    mass, gram, rhs = _moments(
        joint, m, cameras, lenses, ids, pair, frame, bg, ensure_gsplat()[0]
    )
    idx = _eligible(torch.as_tensor(allowed, device=device), mass)
    color, sh = diffuse_fit(gram, rhs)
    f = (gram[:, 0, 0] / 0.15).clamp(0, 1)
    start = torch.lerp(c[n:], color, f[:, None])
    slope = sh * f[:, None, None]
    damp, dc, ds, op = [
        torch.zeros_like(a, requires_grad=True) for a in (o[idx], start, slope, o[n:])
    ]
    rates = [0.034, 0.012, 0.008, 0.075]
    opt = torch.optim.Adam(
        [
            {"params": [p], "lr": lr}
            for p, lr in zip((damp, dc, ds, op), rates, strict=True)
        ]
    )
    zeros = x.new_zeros(m, 12, 3)

    def current():
        opacity = torch.cat(
            (
                o[:n].index_copy(0, idx, o[idx] * (1 - damp)),
                torch.sigmoid(torch.logit(o[n:]) + op),
            )
        )
        rgb = torch.cat([base[4], (start + dc).clamp(0, 1)])
        angular = torch.cat([base[5], torch.cat([slope + ds, zeros], 1)])
        return [x, q, s, opacity, rgb, angular]

    rng = np.random.default_rng(seed)
    order = np.hstack([rng.permutation(train) for _ in range(epochs)])
    for step, j in enumerate(order):
        for group, lr in zip(opt.param_groups, rates, strict=True):
            group["lr"] = lr * (
                0.12 + 0.88 * np.cos(0.5 * np.pi * step / len(order)) ** 2
            )
        opt.zero_grad(set_to_none=True)
        args = (cameras[j], lenses[j], bg)
        with torch.no_grad():
            _, prior = _draw_freespace(
                base, *args, res=bundle.resolution, eps=0.15, with_alpha=True
            )
        pic, a = _draw_freespace(
            current(), *args, res=bundle.resolution, eps=0.15, with_alpha=True
        )
        goal = frame(j)
        matte, trust = pair.matte(j, goal, bg)
        row = pair.indices[j]
        photo = pair.frames[row].float() / 255
        plate = local_plate(goal, photo, pair.colors[row], bg)
        loss = _paired_error(pic, a, prior, goal, photo, plate - bg, matte, trust)
        loss += 0.003 * (
            op.square().sum() * 0.02
            + ds.square().sum()
            + dc.square().sum()
            + damp.square().sum() * 0.1
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            damp.clamp_(0.0, 0.9)
            dc.clamp_(-0.18, 0.18)
            ds.clamp_(-0.20, 0.20)
            op.clamp_(-2.5, 3.0)
    with torch.no_grad():
        result = current()
        report = {
            "changed": idx,
            "attenuated": result[3][idx],
            "original": o[idx],
            "risk": mass[idx],
            "gram": gram,
            "rhs": rhs,
        }
        report.update({k: a[n:] for k, a in zip("xqsocH", result, strict=True)})
        if not all(torch.isfinite(value).all() for value in report.values()):
            raise ValueError("Nonfinite fitted parameters")
        return {k: v.cpu().numpy() for k, v in report.items()} | {
            "train": order,
            "moment_ids": ids,
        }
