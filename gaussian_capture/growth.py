"""Progressive, visibility-aware growth from sparse calibrated seed points."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .error_volume import shared_opacity, split_offsets
from .losses import freespace_crit
from .raster import T, ensure_gsplat
from .sampling import draw_epoch

GROWTH = {
    300: 88500,
    575: 117000,
    850: 152000,
    1150: 184000,
    1430: 211000,
    1760: 235000,
    2110: 247000,
    2460: 253000,
}


def _activate(params):
    x, q, s, o, c = params
    return [x, F.normalize(q, dim=1), s.exp(), o.sigmoid(), c.sigmoid()]


@torch.no_grad()
def _grow(params, optimizer, scores, target, outside=None):
    """Split both sides of the longest axis. Keep parent Adam history for one child."""
    x, q, s, o, _ = _activate(params)
    hits = scores[:, 1]
    major = s.amax(1)
    keep = (o > 0.027) & (hits > 0) & (major < 0.015)
    if int(keep.sum()) < 0.60 * len(x):
        keep = (o > 0.018) & (major < 0.016)
    if outside is not None:
        keep &= ~outside(1000 * x)
    parents = torch.where(keep)[0]
    if not len(parents):
        raise RuntimeError("No surviving points, verify cameras and input units")
    merit = scores[:, 0] / hits.clamp_min(1) * (hits.clamp(0, 32) / 32).sqrt()
    merit *= (major / 0.001).clamp(0.48, 1.7).sqrt()
    n = max(0, min(len(parents) // 2, target - len(parents)))
    ids = torch.topk(merit.masked_fill(~keep, -1), n).indices
    joint = torch.cat((parents, ids))
    offset, factor = split_offsets(q[ids], s[ids])
    delta = torch.zeros_like(x)
    delta[ids] = offset
    shrink = torch.zeros_like(s)
    shrink[ids] = factor
    split = torch.zeros_like(keep)
    split[ids] = True
    for j, old in enumerate(params):
        new = old[joint].detach()
        if n:
            if j == 0:
                new -= delta[joint]
                new[-n:] += 2 * offset
            elif j == 2:
                new += shrink[joint]
            elif j == 3:
                mask = split[joint]
                new[mask] = shared_opacity(new[mask])
        state = optimizer.state.pop(old)
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key not in state:
                continue
            state[key] = state[key][joint]
            if n:
                state[key][-n:] = 0
        params[j] = new.requires_grad_()
        optimizer.state[params[j]] = state
        optimizer.param_groups[j]["params"] = [params[j]]


def grow_cloud(
    W,
    K,
    points,
    colors,
    images,
    *,
    steps=4290,
    bg=0.802,
    holdout=(),
    outside=None,
    device="cuda",
    growth=None,
    rasterize=None,
    max_radius=249.0,
    max_spacing=19.0,
    seed=1818,
    weights=None,
):
    """Initial SfM fit. This stage alone operates in metres, including its camera translations."""
    if rasterize is None:
        rasterize, _ = ensure_gsplat()
    if growth is None:
        growth = GROWTH
    if not growth or min(growth) < 1 or min(growth.values()) < 1:
        raise ValueError("Expected a positive step to splat count schedule")
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    height, width = images.shape[1:3]
    w = T(W, device).clone()
    w[:, :3, 3] /= 1000
    k = T(K, device)
    keep = cKDTree(points).query(points, 5)[0][:, 4] < max_spacing
    if max_radius is not None:
        keep &= np.linalg.norm(points, axis=1) < max_radius
    p = points[keep]
    if len(p) < 64:
        raise ValueError(
            "Insufficient triangulation inside the capture volume, check SfM world frame"
        )
    radius = cKDTree(p).query(p, 4)[0][:, 1:].mean(1).clip(0.48, 4.0)
    params = [
        T(p / 1000, device),
        F.normalize(torch.randn(len(p), 4, device=device), dim=1),
        (T(radius / 1000, device)[:, None] * T([0.84, 0.87, 0.65], device)).log(),
        torch.full((len(p),), -1.25, device=device),
        torch.logit((T(colors[keep], device) / 255).clamp(0.022, 0.968)),
    ]
    opt = torch.optim.Adam(
        [
            {"params": [x.requires_grad_()], "lr": lr}
            for x, lr in zip(params, (0.00016, 0.003, 0.013, 0.04, 0.044))
        ],
        eps=1e-10,
        fused=True,
    )
    # Never use withheld views, even during final polish.
    source = torch.as_tensor(np.asarray(images), dtype=torch.uint8, device=device)
    ids = [i for i in range(len(images)) if i not in holdout]
    if not ids or steps <= 0:
        raise ValueError("No training views or steps")
    scores = params[0].new_zeros((len(p), 2))
    start = time.monotonic()
    print("Initial free cloud", len(p), "points", len(ids), "views", flush=True)
    for step in range(1, steps + 1):
        if (step - 1) % len(ids) == 0:
            order = draw_epoch(ids, rng, weights)
        j = int(order[(step - 1) % len(ids)])
        opt.zero_grad(set_to_none=True)
        field = _activate(params)
        col, alpha, info = rasterize(
            *field,
            w[j : j + 1],
            k[j : j + 1],
            width,
            height,
            packed=False,
            eps2d=0.14,
            absgrad=step <= max(growth),
        )
        pred = col[0] + (1.0 - alpha[0]) * bg
        alpha = alpha[0, ..., 0]
        target = source[j].float() / 255
        chroma = target.amax(-1) - target.amin(-1)
        contrast = (target.mean(-1) - bg).abs()
        mask = (chroma > 0.058) | (contrast > 0.087)
        inside = (contrast > 0.182) | (chroma > 0.09)
        empty = (contrast < 0.014) & (chroma < 0.021)
        rgb = (pred - target).abs().mean(-1)
        # Reuse the half-resolution SSIM moments, replacing its unweighted L1 term.
        loss = (rgb * (0.67 + 0.95 * mask)).mean() + 0.85 * (
            freespace_crit(pred, target) - 0.8 * rgb.mean()
        )
        loss += (
            0.021 * ((1 - alpha) * inside + alpha * empty).mean()
            + 0.00034 * field[3].mean()
        )
        loss += (
            0.00022 * (field[2].amin(1) / 0.001).mean()
            + 0.001 * (field[2].amax(1) / 0.004).clamp_min(1).mean()
        )
        loss.backward()
        with torch.no_grad():
            if step <= max(growth):
                scores[:, 0] += info["means2d"].absgrad[0].norm(dim=-1)
                radii = info["radii"][0]
                scores[:, 1] += (radii > 0).all(-1) if radii.ndim > 1 else (radii > 0)
            t = step / steps
            opt.param_groups[0]["lr"] = 0.00019 * 0.030**t
            for group, rate in zip(opt.param_groups[1:], (0.004, 0.013, 0.046, 0.043)):
                group["lr"] = rate * (1 - 0.79 * t)
            opt.step()
            params[2].clamp_(-10.85, -4.16)
            params[3].clamp_(-8, 7)
            if step in growth:
                _grow(params, opt, scores, growth[step], outside)
                scores = scores.new_zeros((len(params[0]), 2))
            if step == 1 or step % 300 == 0 or step == steps:
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite cloud loss")
                print(
                    "cloud",
                    step,
                    "count",
                    len(params[0]),
                    "loss",
                    round(loss.item(), 6),
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    with torch.no_grad():
        result = {
            name: value.cpu().numpy() for name, value in zip("xqsoc", _activate(params))
        }
        result["x"] *= 1000
        result["s"] *= 1000
        return result
