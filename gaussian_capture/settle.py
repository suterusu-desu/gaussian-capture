"""Settle the cameras of a capture on the outlines of its subject.

Registration links pixels of neighboring frames. That is exact from one frame
to the next, but on a subject with little texture small errors add up on the
way around it. If the camera seems to turn faster than it did, all links still
agree and the subject comes out too flat there. The outlines tell, since they
lie much deeper than the skin that faces the camera.

Here both are solved together. The links hold the lens and the motion from
frame to frame. The outlines of the measured surface correct the slow rest.
The surface is measured again with the new cameras, for a few rounds.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .placing import agreed, blurred, slope
from .surface_hold import sheet

BLURS = (5.0, 2.5, 1.2)  # pixels, one step each


def outlines(inside, alpha, depth, W, K, center, sigma, *, thick=16.0):
    """Least squares for the motion that brings a model onto photographed outlines.

    `inside` is the coverage of the subject in the photographs, `alpha` and
    `depth` are what the model shows, all (N, 1, H, W). The seven unknowns are
    those of `dense_bundle.move`: a turn about `center` and a shift, in camera
    axes, and the log focal length at constant size of the subject. Returns
    matrices and right sides in squared pixels, summed over every pixel of
    outline, and the mean distance of the outlines of each view in pixels.
    Places that differ by more than `thick` pixels do not count.
    """
    n, _, h, w = inside.shape
    # The outline moves with its rim, which lies deeper than the pixels within.
    rim = torch.hypot(*slope(alpha)) * alpha
    mass = blurred(rim, 2 * sigma)
    z = blurred(depth * rim, 2 * sigma) / mass.clamp_min(1e-9)
    z = torch.where(mass > 1e-6, z, depth)[:, 0].clamp_min(1e-3)
    v, u = torch.meshgrid(
        torch.arange(h, device=inside.device) + 0.5,
        torch.arange(w, device=inside.device) + 0.5,
        indexing="ij",
    )
    f = K[:, 0, 0].view(n, 1, 1)
    px, py = u - K[:, 0, 2].view(n, 1, 1), v - K[:, 1, 2].view(n, 1, 1)
    x, y = px * z / f, py * z / f
    c = (torch.einsum("nij,j->ni", W[:, :3, :3], center) + W[:, :3, 3]).view(n, 3, 1, 1)
    rx, ry, rz = x - c[:, 0], y - c[:, 1], z - c[:, 2]
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    motions = (
        (zero, -rz, ry),
        (rz, zero, -rx),
        (-ry, rx, zero),
        (one, zero, zero),
        (zero, one, zero),
        (zero, zero, one),
    )
    flow = [
        (f / z * (dx - x / z * dz), f / z * (dy - y / z * dz)) for dx, dy, dz in motions
    ]
    back = flow[5]
    flow.append((px + c[:, 2] * back[0], py + c[:, 2] * back[1]))

    shown, cover = blurred(alpha, sigma), blurred(inside, sigma)
    a, b = slope(shown), slope(cover)
    ix, iy = 0.5 * (a[0] + b[0])[:, 0], 0.5 * (a[1] + b[1])[:, 0]
    miss = (cover - shown)[:, 0]
    # An ear or a lash may be off, but not most of the outline. A hole of the
    # model within the subject is no outline.
    wide = blurred(inside, 4 * sigma)[:, 0]
    rim = (wide > 0.01) & (wide < 0.99)
    rim &= agreed(inside, alpha, thick, math.ceil(thick + 3 * sigma))[:, 0]
    weight = rim / (1 + (miss / 0.5) ** 2)
    # The squared slope of a blurred edge sums up to this for every pixel of its length.
    weight = weight * 2 * math.sqrt(math.pi) * sigma
    J = -torch.stack([ix * du + iy * dv for du, dv in flow], -1)
    J = (J * weight.sqrt()[..., None]).reshape(n, -1, 7).double()
    r = (miss * weight.sqrt()).reshape(n, -1).double()
    length = (torch.hypot(*b)[:, 0] * rim).sum((1, 2)).clamp_min(1.0)
    apart = (miss.abs() * rim).sum((1, 2)) / length
    return J.mT @ J, (J.mT @ r[..., None])[..., 0], apart


def pull(draw, inside, W, K, center, sigma, *, batch=8):
    """`outlines` of all photographs, with uint8 coverage (N, H, W)."""
    thick = max(inside.shape[1:]) / 45
    # A blurred comparison needs no full resolution.
    less = 2 if sigma >= 2 and not (inside.shape[1] % 2 or inside.shape[2] % 2) else 1
    found = []
    for i in range(0, len(W), batch):
        part = slice(i, i + batch)
        k = K[part].clone()
        k[:, :2] /= less
        cover = inside[part].to(W.device)[:, None].float() / 255
        cover = F.avg_pool2d(cover, less)
        shown = draw(W[part], k, tuple(cover.shape[-2:]))
        H, g, miss = outlines(cover, *shown, W[part], k, center, sigma / less, thick=thick / less)
        found.append((H * less**3, g * less**3, miss * less))
    return tuple(torch.cat(a) for a in zip(*found, strict=True))


def link(images, W, K, takes, draw, *, stride=None, rigid=True, device="cuda"):
    """Matches between nearby frames, for cameras that are about right.

    With `rigid`, depths are fitted to the matches, and those that do not fit
    one shape are dropped. Otherwise depths are what `draw` shows, and pixels
    beside it have no matches. Returns the views and the grid.
    """
    from . import dense_register as R
    from .dense_bundle import Grid, refine_depth

    names = list(dict.fromkeys(np.asarray(takes).tolist()))
    order = np.concatenate([np.flatnonzero(np.asarray(takes) == t) for t in names])
    if not np.array_equal(order, np.arange(len(images))):
        raise ValueError("Expected the frames of each take in one piece")
    clips = {str(t): images[np.asarray(takes) == t] for t in names}
    views = R.Views(clips, device, stride or R.STRIDE)
    W, K = (torch.as_tensor(a, dtype=torch.float64, device=device) for a in (W, K))
    if (K[:, :2, 2] - K[0, :2, 2]).abs().max() > 1e-3:
        raise ValueError("Expected one principal point")
    first = [int(views.first[c]) for c in range(len(names))]
    depth = []
    for i in range(0, len(W), 8):
        part = slice(i, i + 8)
        alpha, z = (a[:, 0] for a in draw(W[part], K[part], tuple(images.shape[1:3])))
        at = views.pixel[part].long()
        n = torch.arange(len(at), device=device)[:, None]
        solid, z = alpha[n, at[..., 1], at[..., 0]] > 0.9, z[n, at[..., 1], at[..., 0]]
        if not rigid:
            views.valid[part] &= solid
        depth.append(torch.where(solid, z, z[solid].median()))
    grid = Grid(
        W.clone(), K[first, 0, 0].log(), views.clip, K[0, :2, 2].clone(),
        views.pixel.double(), 1 / torch.cat(depth).double(), None, None, None,
    )  # fmt: skip
    chain = [e for g, e in R.follow_clips(views).items() if abs(g) in R.GAPS]
    pairs = R.neighbors(views, grid)
    grid = R.with_edges(grid, chain + R.guided(views, grid, *pairs, coarse=2, tolerance=10.0))
    across = grid.clip[:, None] != grid.clip[grid.target]
    grid.root[across] *= R.RIGID_ACROSS / R.ACROSS
    if rigid:
        refine_depth(grid, scale=2.0)
        R.keep_rigid(grid)
        refine_depth(grid)
    return views, grid


def settle(
    images,
    W,
    K,
    points,
    takes,
    *,
    rounds=3,
    views=256,
    outline=0.1,
    device="cuda",
    say=lambda *text: None,
):
    """Better cameras for calibrated RGB frames of one rigid subject.

    The surface of each round is measured in at most `views` evenly spread
    frames, and all frames are settled on it. `outline` is the weight of one
    pixel of outline that is off by one pixel. Neighboring pixels of an outline
    err together, so it is well below that of a matched pixel.
    """
    from .cutout import coverage
    from .dense_bundle import adjust
    from .surface import measure

    W, K = np.array(W, float), np.array(K, float)
    ids = np.unique(np.linspace(0, len(W) - 1, min(views, len(W))).round().astype(int))
    center = torch.as_tensor(np.median(points, 0), dtype=torch.float64, device=device)
    with ThreadPoolExecutor() as pool:
        inside = list(pool.map(lambda f: (255 * coverage(f)[0]).round().astype("u1"), images))
    inside, grid = torch.as_tensor(np.stack(inside)), None
    for k in range(rounds):
        surface = measure(
            images[ids], W[ids], K[ids], points, device=device, say=partial(say, k + 1)
        )
        draw = sheet(surface, device=device)
        if grid is None:
            grid = link(images, W, K, takes, draw, device=device)[1]
        lens = torch.as_tensor(K, device=device)
        for i, sigma in enumerate(BLURS):
            lens[:, 0, 0] = lens[:, 1, 1] = grid.focal()
            H, g, miss = pull(draw, inside, grid.pose, lens, center, sigma)
            if i == 0:
                before = miss
            history = adjust(
                grid, iterations=6, tolerance=1e-5, own=(outline * H, outline * g, center)
            )
        new = grid.pose.cpu().numpy()
        lens[:, 0, 0] = lens[:, 1, 1] = grid.focal()
        miss = pull(draw, inside, grid.pose, lens, center, BLURS[-1])[2]
        c = center.cpu().numpy()
        there = [np.einsum("nij,j->ni", a[:, :3, :3], c) + a[:, :3, 3] for a in (W, new)]
        shift = np.linalg.norm((there[1] - there[0])[:, :2], axis=1)
        turn = np.einsum("nij,nij->n", W[:, :3, :3], new[:, :3, :3])
        turn = np.degrees(np.arccos(np.clip((turn - 1) / 2, -1, 1)))
        W, K = new, lens.cpu().numpy()
        say(
            k + 1,
            f"outlines off by {float(before.median()):.2f} px, now {float(miss.median()):.2f},"
            f" cameras moved {np.median(shift):.2f}, at most {shift.max():.2f},"
            f" turned {np.median(turn):.2f}, at most {turn.max():.2f} degrees,"
            f" link cost {history[-1]:.0f}, focal {[round(v) for v in grid.log_focal.exp().tolist()]}",
        )
    return W, K


def settle_scene(scene, images, out, **options):
    """Settle a registered `scene.npz` and write it with the new cameras."""
    from .dense_evidence import KEYS
    from .reconstruct import _load_clips

    with np.load(scene, allow_pickle=False) as data:
        # Per-ray BA measurements belong to the original solved cameras.
        table = {key: data[key] for key in data.files if key not in KEYS}
    frames = np.concatenate(list(_load_clips(images, ()).values()))
    if len(frames) != len(table["W"]):
        raise ValueError("Expected one photograph per camera, in the same order")
    takes = table.get("take_ids", np.zeros(len(frames), int))
    W, K = settle(frames, table["W"], table["K"], table["p"], takes, **options)
    table["W"], table["K"] = W.astype(table["W"].dtype), K.astype(table["K"].dtype)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez_compressed(stream, **table)
    return out
