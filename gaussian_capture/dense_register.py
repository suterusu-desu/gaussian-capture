"""One consistent set of cameras for multiple paths around a rigid subject.

Each clip starts from a sphere at a guessed distance. Matches between nearby
frames then settle its cameras, lens and depth together. Clips join through
the frames that look from the same side, and one last adjustment covers them all.
No learned weights are involved unless a feature backbone is passed.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .dense_bundle import Grid, adjust, adjust_thinned, exponential, reliability, skew
from .dense_feature import FeatureMatcher
from .dense_match import Matcher, subject
from .orbits import WORLD_UP, elevations, unit_up

STRIDE = 10
GAPS = (
    1,
    4,
    8,
    16,
)  # without a step of one, odd and even frames could drift apart unnoticed
RADIUS = 100.0  # of the starting sphere, in the provisional unit
REFERENCE_PIXELS_PER_UNIT = 2.23
DEFAULT_SEED_RADIUS = 249.0
ACROSS = 0.25  # Initial information root for a pair of separate paths.
RIGID_ACROSS = (
    0.5  # Give verified cross-path pixels a quarter of within-path precision.
)


class Views:
    """Frames of all clips with a regular grid of pixels inside the subject."""

    def __init__(self, clips, device="cuda", stride=STRIDE, margin=8):
        self.names, self.device, self.stride = list(clips), device, stride
        frames = np.concatenate([np.asarray(clips[name]) for name in self.names])
        self.count = [len(clips[name]) for name in self.names]
        self.first = np.r_[0, np.cumsum(self.count)]
        self.clip = torch.repeat_interleave(
            torch.arange(len(self.names)), torch.tensor(self.count)
        ).to(device)
        self.matcher = Matcher(frames, device)
        self.size = frames.shape[1:3]
        mask = subject(frames, margin=margin, device=device)
        h, w = (n // stride for n in self.size)
        self.shape = (h, w)
        v, u = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        spot = (torch.stack((u, v), -1) * stride + 0.5 * stride).view(-1, 2)
        inside = mask[:, spot[:, 1].long(), spot[:, 0].long()]
        self.width = int(inside.sum(1).max())
        order = inside.to(torch.uint8).argsort(dim=1, descending=True, stable=True)[
            :, : self.width
        ]
        self.cell, self.valid = order, inside.gather(1, order)
        self.pixel = spot[order].float()
        self.frames = frames

    def spread(self, values):
        """Scatter values of the source pixels (N, K, C) back onto the regular grid."""
        n, _, c = values.shape
        field = torch.zeros(
            n,
            self.shape[0] * self.shape[1],
            c,
            device=values.device,
            dtype=values.dtype,
        )
        return field.scatter_(1, self.cell[:, :, None].expand(-1, -1, c), values).view(
            n, *self.shape, c
        )

    def lookup(self, field, known, index, xy):
        """Interpolate a grid field where it is known. Also returns the weight of known corners."""
        g = xy / self.stride - 0.5
        low = g.floor()
        part, low = g - low, low.long()
        value, weight = 0.0, 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                x, y = low[:, 0] + dx, low[:, 1] + dy
                ok = (x >= 0) & (y >= 0) & (x < self.shape[1]) & (y < self.shape[0])
                x, y = x.clamp(0, self.shape[1] - 1), y.clamp(0, self.shape[0] - 1)
                share = (part[:, 0] if dx else 1 - part[:, 0]) * (
                    part[:, 1] if dy else 1 - part[:, 1]
                )
                share = share * (ok & known[index, y, x])
                value = value + share[:, None] * field[index, y, x]
                weight = weight + share
        return value / weight.clamp_min(1.0e-6)[:, None], weight

    def match(
        self, source, target, start, warp=None, usable=None, matcher=None, **options
    ):
        """Follow all pixels of `source` views (E,) into `target` views from `start` (E, K, 2)."""
        e, k = start.shape[:2]
        live = self.valid[source] if usable is None else self.valid[source] & usable
        i = source[:, None].expand(e, k)[live]
        j = target[:, None].expand(e, k)[live]
        q, root = (matcher or self.matcher).follow(
            i,
            j,
            self.pixel[source][live],
            start[live],
            None if warp is None else warp[live],
            **options,
        )
        found = torch.zeros(e, k, 2, device=self.device)
        roots = torch.zeros(e, k, 2, 2, device=self.device)
        found[live], roots[live] = q, root
        return found, roots


def follow_clips(views, gaps=GAPS):
    """Match every frame to its neighbors in time by chaining short steps and registering again."""
    n = len(views.clip)
    ids = torch.arange(n, device=views.device)
    known = views.spread(views.valid[..., None].float())[..., 0] > 0
    edges = {}
    for sign in (1, -1):
        gap, last = 1, None
        while gap <= max(gaps):
            keep = (ids + sign * gap >= 0) & (ids + sign * gap < n)
            source = ids[keep]
            target = source + sign * gap
            same = views.clip[source] == views.clip[target]
            source, target = source[same], target[same]
            if not len(source):
                break
            start = views.pixel[source].clone()
            if last is not None:
                # Two steps of half the gap, the second read from the field of the middle frame.
                flow, ok = last
                middle = source + sign * gap // 2
                start = start + flow[source]
                field, seen = (
                    views.spread(flow),
                    views.spread(ok[..., None].float())[..., 0] > 0,
                )
                more, weight = views.lookup(
                    field,
                    seen & known,
                    middle[:, None].expand(start.shape[:2]).flatten(),
                    start.flatten(0, 1),
                )
                start = start + more.view_as(start)
                usable = ok[source] & (weight.view(start.shape[:2]) > 0.3)
                options = {"iterations": ((1, 3), (0, 3))}
            else:
                usable, options = None, {"iterations": ((3, 4), (2, 3), (1, 3), (0, 3))}
            found, root = views.match(source, target, start, usable=usable, **options)
            flow = torch.zeros(n, views.width, 2, device=views.device)
            ok = torch.zeros(n, views.width, dtype=torch.bool, device=views.device)
            ok[source] = root.abs().sum((-1, -2)) > 0
            flow[source] = (found - views.pixel[source]) * ok[source][..., None]
            last = flow, ok
            edges[sign * gap] = source, target, found, root
            gap *= 2
    return edges


def locate(points, match, root, focal, center, steps=12, scale=3.0):
    """Rigid motion that brings each batch of 3D points (E, K, 3) onto its matches."""
    pose = torch.eye(4, dtype=points.dtype, device=points.device).repeat(
        len(points), 1, 1
    )
    eye = torch.eye(3, dtype=points.dtype, device=points.device)
    size = points.norm(dim=-1).mean()
    for _ in range(steps):
        y = torch.einsum("eac,ekc->eka", pose[:, :3, :3], points) + pose[:, None, :3, 3]
        z = y[..., 2:]
        r = torch.einsum(
            "ekac,ekc->eka",
            root,
            focal[:, None, None] * y[..., :2] / z + center - match,
        )
        weight = 1.0 / (1.0 + r.square().sum(-1) / scale**2)
        lens = torch.zeros((*y.shape[:2], 2, 3), dtype=y.dtype, device=y.device)
        lens[..., 0, 0] = lens[..., 1, 1] = (focal[:, None, None] / z)[..., 0]
        lens[..., :2, 2] = -focal[:, None, None] * y[..., :2] / z.square()
        J = (
            root
            @ lens
            @ torch.cat((-skew(y), size * eye.expand(*y.shape[:2], 3, 3)), -1)
        )
        H = torch.einsum("ekra,ekrb,ek->eab", J, J, weight)
        g = torch.einsum("ekra,ekr,ek->ea", J, r, weight)
        H = H + 1.0e-6 * H.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(
            6, dtype=H.dtype, device=H.device
        )
        step = -torch.linalg.solve(H, g)
        step[:, 3:] *= size
        pose = exponential(step) @ pose
    return pose


def start_from_sphere(views, edges, focal):
    """Cameras chained frame to frame around a sphere of the subject's size, for each clip alone."""
    n, center = (
        len(views.clip),
        torch.tensor(views.size[::-1], device=views.device).double() / 2,
    )
    lens = torch.as_tensor(focal, dtype=torch.float64, device=views.device).expand(
        len(views.names)
    )
    pixel, valid = views.pixel.double(), views.valid.double()
    middle = (pixel * valid[..., None]).sum(1) / valid.sum(1)[:, None]
    extent = (valid.sum(1) * views.stride**2 / math.pi).sqrt() + 8
    depth = torch.empty(n, views.width, dtype=torch.float64, device=views.device)
    for c in range(len(views.names)):
        part = views.clip == c
        distance = lens[c] * RADIUS / extent[part].median()
        off = (pixel[part] - middle[part][:, None]).square().sum(-1) * (
            distance / lens[c]
        ) ** 2
        depth[part] = distance - (RADIUS**2 - off).clamp_min((0.3 * RADIUS) ** 2).sqrt()
    source, target, match, root = edges[1]
    ray = F.pad((pixel - center) / lens[views.clip, None, None], (0, 1), value=1.0)
    step = locate(
        (ray * depth[..., None])[source],
        match.double(),
        root.double(),
        lens[views.clip[source]],
        center,
    )
    pose = torch.eye(4, dtype=torch.float64, device=views.device).repeat(n, 1, 1)
    for e in range(len(source)):
        pose[target[e]] = step[e] @ pose[source[e]]
    return Grid(
        pose,
        lens.log(),
        views.clip,
        center,
        pixel,
        1.0 / depth,
        None,
        None,
        None,
    )


def with_edges(grid, blocks, part=None):
    """Attach lists of (source, target, match, root), padded to the same number of targets per view."""
    n, k = grid.pixel.shape[:2]
    device = grid.pose.device
    source = torch.cat([b[0] for b in blocks])
    order = source.argsort(stable=True)
    counts = torch.bincount(source, minlength=n)
    slot = (
        torch.arange(len(source), device=device)
        - (counts.cumsum(0) - counts)[source[order]]
    )
    j = int(counts.max())
    grid.target = torch.arange(n, device=device)[:, None].repeat(1, j)
    grid.match = grid.pixel[:, None].float().repeat(1, j, 1, 1)
    grid.root = torch.zeros(n, j, k, 2, 2, device=device)
    grid.target[source[order], slot] = torch.cat([b[1] for b in blocks])[order]
    grid.match[source[order], slot] = torch.cat([b[2] for b in blocks])[order]
    grid.root[source[order], slot] = torch.cat([b[3] for b in blocks])[order]
    return grid


def settle(grid, ids, scales, iterations=20, **options):
    """Adjust the cameras `ids` by themselves, from a forgiving to a strict robust scale."""
    where = torch.full((len(grid.pose),), -1, device=ids.device)
    where[ids] = torch.arange(len(ids), device=ids.device)
    lenses, clip = grid.clip[ids].unique(return_inverse=True)
    target = where[grid.target[ids]]
    root = grid.root[ids] * (target >= 0)[..., None, None, None]
    target = torch.where(
        target >= 0, target, torch.arange(len(ids), device=ids.device)[:, None]
    )
    small = Grid(
        grid.pose[ids],
        grid.log_focal[lenses],
        clip,
        grid.center,
        grid.pixel[ids],
        grid.inverse[ids],
        target,
        grid.match[ids],
        root,
    )
    for scale in scales:
        history = adjust_thinned(small, scale=scale, iterations=iterations, **options)
    grid.pose[ids], grid.inverse[ids], grid.log_focal[lenses] = (
        small.pose,
        small.inverse,
        small.log_focal,
    )
    return history


@torch.no_grad()
def keep_rigid(grid, spread=3.0, batch=24):
    """Drop matches between clips that moved, such as a jaw or lids in another expression.

    Returns the share that stays, and the typical disagreement in pixels.
    """
    miss, other = [], []
    for part in torch.arange(len(grid.pose), device=grid.pose.device).split(batch):
        uv = grid.residual(part)[-1] + grid.center.to(grid.kind)
        across = (grid.clip[grid.target[part]] != grid.clip[part][:, None])[:, :, None]
        miss.append((uv - grid.match[part].to(uv)).norm(dim=-1))
        other.append(across & (grid.root[part].abs().amax((-1, -2)) > 0))
    miss, other = torch.cat(miss), torch.cat(other)
    if not bool(other.any()):
        return 1.0, 0.0
    typical = float(miss[other].median())
    moved = other & (miss > spread * typical)
    grid.root *= ~moved[..., None, None]
    return 1.0 - float(moved.sum() / other.sum()), typical


def predict(views, grid, source, target, *, tolerance=6.0):
    """Where the current geometry puts each source pixel in the target views, and how patches deform."""
    world = grid.points()[source]
    W, focal = grid.pose[target], grid.focal()[target]
    y = torch.einsum("eac,ekc->eka", W[:, :3, :3], world) + W[:, None, :3, 3]
    q = focal[:, None, None] * y[..., :2] / y[..., 2:] + grid.center
    e, k = q.shape[:2]
    # The patch deformation is the difference of predictions between neighboring grid pixels.
    size = views.shape[0] * views.shape[1]
    cell, valid = views.cell[source], views.valid[source]
    plane = torch.zeros(e, size, 2, dtype=q.dtype, device=q.device).scatter_(
        1, cell[..., None].expand(e, k, 2), q
    )
    known = torch.zeros(e, size, dtype=torch.bool, device=q.device).scatter_(
        1, cell, valid
    )
    warp = torch.eye(2, dtype=q.dtype, device=q.device).repeat(e, k, 1, 1)
    for axis, step in ((0, 1), (1, views.shape[1])):
        ahead, behind = (cell + step).clamp_max(size - 1), (cell - step).clamp_min(0)
        both = known.gather(1, ahead) & known.gather(1, behind)
        slope = plane.gather(1, ahead[..., None].expand(e, k, 2)) - plane.gather(
            1, behind[..., None].expand(e, k, 2)
        )
        slope = slope / (2 * views.stride)
        sane = both & ((slope - warp[..., axis]).norm(dim=-1) < 0.6)
        warp[..., axis] = torch.where(sane[..., None], slope, warp[..., axis])
    # A point behind the surface of the target view is hidden there.
    depth = views.spread(1.0 / grid.inverse[..., None])
    known = views.spread(views.valid[..., None].float())[..., 0] > 0
    there, weight = views.lookup(
        depth, known, target[:, None].expand(e, k).flatten(), q.flatten(0, 1)
    )
    seen = (weight.view(e, k) > 0.3) & (
        (y[..., 2] - there.view(e, k)).abs() < tolerance
    )
    return q.float(), warp.float(), seen


def middle_of(grid, valid):
    points = grid.points()
    return torch.stack([points[..., a][valid].median() for a in range(3)])


def neighbors(views, grid, *, count=5, nearest=3.0, widest=20.0, bridge=40.0):
    """Select nearby frames with a share for each overlapping path.

    Repeated poses in the same take are useful only for loop closure. Parallel
    tilted paths may never enter the usual matching cone. Allow a narrow band
    around their closest approach, still bounded by the inter-path limit.
    """
    if count < 1 or not 0 <= nearest < widest <= bridge < 90:
        raise ValueError("Invalid neighbor count or angular limits")
    center = middle_of(grid, views.valid)
    eye = -torch.einsum("nji,nj->ni", grid.pose[:, :3, :3], grid.pose[:, :3, 3])
    look = F.normalize(eye - center, dim=1)
    angle = torch.rad2deg((look @ look.T).clamp(-1, 1).acos()).cpu().numpy()
    clip = views.clip.cpu().numpy()
    paths = [np.flatnonzero(clip == c) for c in np.unique(clip)]
    source, target = [], []
    for i, row in enumerate(angle):
        groups = []
        for group in paths:
            apart = row[group]
            if clip[group[0]] == clip[i]:
                valid = (
                    (np.abs(group - i) > 2 * max(GAPS))
                    & (apart > nearest)
                    & (apart < widest)
                )
            else:
                limit = min(bridge, max(widest, apart.min() + widest / 3))
                valid = apart < limit
            ids = group[valid]
            if len(ids):
                groups.append(ids[np.argsort(row[ids], kind="stable")])
        if not groups:
            continue
        groups.sort(key=lambda ids: row[ids[0]])
        if len(groups) > count:
            # Reserve the nearest link, rotate the rest to cover many takes.
            others = groups[1:]
            shift = i % len(others)
            groups = [groups[0], *(others[shift:] + others[:shift])[: count - 1]]
        quota = [0] * len(groups)
        for _ in range(count):
            available = [g for g, ids in enumerate(groups) if quota[g] < len(ids)]
            if not available:
                break
            quota[min(available, key=quota.__getitem__)] += 1
        for ids, amount in zip(groups, quota, strict=True):
            chosen = ids[np.linspace(0, len(ids) - 1, amount).round().astype(int)]
            source.extend([i] * amount)
            target.extend(chosen)
    return tuple(
        torch.tensor(x, device=look.device, dtype=torch.long) for x in (source, target)
    )


def guided(
    views,
    grid,
    source,
    target,
    *,
    coarse=2,
    batch=64,
    tolerance=6.0,
    features=None,
    **options,
):
    """Match across wide baselines from the predicted position and deformation of every patch.

    With `features`, pairs of two clips are matched by them.
    """
    blocks = []
    iterations = tuple((level, 4) for level in range(coarse, -1, -1))
    pairs = torch.arange(len(source), device=source.device)
    if features is not None:
        apart = views.clip[source] != views.clip[target]
        batches = [(part, None) for part in pairs[~apart].split(batch)]
        batches += [(part, features) for part in pairs[apart].split(batch)]
    else:
        batches = [(part, None) for part in pairs.split(batch)]
    for part, matcher in batches:
        i, j = source[part], target[part]
        q, warp, seen = predict(views, grid, i, j, tolerance=tolerance)
        seen[:, 1::2] = False
        options["iterations"] = iterations
        found, root = views.match(i, j, q, warp, seen, matcher, **options)
        across = views.clip[i] != views.clip[j]
        blocks.append(
            (i, j, found, torch.where(across[:, None, None, None], ACROSS * root, root))
        )
    return blocks


def similarity(x, y, weight, rounds=20, scale=4.0):
    """Robust scale, rotation and translation from points x to points y."""
    w = weight
    for _ in range(rounds):
        a, b = (w[:, None] * x).sum(0) / w.sum(), (w[:, None] * y).sum(0) / w.sum()
        u, s, v = torch.linalg.svd(torch.einsum("n,na,nb->ab", w, y - b, x - a))
        d = torch.ones(3, dtype=x.dtype, device=x.device)
        d[2] = torch.sign(torch.det(u @ v))
        R = u @ torch.diag(d) @ v
        k = (s * d).sum() / (w * (x - a).square().sum(1)).sum()
        t = b - k * R @ a
        miss = (k * x @ R.T + t - y).norm(dim=1)
        w = weight / (1.0 + (miss / scale).square())
    return k, R, t, miss


def coarse_shift(views, source, target, zooms, *, with_score=False, texture=False):
    """Zoom and shift from image correlation, optionally isolating interior detail."""
    level = len(views.matcher.levels) - 1
    if texture and max(views.size) <= 384:
        level = max(0, level - 1)
    ids, local = torch.unique(torch.cat((source, target)), return_inverse=True)
    source, target = local.chunk(2)
    small = views.matcher.levels[level][0].transpose(0, 1)[ids]
    small = small - small.mean((2, 3), keepdim=True)
    h, w = small.shape[2:]
    if texture:
        # Parallel paths can have nearly identical silhouettes while their
        # material moves by tens of pixels. Align detail inside the contour.
        inside = small.new_zeros(len(ids), math.prod(views.shape))
        inside.scatter_(1, views.cell[ids], views.valid[ids].float())
        mask = F.interpolate(
            inside.view(len(ids), 1, *views.shape),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        smooth = F.avg_pool2d(small, 5, stride=1, padding=2, count_include_pad=False)
        small = (small - smooth) * mask
    best = torch.full((len(source),), -math.inf, device=views.device)
    found = torch.zeros(len(source), 3, device=views.device)
    goal = torch.fft.rfft2(
        F.normalize(small[target].flatten(1), dim=1).view(-1, h, w), s=(2 * h, 2 * w)
    )
    for zoom in zooms:
        theta = torch.tensor([[1 / zoom, 0, 0], [0, 1 / zoom, 0]], device=views.device)[
            None
        ]
        spot = F.affine_grid(
            theta.expand(len(source), 2, 3), (len(source), 1, h, w), align_corners=False
        )
        moved = F.grid_sample(
            small[source], spot, align_corners=False, padding_mode="border"
        )
        moved = F.normalize(moved.flatten(1), dim=1).view(-1, h, w)
        score = torch.fft.irfft2(
            goal * torch.fft.rfft2(moved, s=(2 * h, 2 * w)).conj(), s=(2 * h, 2 * w)
        )
        value, at = score.flatten(1).max(1)
        dy, dx = at // (2 * w), at % (2 * w)
        dy, dx = (
            torch.where(dy >= h, dy - 2 * h, dy),
            torch.where(dx >= w, dx - 2 * w, dx),
        )
        better = value > best
        best = torch.where(better, value, best)
        found[better] = torch.stack(
            (torch.full_like(best, zoom), dx * 2.0**level, dy * 2.0**level), 1
        )[better]
    return (found, best) if with_score else found


ZOOMS = (0.72, 0.8, 0.88, 0.94, 1.0, 1.06, 1.14, 1.25, 1.39)


class _NoOverlap(ValueError):
    """This path pair has insufficient shared geometry to anchor a transform."""


@dataclass(frozen=True)
class _Bridge:
    moving: int
    anchor: int
    quality: float
    source: torch.Tensor
    target: torch.Tensor
    start: torch.Tensor


def _representatives(views, grid, clip, tries):
    """Cover a path by farthest optical direction, regardless of its start or speed."""
    start, end = views.first[clip : clip + 2]
    axes = grid.pose[start:end, 2, :3].detach().cpu().numpy()
    length = np.arccos(np.sum(axes[1:] * axes[:-1], axis=1).clip(-1, 1)).sum()
    budget = min(len(axes), 2 * tries, max(tries, math.ceil(tries * length / math.pi)))
    selected = [0]
    nearest = np.full(len(axes), np.inf)
    for _ in range(1, budget):
        nearest = np.minimum(nearest, 1.0 - axes @ axes[selected[-1]])
        nearest[selected] = -np.inf
        selected.append(int(np.argmax(nearest)))
    return torch.tensor(np.array(selected) + start, device=views.device)


def _proposal(views, grid, moving, anchor, tries=9, zooms=ZOOMS, *, texture=True):
    """Rank possible joins using cheap correlations before expensive patch matches."""
    mine = _representatives(views, grid, moving, tries)
    reference = _representatives(views, grid, anchor, tries)
    source = mine.repeat_interleave(len(reference))
    target = reference.repeat(len(mine))
    shifts, scores = zip(
        *(
            coarse_shift(
                views,
                source[batch],
                target[batch],
                zooms,
                with_score=True,
                texture=texture,
            )
            for batch in torch.arange(len(source), device=views.device).split(64)
        ),
        strict=True,
    )
    shifts, scores = torch.cat(shifts), torch.cat(scores)
    scores = scores.view(len(mine), len(reference))
    # Keep alternatives even when one frame dominates the image correlation.
    count = min(len(reference), max(2, tries * tries // (2 * len(mine))))
    choices = scores.argsort(dim=1, descending=True, stable=True)[:, :count]
    pick = (
        choices + torch.arange(len(mine), device=views.device)[:, None] * len(reference)
    ).flatten()
    best = scores.max(1).values.topk(min(3, len(mine))).values.mean()
    return _Bridge(
        moving, anchor, float(best), source[pick], target[pick], shifts[pick]
    )


def join(views, grid, clip, *, tries=9, reach=4.0, zooms=ZOOMS, proposal=None):
    """Apply a shared 3D similarity only after support from multiple frame pairs."""
    device, least = views.device, max(6, min(150, views.width // 8))
    if proposal is None:
        proposal = max(
            (
                _proposal(views, grid, clip, anchor, tries, zooms)
                for anchor in range(clip)
            ),
            key=lambda p: p.quality,
        )
    source, target, found = proposal.source, proposal.target, proposal.start
    center = torch.tensor([views.size[1], views.size[0]], device=device) / 2.0
    zoom, shift = found[:, :1], found[:, 1:]
    start = zoom[:, None] * (views.pixel[source] - center) + center + shift[:, None]
    warp = zoom[:, :, None, None] * torch.eye(2, device=device)
    match, root = views.match(
        source,
        target,
        start,
        warp.expand(*start.shape[:2], 2, 2),
        iterations=((3, 8), (2, 6), (1, 5), (0, 5)),
    )
    e, i = torch.nonzero(root.abs().sum((-1, -2)) > 0, as_tuple=True)
    j, spot = target[e], match[e, i].double()
    depth = views.spread(1.0 / grid.inverse[..., None])
    known = views.spread(views.valid[..., None].float())[..., 0] > 0
    z, weight = views.lookup(depth, known, j, spot)
    ray = F.pad((spot - grid.center) / grid.focal()[j, None], (0, 1), value=1.0)
    y = torch.einsum("nba,nb->na", grid.pose[j, :3, :3], ray * z - grid.pose[j, :3, 3])
    x = grid.points()[source[e], i]
    good = (weight > 0.5) & x.isfinite().all(1) & y.isfinite().all(1)
    e, x, y = e[good], x[good], y[good]
    count = torch.bincount(e, minlength=len(source))
    # Let no pair outvote the others by its number of matches alone.
    vote = 1.0 / count[e].clamp_min(least).double().sqrt()
    best = None
    for pair in torch.nonzero(count >= least)[:, 0].tolist():
        own = e == pair
        k, R, t, _ = similarity(
            x[own], y[own], torch.ones(int(own.sum()), dtype=x.dtype, device=device)
        )
        if not bool(torch.isfinite(k) & (k > 0) & t.isfinite().all()):
            continue
        agree = float(
            (vote * ((k * x @ R.T + t - y).norm(dim=1) < reach)).sum() / vote.sum()
        )
        if best is None or agree > best[0]:
            best = agree, pair, k, R, t
    if best is None:
        raise _NoOverlap("No pair with sufficient matches")
    agree, pair, k, R, t = best
    for limit in (3.0 * reach, 2.0 * reach, reach):
        near = (k * x @ R.T + t - y).norm(dim=1) < limit
        if int(near.sum()) < least:
            raise _NoOverlap("Too few consistent 3D points")
        k, R, t, miss = similarity(x[near], y[near], vote[near], scale=reach / 2)
    supported = torch.bincount(e[near], minlength=len(source)) >= max(3, least // 3)
    if (
        not bool(torch.isfinite(k) & (k > 0) & t.isfinite().all())
        or source[supported].unique().numel() < 2
        or target[supported].unique().numel() < 2
    ):
        raise _NoOverlap("No multi-frame consensus")
    part = views.clip == clip
    turned = grid.pose[part, :3, :3] @ R.T
    grid.pose[part, :3, 3] = k * grid.pose[part, :3, 3] - turned @ t
    grid.pose[part, :3, :3] = turned
    grid.inverse[part] = grid.inverse[part] / k
    return {
        "pairs": int((count >= least).sum()),
        "agree": round(agree, 3),
        "scale": round(float(k), 4),
        "median": round(float(miss.median()), 2),
    }


def _join_paths(views, grid, say):
    """Grow a connected registration, allowing an intermediate path to bridge a gap."""
    remaining = set(range(1, len(views.names)))
    frontier = []
    anchor = 0
    while remaining:
        frontier = [pair for pair in frontier if pair.moving in remaining]
        frontier.extend(_proposal(views, grid, c, anchor) for c in sorted(remaining))
        frontier.sort(key=lambda pair: pair.quality)
        while frontier:
            pair = frontier.pop()
            try:
                result = join(views, grid, pair.moving, proposal=pair)
            except _NoOverlap:
                # Flat interiors sometimes offer only coarse layout cues. The
                # alternate seed must pass the same 3D multi-frame agreement.
                retry = _proposal(views, grid, pair.moving, pair.anchor, texture=False)
                try:
                    result = join(views, grid, pair.moving, proposal=retry)
                except _NoOverlap:
                    continue
            anchor = pair.moving
            remaining.remove(anchor)
            say(views.names[anchor], "joined to", views.names[pair.anchor], result)
            break
        else:
            names = ", ".join(str(views.names[i]) for i in sorted(remaining))
            raise ValueError(f"No reliable overlap for paths: {names}")


def _require_connected(views, grid):
    """Prevent separate camera components from being exported as one calibration."""
    if len(views.names) < 2:
        return
    source = grid.clip[:, None].expand_as(grid.target)
    target = grid.clip[grid.target]
    active = (grid.root.abs().amax((-1, -2)) > 0).sum(-1)
    links = (source != target) & (active >= 3)
    n = len(views.names)
    counts = torch.bincount(source[links] * n + target[links], minlength=n * n).reshape(
        n, n
    )
    connected = (counts + counts.T >= 2).cpu().numpy()
    reached = {0}
    while True:
        more = set(np.flatnonzero(connected[list(reached)].any(0))) - reached
        if not more:
            break
        reached.update(more)
    if len(reached) < n:
        missing = ", ".join(
            str(name) for c, name in enumerate(views.names) if c not in reached
        )
        raise ValueError(f"No consistent cross-path matches for: {missing}")


def register(
    clips,
    *,
    device="cuda",
    focal=2200.0,
    fixed_focals=None,
    stride=STRIDE,
    backbone=None,
    verbose=True,
):
    """Cameras, lenses and depth of all clips in one frame. The first clip is the reference.

    `backbone` turns pictures into tokens that help to match between clips, see `load_backbone`.
    """
    start = time.monotonic()

    def say(*text):
        if verbose:
            print("dense", round(time.monotonic() - start, 1), *text, flush=True)

    fixed = fixed_focals is not None
    lengths = np.asarray(fixed_focals if fixed else focal, dtype=float)
    if (
        lengths.shape != ((len(clips),) if fixed else ())
        or not np.isfinite(lengths).all()
        or np.any(lengths <= 0)
    ):
        raise ValueError(
            "Provide a positive focal guess or one calibrated focal length per path"
        )
    if not clips or any(len(images) < 2 for images in clips.values()):
        raise ValueError("Dense registration needs multiple frames in each path")
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("Expected positive integer pixel spacing")
    # A weak log-pixel prior prevents a short arc trading an unbounded lens
    # against translation. Parallel-ring matches alone may not fix that gauge.
    lens_options = (
        {"fixed_focal": True} if fixed else {"log_focal_prior": (math.log(focal), 0.25)}
    )
    views = Views(clips, device, stride)
    if not bool(views.valid.any(1).all()):
        raise ValueError("One or more views have no usable interior pixels")
    say(len(views.clip), "views", views.width, "pixels each")
    edges = follow_clips(views)
    chain = [edges[s * g] for g in GAPS for s in (1, -1) if s * g in edges]
    say(
        "matched in time",
        {
            g: round(float((edges[g][3].abs().sum((-1, -2)) > 0).float().mean()), 3)
            for g in edges
        },
    )
    features = None
    if backbone is not None:
        features = FeatureMatcher(views, edges, backbone)
        say(
            "features find",
            round(features.found, 3),
            "of known matches within",
            round(features.spread, 2),
            "px",
        )
    grid = with_edges(start_from_sphere(views, edges, lengths), chain)
    for c, name in enumerate(views.names):
        ids = torch.nonzero(views.clip == c)[:, 0]
        settle(grid, ids, (20.0,), fixed_focal=True)
        history = settle(grid, ids, (20.0, 2.0), **lens_options)
        say(
            name,
            "focal",
            round(float(grid.log_focal[c].exp()), 1),
            "cost",
            round(history[-1]),
        )
    _join_paths(views, grid, say)
    # Tie together the views that look from the same side, of all clips and of a full turn.
    for coarse, tolerance in ((3, 25.0), (2, 10.0)):
        source, target = neighbors(views, grid)
        if not len(source):
            break
        grid = with_edges(
            grid,
            chain
            + guided(
                views,
                grid,
                source,
                target,
                coarse=coarse,
                tolerance=tolerance,
                features=features,
            ),
        )
        for scale in (8.0, 2.0):
            adjust_thinned(grid, scale=scale, **lens_options)
            rigid, typical = keep_rigid(grid)
            if scale == 8.0:
                across = grid.clip[:, None] != grid.clip[grid.target]
                grid.root[across] *= RIGID_ACROSS / ACROSS
        say(
            "joined",
            len(source),
            "pairs, rigid",
            round(rigid, 3),
            "within",
            round(typical, 2),
            "px, focal",
            [round(v, 1) for v in grid.log_focal.exp().tolist()],
        )
    _require_connected(views, grid)
    features = None  # makes room for the last adjustment
    history = adjust(grid, scale=1.0, tolerance=1.0e-5, **lens_options)
    say("final cost", round(history[0]), round(history[-1]), "after", len(history) - 1)
    return views, grid


def metric_frame(grid, valid, first, *, pixels_per_unit=REFERENCE_PIXELS_PER_UNIT):
    """Set the first camera facing +Z and the reference path's nominal image scale."""
    if not np.isfinite(pixels_per_unit) or pixels_per_unit <= 0:
        raise ValueError("Expected positive reference pixels per unit")
    center = middle_of(grid, valid)
    eye = -torch.einsum("nji,nj->ni", grid.pose[:, :3, :3], grid.pose[:, :3, 3])[:first]
    unit = grid.focal()[0] / ((eye - center).norm(dim=1).median() * pixels_per_unit)
    axes = grid.pose[0, :3, :3]
    W = torch.eye(4, dtype=grid.pose.dtype, device=grid.pose.device).repeat(
        len(grid.pose), 1, 1
    )
    W[:, :3, :3] = grid.pose[:, :3, :3] @ axes.T
    W[:, :3, 3] = unit * (grid.pose[:, :3, 3] + grid.pose[:, :3, :3] @ center)
    return W, (grid.points() - center) @ axes.T * unit


@torch.no_grad()
def take_quality(grid, batch=24):
    """Count, median, mean and 95th percentile of the error of every view inside its own take.

    Counts distinct corners under 2.4 pixels only, as the sparse route does, so
    the limits downstream keep their meaning.
    """
    quality = torch.zeros(
        len(grid.pose), 5, dtype=torch.float64, device=grid.pose.device
    )
    for part in torch.arange(len(grid.pose), device=grid.pose.device).split(batch):
        uv = grid.residual(part)[-1] + grid.center.to(grid.kind)
        miss = (uv - grid.match[part].to(uv)).norm(dim=-1).double()
        info = grid.root[part].transpose(-1, -2) @ grid.root[part]
        half = 0.5 * (info[..., 0, 0] + info[..., 1, 1])
        weakest = (
            half
            - (half.square() - torch.linalg.det(info.float())).clamp_min(0.0).sqrt()
        )
        own = (grid.clip[grid.target[part]] == grid.clip[part][:, None])[:, :, None]
        good = own & (weakest > 0.25) & (miss < 2.4)
        for i, e, ok in zip(part.tolist(), miss, good, strict=True):
            if bool(ok.any()):
                e = e[ok]
                quality[i, :4] = torch.stack(
                    (ok.any(0).sum().double(), e.median(), e.mean(), e.quantile(0.95))
                )
    return quality


@torch.no_grad()
def tables(
    views,
    grid,
    names,
    points=80_000,
    *,
    up=WORLD_UP,
    pixels_per_unit=REFERENCE_PIXELS_PER_UNIT,
    seed_radius=DEFAULT_SEED_RADIUS,
):
    """A `scene.npz` of the leading neutral clips, and a camera table of every other clip.

    `names` lists the frame names of the neutral clips. All results share one metric frame.
    """
    if not names or [len(clip) for clip in names] != views.count[: len(names)]:
        raise ValueError("Expected a list of frame names for each leading neutral clip")
    if not np.isfinite(seed_radius) or seed_radius < 0:
        raise ValueError("Expected a nonnegative seed radius, zero for no bound")
    neutral = sum(views.count[: len(names)])
    W, xyz = metric_frame(
        grid, views.valid, views.count[0], pixels_per_unit=pixels_per_unit
    )
    focal = grid.focal()
    K = torch.eye(3, dtype=W.dtype, device=W.device).repeat(len(W), 1, 1)
    K[:, 0, 0] = K[:, 1, 1] = focal
    K[:, :2, 2] = grid.center
    sigma, error, count, energy = reliability(grid, with_energy=True)
    good = views.valid & (count >= 3) & (error < 2.4)
    quality = take_quality(grid)
    registered = quality[:, 0] >= 100
    cpu = lambda t: t.cpu().numpy()
    solid = good[:neutral] & (
        sigma[:neutral] < 2.0 * sigma[:neutral][good[:neutral]].median()
    )
    if seed_radius:
        solid &= xyz[:neutral].norm(dim=-1) < seed_radius
    i, j = torch.nonzero(solid, as_tuple=True)
    pick = torch.randperm(len(i), generator=torch.Generator().manual_seed(0))[
        :points
    ].to(i.device)
    i, j = i[pick], j[pick]
    spot = cpu(views.pixel[i, j].long())
    p = cpu(xyz[i, j]).astype("f")
    scene = {
        "W": cpu(W[:neutral]).astype("f"),
        "K": cpu(K[:neutral]).astype("f"),
        "p": p,
        "xyz": p,
        "rgb": views.frames[cpu(i), spot[:, 1], spot[:, 0]],
        "world_up": unit_up(up),
        "pixels_per_unit": float(pixels_per_unit),
        "seed_radius": float(seed_radius),
        "elevation": elevations(cpu(W[:neutral]), up),
        "take_ids": cpu(views.clip[:neutral]),
        "take_names": np.asarray(views.names[: len(names)], dtype=str),
        "resolution": np.array(views.size[::-1], dtype=np.int32),
        "names": np.array([n for clip in names for n in clip]),
    }
    if not bool(registered[:neutral].all()):
        raise ValueError(
            f"Only {int(registered[:neutral].sum())} of {neutral} neutral views registered"
        )
    if len(p) < 4:
        raise ValueError(
            "Insufficient reliable seed points within the specified radius"
        )
    from .dense_evidence import record

    record(
        scene, views.valid[:neutral], grid.pixel[:neutral], xyz[:neutral],
        W[:neutral], i, j, sigma, error, count, energy,
    )
    sweeps = {}
    for c in range(len(names), len(views.names)):
        part = slice(views.first[c], views.first[c + 1])
        sweeps[views.names[c]] = {
            "camera": cpu(W[part, :3]),
            "K": cpu(K[part.start]),
            "sparse": cpu(quality[part]),
            "registered": cpu(registered[part]),
        }
    return scene, sweeps
