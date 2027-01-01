"""Measure the surface of a calibrated capture from its photographs.

A splat field is trained to look right. Its layers can be millimeters deep where
the pictures are smooth, so its depth is a poor ruler. Here every pixel is
followed into several neighboring photographs and gets the depth on which they
agree. A truncated signed distance volume then averages the depths of all views.

A matched patch that straddles an edge gives the far side the depth of the near
side, which thickens a jaw or a nose. Pixels next to a depth jump are left out,
and no surface may lie outside the outlines of the photographs. An outline only
counts while the surface that all views agree on fits in it. Generated footage
often changes the subject at the ends of a path.

The average rounds off thin parts, which no view sees from the front for long.
On bare skin it can also come out too flat, since the camera solve and the depth
share the same few features. The outlines show both exactly, so they give points
of their own, and the averaged points around them move along.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import (
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
)
from scipy.spatial import cKDTree

from .backing import plate_color
from .dense_bundle import Grid, refine_depth, reliability
from .dense_match import subject
from .dense_register import Views, predict

SCHEMA = "gaussian-capture.surface/1"


@dataclass(frozen=True)
class Surface:
    """Oriented points in the units of the capture.

    `views` is the summed weight of the cameras behind each point, and `spread`
    the standard deviation of their distances to it.
    """

    position: np.ndarray
    normal: np.ndarray
    color: np.ndarray
    views: np.ndarray
    spread: np.ndarray

    def __len__(self):
        return len(self.position)

    def take(self, keep) -> Surface:
        return Surface(*(value[keep] for value in vars(self).values()))

    def save(self, path, *, geometry=None, views_used=None, outlines=None):
        source = {}
        if geometry is not None or views_used is not None:
            if geometry is None or views_used is None:
                raise ValueError("Supply both the volume fingerprint and its view IDs")
            source = {"geometry": geometry, "views_used": views_used}
        if outlines is not None:
            if views_used is None or len(views_used) != len(outlines):
                raise ValueError("Supply one outline per training view")
            source["outline_lines"] = np.asarray(outlines, dtype="f4")
        with Path(path).open("xb") as stream:
            np.savez_compressed(
                stream,
                schema=SCHEMA,
                **source,
                **{k: np.asarray(v, "f4") for k, v in vars(self).items()},
            )

    @classmethod
    def load(cls, path) -> Surface:
        with np.load(path, allow_pickle=False) as data:
            if str(data["schema"]) != SCHEMA:
                raise ValueError("Not a measured surface")
            result = cls(*(data[key].astype(float) for key in cls.__annotations__))
        n = len(result)
        if (
            not n
            or any(len(value) != n for value in vars(result).values())
            or any(not np.isfinite(value).all() for value in vars(result).values())
        ):
            raise ValueError("Invalid measured surface")
        return result


def nearby(W, points, *, count=8, nearest=3.0, widest=22.0):
    """For each camera, others around it at useful angles, spread to all sides."""
    center = np.median(points, 0)
    eye = -np.einsum("nji,nj->ni", W[:, :3, :3], W[:, :3, 3]) - center
    look = eye / np.linalg.norm(eye, axis=1)[:, None]
    angle = np.degrees(np.arccos(np.clip(look @ look.T, -1, 1)))
    result = []
    for i, row in enumerate(angle):
        ids = np.flatnonzero((row > nearest) & (row < widest))
        if len(ids) < 2:
            raise ValueError(f"View {i} has no neighbors at a useful angle")
        chosen = [ids[np.argmin(abs(row[ids] - 0.5 * (nearest + widest)))]]
        gap = angle[chosen[0], ids]
        while len(chosen) < min(count, len(ids)):
            chosen.append(ids[gap.argmax()])
            gap = np.minimum(gap, angle[chosen[-1], ids])
        result.append(chosen + [i] * (count - len(chosen)))
    return np.array(result)


def seed_depth(views, W, K, points, *, cell=12, layer=10.0):
    """First depth of each grid pixel, from the sparse points that a view sees."""
    height, width = views.shape
    scale = cell / views.stride
    rows, columns = int(np.ceil(height / scale)), int(np.ceil(width / scale))
    result = []
    for w, k, valid in zip(W, K, views.valid, strict=True):
        y = points @ w[:3, :3].T + w[:3, 3]
        uv = y[:, :2] * k[(0, 1), (0, 1)] / y[:, 2:] + k[:2, 2]
        u, v = (uv / cell).floor().long().unbind(1)
        ok = (y[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < columns) & (v < rows)
        index, z = (v * columns + u)[ok], y[ok, 2]
        near = z.new_full((rows * columns,), torch.inf)
        near.scatter_reduce_(0, index, z, "amin")
        front = z < near[index] + layer
        total = near.new_zeros(len(near)).index_add_(0, index[front], z[front])
        count = near.new_zeros(len(near)).index_add_(
            0, index[front], torch.ones_like(z[front])
        )
        if not bool(count.any()):
            raise ValueError("A view sees none of the seed points")
        field, mass = (a.view(1, 1, rows, columns) for a in (total, count))
        # Grow into cells without a point, such as smooth skin between textures.
        while bool((mass == 0).any()):
            wide = F.avg_pool2d(F.pad(field, (1,) * 4), 3, 1)
            more = F.avg_pool2d(F.pad(mass, (1,) * 4), 3, 1)
            empty = mass == 0
            field = torch.where(empty, wide, field)
            mass = torch.where(empty, more, mass)
        plane = F.interpolate(
            field / mass, (height, width), mode="bilinear", align_corners=False
        )
        result.append(plane.view(-1)[views.cell[len(result)]])
    return torch.stack(result)


def _match(views, grid, source, target, *, coarse, tolerance, batch):
    """Follow all pixels of `source` views into their targets."""
    b, j = target.shape
    i = source[:, None].expand(b, j).flatten()
    t = target.flatten()
    found, root = [], []
    for part in torch.arange(len(i), device=i.device).split(batch):
        q, warp, seen = predict(views, grid, i[part], t[part], tolerance=tolerance)
        seen &= (i[part] != t[part])[:, None]
        levels = tuple((level, 4) for level in range(coarse, -1, -1))
        q, r = views.match(i[part], t[part], q, warp, seen, iterations=levels)
        found.append(q)
        root.append(r)
    shape = (b, j, views.width)
    return torch.cat(found).view(*shape, 2), torch.cat(root).view(*shape, 2, 2)


@torch.no_grad()
def solve_depth(views, grid, target, *, coarse, tolerance, block=8, batch=16, with_energy=False):
    """Depth of every source pixel with the cameras fixed. Updates `grid.inverse`.

    Returns its relative uncertainty, its reprojection error in pixels and the
    number of views that found it.
    """
    n = len(grid.pose)
    inverse, sigma, error, count, energy = [], [], [], [], []
    for part in torch.arange(n, device=grid.pose.device).split(block):
        found, root = _match(
            views,
            grid,
            part,
            target[part],
            coarse=coarse,
            tolerance=tolerance,
            batch=batch,
        )
        b = len(part)
        small = Grid(
            torch.cat((grid.pose[part], grid.pose)),
            torch.cat((grid.log_focal[part], grid.log_focal)),
            torch.arange(b + n, device=part.device),
            grid.center,
            grid.pixel[part],
            grid.inverse[part].clone(),
            target[part] + b,
            found,
            root,
        )
        refine_depth(small, scale=3.0, iterations=3)
        refine_depth(small, scale=1.0, iterations=4)
        stats = reliability(small, with_energy=with_energy)
        s, e, c = stats[:3]
        if with_energy:
            energy.append(stats[3])
        for store, value in zip(
            (inverse, sigma, error, count), (small.inverse, s, e, c), strict=True
        ):
            store.append(value)
    grid.inverse = torch.cat(inverse)
    result = torch.cat(sigma), torch.cat(error), torch.cat(count)
    return (*result, torch.cat(energy)) if with_energy else result


def _smooth(image, weight, sigma):
    """Normalized Gaussian average of (H, W) where `weight` is positive."""
    radius = max(1, round(2.5 * sigma))
    axis = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-0.5 * (axis / sigma) ** 2)
    stack = torch.stack((image * weight, weight))[:, None]
    for shape, pad in (((1, 1, 1, -1), (radius, radius, 0, 0)),
                       ((1, 1, -1, 1), (0, 0, radius, radius))):  # fmt: skip
        stack = F.conv2d(F.pad(stack, pad), kernel.view(shape))
    return stack[0, 0] / stack[1, 0].clamp_min(1.0e-9), stack[1, 0]


def facing(depth, k):
    """Cosine between sight line and surface normal, and the length of each ray."""
    h, w = depth.shape
    v, u = torch.meshgrid(
        torch.arange(h, device=depth.device) + 0.5,
        torch.arange(w, device=depth.device) + 0.5,
        indexing="ij",
    )
    ray = torch.stack(
        ((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], torch.ones_like(u)), -1
    ).to(depth)
    p = ray * depth[..., None]
    across, down = torch.zeros_like(p), torch.zeros_like(p)
    across[:, 1:-1] = p[:, 2:] - p[:, :-2]
    down[1:-1] = p[2:] - p[:-2]
    normal = F.normalize(torch.linalg.cross(across, down), dim=-1)
    length = ray.norm(dim=-1)
    return (normal * ray).sum(-1).abs() / length, length


def beside_jump(depth, known, *, limit, reach=2):
    """Pixels of (N, H, W) depth within `reach` of a jump larger than `limit`."""
    jump = torch.zeros_like(known)
    for axis in (1, 2):
        n = depth.shape[axis] - 1
        a, b = (slice(None),) * axis + (slice(0, n),), (slice(None),) * axis + (slice(1, None),)
        far = known[a] & known[b] & ((depth[a] - depth[b]).abs() > limit)
        jump[a] |= far
        jump[b] |= far
    size = 2 * reach + 1
    return F.max_pool2d(jump[:, None].float(), size, 1, reach)[:, 0] > 0


def fuse(maps, low, high, *, voxel=0.8, band=3.2, device="cuda", block=2_000_000):
    """Average depth maps (W, K, depth, weight, rgb, empty) in a distance volume.

    `empty` is the distance in pixels to the subject's outline, zero inside it.
    The third largest of them bounds the surface, so one bad outline does no harm.
    """
    low = np.asarray(low, float)
    shape = np.ceil((np.asarray(high, float) - low) / voxel).astype(int) + 1
    if len(shape) != 3 or shape.min() < 4 or not 0 < voxel < band:
        raise ValueError("Invalid volume bounds or resolution")
    if shape.prod() > 90_000_000:
        raise ValueError("Volume too large. Use a coarser voxel or tighter bounds")
    size, dims = int(shape.prod()), [int(n) for n in shape]
    total = torch.zeros(6, size, device=device)
    bound = torch.zeros(3, size, device=device)
    start = torch.as_tensor(low, dtype=torch.float32, device=device)
    axes = [torch.arange(n, device=device) * voxel for n in dims]
    used = 0
    for item in maps:
        w, k, depth, weight, color, empty = (a.float() for a in item)
        cosine, length = facing(depth, k)
        weight = weight * ((cosine - 0.2) / 0.5).clamp(0, 1) ** 2
        plate = torch.cat(
            (torch.stack((depth, weight, cosine * length, empty), -1), color), -1
        )
        h, wide = depth.shape
        for begin in range(0, size, block):
            index = torch.arange(begin, min(begin + block, size), device=device)
            i = index // (dims[1] * dims[2])
            j = (index // dims[2]) % dims[1]
            point = torch.stack((axes[0][i], axes[1][j], axes[2][index % dims[2]]), -1)
            local = (point + start) @ w[:3, :3].T + w[:3, 3]
            z = local[:, 2]
            u = (local[:, 0] / z * k[0, 0] + k[0, 2]).floor().long()
            v = (local[:, 1] / z * k[1, 1] + k[1, 2]).floor().long()
            seen = (z > 0) & (u >= 0) & (v >= 0) & (u < wide) & (v < h)
            index, z = index[seen], z[seen]
            here = plate[v[seen], u[seen]]
            distance = (here[:, 0] - z) * here[:, 2]
            aside = here[:, 3] > 0
            place, gap = index[aside], here[aside, 3] * z[aside] / k[0, 0]
            for rank in range(3):
                other = bound[rank, place]
                bound[rank, place] = torch.maximum(gap, other)
                gap = torch.minimum(gap, other)
            keep = (here[:, 1] > 1.0e-3) & (distance.abs() < band)
            index, here, distance = index[keep], here[keep], distance[keep]
            mass = here[:, 1]
            total[0].index_add_(0, index, mass)
            total[1].index_add_(0, index, mass * distance)
            total[2].index_add_(0, index, mass * distance.square())
            for channel in range(3):
                total[3 + channel].index_add_(0, index, mass * here[:, 4 + channel])
        used += 1
    if used < 2:
        raise ValueError("A surface needs at least two depth maps")
    return total.view(6, *dims), bound[2].view(*dims), start, voxel


def rims(
    image, w, k, inside, volume, start, voxel, *,
    minimum=1.5, reach=2.5, hull=None, touch=(14.0, 45.0), trust=None,
):  # fmt: skip
    """Points where the outline of one photograph touches the subject.

    The sight line through an outline is tangent to the surface. That fixes the
    distance in the picture plane, to a fraction of a pixel. The place along the
    line is where it comes closest to the averaged surface.

    Bare skin can fool that average by several millimeters. A line that passes
    it by more than `reach` still gets its place from `hull`, the `bound` of
    `fuse`, if the outlines of all views leave it a single short stretch where
    it can touch the subject. A line along a broad shape such as a skull stays
    close to it for a while. One past a nose or an ear does not, and those move
    a little between photographs. So only stretches within `touch` count, in
    units of the points. `trust` is a coarser image that tells where the
    outline counts.
    """
    device = volume.device
    h, width = inside.shape
    smooth = gaussian_filter(inside.astype(float), 2.0)
    edge = inside & ~binary_erosion(inside, border_value=1)
    v, u = np.nonzero(edge)
    keep = (u > 7) & (v > 7) & (u < width - 8) & (v < h - 8)
    if trust is not None:
        rows, columns = trust.shape
        keep &= trust[(v * rows // h).clip(0, rows - 1), (u * columns // width).clip(0, columns - 1)]
    u, v = u[keep], v[keep]
    if not len(u):
        return np.zeros((0, 9))
    slope = -np.stack([a[v, u] for a in np.gradient(smooth)[::-1]], 1)
    slope /= np.linalg.norm(slope, axis=1)[:, None] + 1e-12
    # The edge lies where the contrast to the backdrop falls to half.
    plate = plate_color(np.asarray(image))
    image = np.asarray(image, float) / 255
    contrast = np.abs(image - plate).max(-1)
    step = np.arange(-5.0, 3.01, 0.25)
    at = np.stack((u, v), 1)[:, None] + step[None, :, None] * slope[:, None]
    line = map_coordinates(contrast, at[..., ::-1].reshape(-1, 2).T, order=1)
    line = line.reshape(len(u), -1)
    body = np.median(line[:, :9], 1)
    over = line > 0.5 * body[:, None]
    last = over.shape[1] - 1 - over[:, ::-1].argmax(1)
    keep = over.any(1) & (last < over.shape[1] - 1) & (last > 0) & (body > 0.1)
    last, line, body, u, v, slope = (
        a[keep] for a in (last, line, body, u, v, slope)
    )
    row = np.arange(len(u))
    a, b = line[row, last], line[row, last + 1]
    place = step[last] + 0.25 * (a - 0.5 * body) / np.maximum(a - b, 1e-9)
    xy = np.stack((u, v), 1) + 0.5 + place[:, None] * slope
    color = image[(v - 4 * slope[:, 1]).round().astype(int),
                  (u - 4 * slope[:, 0]).round().astype(int)]  # fmt: skip

    cast = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    w, k = w.float(), k.float()
    ray = torch.cat((cast(xy), torch.ones(len(xy), 1, device=device)), 1)
    ray = ray @ torch.linalg.inv(k).T
    eye = -w[:3, :3].T @ w[:3, 3]
    ray = ray @ w[:3, :3]
    dims = torch.tensor(volume.shape[1:], device=device)
    corner = start + (dims - 1) * voxel
    middle = ((0.5 * (start + corner) - eye) @ w[2, :3]).item()
    half = 0.5 * float((corner - start).norm())
    z = torch.arange(middle - half, middle + half, 1.0, device=device)
    point = eye + ray[:, None] * z[None, :, None]
    grid = 2 * (point - start) / (corner - start) - 1
    field = torch.where(
        volume[0] > minimum, volume[1] / volume[0].clamp_min(1e-6), 50.0
    )
    near = F.grid_sample(
        field[None, None], grid.flip(-1)[None, None], align_corners=True,
        padding_mode="border",
    )[0, 0, 0]  # fmt: skip
    near = torch.where((grid.abs() < 1).all(-1), near, 50.0)
    gap, i = near.min(1)
    good = gap.abs() < reach
    if hull is not None:
        free = F.grid_sample(
            hull[None, None].float(), grid.flip(-1)[None, None], align_corners=True,
            padding_mode="border",
        )[0, 0, 0]  # fmt: skip
        free = torch.where((grid.abs() < 1).all(-1), free, 50.0)
        # Outlines differ by a pixel or two, so this one may pass just outside.
        least = free.amin(1, keepdim=True)
        free = (free < least + 0.5 * voxel) & (least < 2 * voxel)
        starts = free[:, :1].sum(1) + (free[:, 1:] & ~free[:, :-1]).sum(1)
        length = free.sum(1)
        alone = ~good & (gap > 0) & (starts == 1) & (length >= touch[0]) & (length <= touch[1])
        middle = (free * torch.arange(len(z), device=device)).sum(1) / length.clamp_min(1)
        i = torch.where(alone, middle.round().long(), i)
        good |= alone
    good = good.cpu().numpy()
    point = point[torch.arange(len(i), device=device), i]
    normal = np.einsum("na,ab->nb", slope, w[:2, :3].cpu().numpy())
    # Tilt the picture normal so that it is square to the slanted sight line.
    sight = ray.cpu().numpy()
    sight /= np.linalg.norm(sight, axis=1)[:, None]
    normal -= sight * (normal * sight).sum(1)[:, None]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return np.column_stack((point.cpu().numpy(), normal, color))[good]


def gather(rows, *, cell=0.8, least=4):
    """Average the rim points of all views per small cell and direction."""
    key = np.column_stack((np.floor(rows[:, :3] / (2 * cell)), np.round(rows[:, 3:6])))
    _, label, count = np.unique(
        key.astype(np.int32), axis=0, return_inverse=True, return_counts=True
    )
    label = label.reshape(-1)
    mean = np.stack([np.bincount(label, c) for c in rows.T], 1) / count[:, None]
    normal = mean[:, 3:6] / np.linalg.norm(mean[:, 3:6], axis=1)[:, None]
    error = ((rows[:, :3] - mean[label, :3]) * normal[label]).sum(1)
    spread = np.sqrt(np.bincount(label, error**2) / count)
    use = count >= least
    return Surface(*(a[use] for a in (mean[:, :3], normal, mean[:, 6:9],
                                      count.astype(float), spread)))  # fmt: skip


def _alike(a, b):
    """Whether pairs of points (N, K) can lie on the same patch of one material."""
    same = (a.normal[:, None] * b.normal).sum(-1) > 0.6
    return same & (abs(a.color[:, None] - b.color).max(-1) < 0.25)


def calibrate(surface, rim, *, reach=15.0, width=6.0, weak=3.0):
    """Move averaged points by what the outlines around them miss.

    A matched patch is flat, so its depth cuts off convex shapes. The error
    changes slowly along the surface, and the rim points measure it.
    """
    tree = cKDTree(surface.position)
    distance, i = tree.query(rim.position, k=8, workers=-1)
    there = surface.take(i)
    # On bare skin the average can be so far off that nothing is closer.
    use = (distance < np.where(distance[:, :1] < 4.0, 4.0, 8.0)) & _alike(rim, there)
    miss = ((rim.position[:, None] - there.position) * there.normal).sum(-1)
    miss = np.nanmedian(np.where(use, miss, np.nan)[use.sum(1) > 2], 1)
    rim = rim.take(use.sum(1) > 2)
    count = min(48, len(rim))
    if not count:
        return surface
    distance, i = cKDTree(rim.position).query(surface.position, k=count, workers=-1)
    distance, i = distance.reshape(len(surface), -1), i.reshape(len(surface), -1)
    weight = np.exp(-((distance / width) ** 2)) * (distance < reach)
    weight *= _alike(surface, rim.take(i))
    shift = (weight * miss[i]).sum(1) / (weight.sum(1) + weak)
    return replace(surface, position=surface.position + shift[:, None] * surface.normal)


def crossings(volume, bound, start, voxel, *, minimum=1.5):
    """Points where the averaged distance changes sign along the grid axes."""
    support, valid = volume[0], volume[0] > minimum
    mean = volume[1:] / support.clamp_min(1.0e-6)
    spread = (mean[1] - mean[0].square()).clamp_min(0).sqrt()
    # Outside an outline by a distance means at least as far from the surface.
    field = torch.where(bound > 0, torch.maximum(mean[0], bound), mean[0])
    color = mean[2:]
    gradient = torch.zeros(3, *field.shape, device=field.device)
    held = valid.clone()
    for axis in range(3):
        n = field.shape[axis]
        ahead, behind = (field.narrow(axis, k, n - 2) for k in (2, 0))
        gradient[axis].narrow(axis, 1, n - 2).copy_(ahead - behind)
        both = valid.narrow(axis, 2, n - 2) & valid.narrow(axis, 0, n - 2)
        held.narrow(axis, 1, n - 2).logical_and_(both)
        held.narrow(axis, 0, 1).fill_(False)
        held.narrow(axis, n - 1, 1).fill_(False)
    rows = []
    for axis in range(3):
        n = field.shape[axis] - 1
        a, b = field.narrow(axis, 0, n), field.narrow(axis, 1, n)
        cut = held.narrow(axis, 0, n) & held.narrow(axis, 1, n) & ((a > 0) != (b > 0))
        one = cut.nonzero()
        two = one.clone()
        two[:, axis] += 1
        t = a[cut] / (a[cut] - b[cut])

        def mix(values, one=one, two=two, t=t):
            return torch.lerp(
                values[(..., *one.unbind(1))], values[(..., *two.unbind(1))], t
            )

        place = one.float()
        place[:, axis] += t
        rows.append(
            torch.cat(
                (
                    place * voxel + start,
                    mix(gradient).T,
                    mix(color).T,
                    mix(support)[:, None],
                    mix(spread)[:, None],
                ),
                1,
            )
        )
    data = torch.cat(rows)
    # A true distance grows by one unit per unit travelled.
    slope = data[:, 3:6].norm(dim=1) / (2 * voxel)
    data = data[(slope > 0.45) & (slope < 1.6)]
    if not len(data):
        raise ValueError("The views agree on no surface")
    data[:, 3:6] = F.normalize(data[:, 3:6], dim=1)
    data = data.double().cpu().numpy()
    return Surface(data[:, :3], data[:, 3:6], data[:, 6:9], data[:, 9], data[:, 10])


def limits(bound, start, voxel, measured, *, gap=3.0):
    """Where the outlines alone end the subject, away from every measured point.

    A dark crease such as the skin under a jaw can stay unmeasured in all views.
    The surface there is on or inside these points, never outside. They carry
    no views and no color.
    """
    dims = torch.tensor(bound.shape, device=bound.device)
    gradient = torch.stack(
        [(bound.roll(-1, a) - bound.roll(1, a)) / (2 * voxel) for a in range(3)]
    )
    rows = []
    for axis in range(3):
        n = bound.shape[axis] - 1
        a, b = bound.narrow(axis, 0, n), bound.narrow(axis, 1, n)
        for inner, outer, sign in ((a, b, 1), (b, a, -1)):
            cut = (inner == 0) & (outer > 0) & (outer < 2 * voxel)
            place = cut.nonzero()
            place[:, axis] += sign > 0
            edge = ((place > 1) & (place < dims - 2)).all(1)
            place, value = place[edge], outer[cut][edge]
            normal = F.normalize(gradient[(slice(None), *place.unbind(1))].T, dim=1)
            slope = sign * normal[:, axis]
            # Each grid axis covers the parts of the surface that face it.
            good = slope > 0.57
            place, value, normal, slope = (
                x[good] for x in (place, value, normal, slope)
            )
            point = place * voxel + start
            point[:, axis] -= sign * (value / slope).clamp_max(voxel)
            rows.append(torch.cat((point, normal), 1))
    data = torch.cat(rows).double().cpu().numpy()
    far = cKDTree(measured).query(data[:, :3], workers=-1)[0] > gap
    data, none = data[far], np.zeros(int(far.sum()))
    return Surface(data[:, :3], data[:, 3:], np.zeros((len(data), 3)), none, none)


def overshoot(points, W, K, outside, *, limit=None, around=12):
    """99th percentile of how far a view's outline cuts into the surface points.

    `outside` holds the distance of each pixel to the outline. The result is in
    units of the points. A bust may end in another place in every photograph, or
    a collar may move. With `limit`, every outline is ignored within `around`
    pixels of points that it cuts off by more than that. Returns also where the
    outlines still count, (N, H, W).
    """
    x = points @ W[:, :3, :3].transpose(1, 2) + W[:, None, :3, 3]
    result, trust = [], torch.ones_like(outside, dtype=torch.bool)
    for y, k, empty, keep in zip(x, K, outside, trust, strict=True):
        u, v = (
            (y[:, a] / y[:, 2] * k[a, a] + k[a, 2]).floor().long() for a in (0, 1)
        )
        h, w = empty.shape
        seen = (y[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        u, v = u[seen], v[seen]
        gap = empty[v, u] * y[seen, 2] / k[0, 0]
        if limit is not None and bool((gap > limit).any()):
            count = torch.zeros(h * w, device=empty.device)
            count.index_add_(0, (v * w + u)[gap > limit], count.new_ones(int((gap > limit).sum())))
            # A single stray point is no part of the subject.
            count = F.avg_pool2d(count.view(1, 1, h, w), 5, 1, 2, divisor_override=1)
            keep &= F.max_pool2d((count >= 3).float(), 2 * around + 1, 1, around)[0, 0] == 0
            gap = gap[keep[v, u]]
        result.append(gap.quantile(0.99) if len(gap) else gap.new_tensor(torch.inf))
    result = torch.stack(result)
    return result if limit is None else (result, trust)


def measure(
    images,
    W,
    K,
    points,
    *,
    ids=None,
    voxel=0.8,
    stride=3,
    count=8,
    device="cuda",
    say=lambda *text: None,
    on_depth=None,
) -> Surface:
    """Surface of a rigid subject from calibrated RGB frames and rough seed points.

    `ids` limits the measurement to some views, such as the training split.
    Optional on_depth(ids, views, grid, sigma, error, count, energy) receives
    the final measured grid before fusion. Treat these arrays as read only.
    """
    began = time.monotonic()
    W, K, points = (np.asarray(a, float) for a in (W, K, points))
    ids = np.arange(len(W)) if ids is None else np.asarray(ids)
    if images.ndim != 4 or images.dtype != np.uint8 or len(images) != len(W):
        raise ValueError("Expected one RGB uint8 frame per calibrated view")
    center = K[ids][:, :2, 2]
    if np.ptp(center, 0).max() > 1.0e-3 or not np.allclose(K[:, 0, 0], K[:, 1, 1]):
        raise ValueError("Expected square pixels and one principal point")
    target = nearby(W[ids], points, count=count)
    pose = torch.as_tensor(W[ids], device=device)
    lens = torch.as_tensor(K[ids], device=device)
    cloud = torch.as_tensor(points, device=device)
    frames = {"frames": np.asarray(images[ids])}
    grid = previous = None
    for step, coarse, tolerance in ((4 * stride, 2, 12.0), (stride, 1, 5.0)):
        views = Views(frames, device, step, margin=6)
        if grid is None:
            depth = seed_depth(views, pose, lens, cloud, cell=step)
        else:
            old, known = previous
            index = torch.arange(len(ids), device=device)[:, None]
            value, weight = old.lookup(
                known[0],
                known[1],
                index.expand(-1, views.width).flatten(),
                views.pixel.flatten(0, 1),
            )
            depth = seed_depth(views, pose, lens, cloud, cell=4 * stride)
            weight = weight.view_as(depth)
            depth = torch.where(weight > 0.3, value.view_as(depth), depth)
        grid = Grid(
            pose,
            lens[:, 0, 0].log(),
            torch.arange(len(ids), device=device),
            lens[0, :2, 2],
            views.pixel,
            1.0 / depth,
            None,
            None,
            None,
        )
        retain = on_depth is not None and step == stride
        stats = solve_depth(
            views,
            grid,
            torch.as_tensor(target, device=device),
            coarse=coarse,
            tolerance=tolerance,
            with_energy=retain,
        )
        sigma, error, found = stats[:3]
        if retain:
            on_depth(ids, views, grid, *stats)
        good = views.valid & (found >= 3) & (error < 1.5) & sigma.isfinite()
        say(
            round(time.monotonic() - began, 1),
            f"stride {step}",
            f"{float(good.sum() / views.valid.sum()):.3f} of the pixels measured",
        )
        known = views.spread(good[..., None].float())[..., 0] > 0
        depth = views.spread((1.0 / grid.inverse)[..., None])
        previous = views, (depth, known)
    inside = subject(frames["frames"], margin=0, device=device).cpu().numpy()
    typical = sigma[good].median()
    trust = good / (1 + (sigma / typical).square()) * torch.exp(-error)
    # A cell spans a few millimeters. A surface this steep is seen better elsewhere.
    unit = depth[..., 0][known].median() / lens[0, 0, 0]
    jump = beside_jump(depth[..., 0], known, limit=float(3.5 * stride * unit))
    weight = views.spread(trust[..., None].float())[..., 0] * ~jump
    half = stride // 2
    grid_like = (slice(half, None, stride),) * 2
    height, width = views.shape
    rgb = np.stack([f[grid_like][:height, :width] for f in frames["frames"]])
    inside = subject(frames["frames"], margin=0, device=device).cpu().numpy()
    # A highlight can be as pale as the backdrop. It is not a hole.
    outside = np.stack(
        [
            distance_transform_edt(~binary_fill_holes(m))[grid_like][:height, :width]
            for m in inside
        ]
    )
    outside = torch.as_tensor(outside / stride, dtype=torch.float32, device=device)
    scaled = lens.clone()
    scaled[:, :2] /= stride

    def maps(outline):
        for i in range(len(ids)):
            clear, mass = _smooth(depth[i, ..., 0].float(), weight[i], 1.0)
            color = torch.as_tensor(rgb[i], device=device).float() / 255
            empty = outside[i] * outline[i]
            yield pose[i], scaled[i], clear, weight[i] * (mass > 0.05), color, empty

    span = grid.points()[good]
    span = span[:: max(1, len(span) // 400_000)]
    low, high = (span.quantile(q, 0).cpu().numpy() for q in (0.001, 0.999))
    box = low - 6 * voxel, high + 6 * voxel
    options = {"band": 4 * voxel, "device": device}
    # A first pass on a coarse grid tells which outlines fit the common surface.
    none = torch.zeros(len(ids), device=device)
    rough = crossings(*fuse(maps(none), *box, voxel=1.5 * voxel, **options))
    sure = rough.position[rough.views > np.median(rough.views)][::5]
    sure = torch.as_tensor(sure, dtype=pose.dtype, device=device)
    cut, trust = overshoot(sure, pose, scaled, outside, limit=4 * voxel)
    outside *= trust
    fits = cut < 1.5 * voxel
    say(
        round(time.monotonic() - began, 1),
        f"{int(fits.sum())} of {len(ids)} outlines fit the surface",
    )
    odd = ids[(~fits).cpu().numpy()]
    if len(odd):
        say("outlines left out:", ",".join(map(str, odd)))
    volume, bound, start, voxel = fuse(maps(fits), *box, voxel=voxel, **options)
    result = crossings(volume, bound, start, voxel)
    rows = [
        rims(
            frames["frames"][i],
            pose[i],
            lens[i],
            binary_fill_holes(inside[i]),
            volume,
            start,
            voxel,
            hull=bound,
            trust=trust[i].cpu().numpy(),
        )
        for i in torch.nonzero(fits)[:, 0].tolist()
    ]
    rim = gather(np.concatenate(rows), cell=voxel)
    result = calibrate(result, rim)
    known = np.concatenate((result.position, rim.position))
    pair = result, rim, limits(bound, start, voxel, known)
    result = Surface(
        *(np.concatenate([getattr(s, k) for s in pair]) for k in vars(rim))
    )
    say(round(time.monotonic() - began, 1), len(rim), "of the points from outlines")
    say(round(time.monotonic() - began, 1), len(pair[2]), "points are only a limit")
    say(round(time.monotonic() - began, 1), len(result), "surface points")
    return result


def measure_capture(capture, images=None, **options) -> Surface:
    """Measure a calibrated `scene.npz` or a bundle. Bundles use their training views."""
    capture = Path(capture)
    if capture.is_dir():
        from .bundle import read_bundle

        bundle = read_bundle(capture)
        W, K, points = bundle.W, bundle.K, bundle.points_mm
        options.setdefault("ids", np.asarray(bundle.splits.get("train") or range(len(W))))
        if images is None:
            if len(bundle.frame_paths) != len(W):
                raise ValueError("The bundle has no frames. Supply its photographs")
            from PIL import Image

            images = np.stack(
                [np.asarray(Image.open(p).convert("RGB")) for p in bundle.frame_paths]
            )
    else:
        with np.load(capture, allow_pickle=False) as data:
            W, K, points = data["W"], data["K"], data["p"]
    if images is None or points is None:
        raise ValueError("A surface needs the calibrated photographs and seed points")
    return measure(images, W, K, points, **options)
