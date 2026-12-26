# SPDX-License-Identifier: MIT
"""Reconstruct continuous material samples without changing 3DGS occlusion.

On a dense opaque sheet, sorting overlapping ellipsoids by center depth
systematically picks the material on the camera side of the footprint.
At a depth tie the selected material can switch even on a planar surface.

First integrate material charts as indicators, using normal transmittance.
Then estimate *only* the average radiance within the dominant visible chart
by normalized, tangent-compatible, sensor-filtered reconstruction. Keep
the original radiance on sparse, ambiguous and grazing rays. All chart
masses, interlopers, and any non-radiance channels are preserved.

The reusable plan is for fitting appearance at FIXED geometry. Rebuild it
if the camera, pose, opacity, or spatial support changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .raster import project, smooth


def _gate(value, lower, upper):
    return smooth((value - lower) / (upper - lower))


def filter_conics(conic, ratio, variance):
    """Change the width of a footprint while retaining its pixel filter.

    For Q = inverse(S + vI), return inverse(ratio² S + vI).
    Symmetric 2 by 2 matrices use packed entries (xx, xy, yy).
    """
    if not 0 < ratio <= 1 or not math.isfinite(variance) or variance < 0:
        raise ValueError("invalid filter or scale")
    a, b, c = conic.unbind(-1)
    scale = ratio * ratio
    det = (a * c - b * b).clamp_min(1e-18)
    add = (1.0 - scale) * variance * det
    u, h, v = scale * a + add, scale * b, scale * c + add
    return (
        torch.stack((u, h, v), -1) * (det / (u * v - h * h).clamp_min(1e-24))[..., None]
    )


@dataclass(frozen=True)
class Charts:
    """Compact labels for disjoint surfaces. Zero keeps conventional blending."""

    index: torch.Tensor
    count: int

    @classmethod
    def from_labels(cls, labels):
        if (
            labels.ndim != 1
            or labels.dtype.is_floating_point
            or labels.is_complex()
            or labels.dtype == torch.bool
        ):
            raise ValueError("expected one integer label for each point")
        levels = torch.unique(labels, sorted=True)
        if not len(levels) or levels[0] < 0:
            raise ValueError("expected non-negative labels")
        levels = levels[levels > 0]
        if not len(levels):
            raise ValueError("expected at least one positive label")
        return cls(torch.searchsorted(levels, labels) + (labels > 0), len(levels))

    def indicators(self, like):
        x = like.new_zeros(len(self.index), self.count + 1)
        return x.scatter_(1, self.index[:, None], 1.0)[:, 1:]


@dataclass(frozen=True)
class Sampling:
    """A positive, linear radiance map. Pixels and sites are zero-based."""

    charts: Charts
    site: torch.Tensor
    pixel: torch.Tensor
    weight: torch.Tensor
    dominant: torch.Tensor
    blend: torch.Tensor

    def required(self, visible):
        """Union with every reconstruction contributor, even if originally hidden."""
        mask = torch.zeros_like(self.charts.index, dtype=torch.bool)
        mask[visible] = True
        mask[self.site.long()] = True
        return torch.where(mask)[0]

    def image(self, features):
        """Centered contributions, including original mass and blend strength."""
        rows = features[self.site.long()]
        height, width = self.blend.shape
        total = rows.new_zeros(height * width, rows.shape[1])
        total.index_add_(0, self.pixel.long(), rows * self.weight[:, None].to(rows))
        return total.view(height, width, rows.shape[1])

    def integrate(self, features, rasterize, *, channels=3):
        """Resolve the first channels, leaving the others and alpha untouched.

        rasterize(packed) returns (H x W x C premultiplied sums, alpha)
        using the exact geometry and camera which produced this plan.
        It must use black as its backing. Composite the background later.
        """
        if (
            features.ndim != 2
            or len(features) != len(self.charts.index)
            or not 1 <= channels <= features.shape[1]
        ):
            raise ValueError("incompatible feature or channel count")
        rgb = features[:, :channels]
        # Put each chart in its own group of channels. The zeroth slot
        # belongs to volume samples and can never be replaced. A different
        # chart partially occluding the dominant one keeps its exact value.
        count = self.charts.count + 1
        slots = self.charts.index[:, None, None].expand(-1, 1, channels)
        pack = features.new_zeros(len(rgb), count, channels)
        pack.scatter_(1, slots, rgb[:, None])
        original, alpha = rasterize(
            torch.cat((pack.flatten(1), features[:, channels:]), 1)
        )
        if original.shape[:2] != self.blend.shape or original.shape[-1] != (
            features.shape[-1] + channels * self.charts.count
        ):
            raise ValueError("unexpected raster shape")
        pieces = original[..., : count * channels].unflatten(-1, (count, channels))
        gain = pieces.new_ones(pieces.shape[:-1])
        gain.scatter_(
            -1, self.dominant[..., None].long(), (1.0 - self.blend[..., None]).to(gain)
        )
        resolved = (pieces * gain[..., None]).sum(-2) + self.image(rgb)
        return torch.cat((resolved, original[..., count * channels :]), -1), alpha


@torch.no_grad()
def sample_surface(
    x,
    q,
    s,
    opacity,
    normal,
    charts,
    view,
    intrinsics,
    size,
    *,
    thickness,
    ratio=0.52,
    radius=3,
    eps=0.09,
    projector=project,
):
    """Measure chart masses with the original rasterizer, then build a gather.

    thickness is the maximum distance to the observed tangent plane in
    scene units. normal contains posed, outward GEOMETRIC unit normals.
    The raster callback in Sampling.integrate must use the same eps and
    camera. Pass size as a side length or (width, height).
    """
    width, height = (size, size) if isinstance(size, int) else size
    if (
        not isinstance(radius, int)
        or radius < 1
        or not math.isfinite(thickness)
        or thickness <= 0
        or min(width, height) < 1
    ):
        raise ValueError("invalid reconstruction support")
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or normal.shape != x.shape
        or opacity.shape != x.shape[:1]
        or charts.index.shape != opacity.shape
    ):
        raise ValueError("inconsistent sample dimensions")
    if width * height >= 2**31 or len(x) >= 2**31:
        raise ValueError("surface lookup exceeds index range")
    labels = charts.index
    member = labels > 0
    # A local origin keeps weighted sums well conditioned in translated scenes.
    origin = x.mean(0)
    observed = torch.where(member[:, None], normal, 0.0)
    loc = torch.where(member[:, None], x - origin, 0.0)
    total, _, payload, meta = projector(
        x,
        q,
        s,
        opacity,
        observed,
        view,
        intrinsics,
        x.new_zeros(3),
        size,
        eps=eps,
        extra=torch.cat((loc, charts.indicators(x)), 1),
    )
    masses = payload[..., 3:]
    mass, dominant = masses.max(-1)
    dominant += 1
    inv = 1.0 / masses.sum(-1, keepdim=True).clamp_min(1e-5)
    anchor = payload[..., :3] * inv + origin
    length = (total * inv).norm(dim=2)
    plane = F.normalize(total, dim=2)
    center = -(view[:3, :3].T @ view[:3, 3])
    facing = (F.normalize(center - anchor, dim=2) * plane).sum(2)
    trust = _gate(length, 0.927, 0.988) * _gate(facing, 0.32, 0.62)
    trust *= _gate(mass, 0.94, 0.9998)

    # Include sites which a conventional visibility gradient may have
    # completely missed behind another sample of this same sheet.
    active = member & (meta["radii"][0].amin(-1) > 0)
    active &= (F.normalize(center - x, dim=1) * normal).sum(1) > 0.1
    sites = torch.where(active)[0]
    xy = meta["means2d"][0, sites]
    conic = filter_conics(meta["conics"][0, sites], ratio, eps)
    uv = xy.floor().long()
    offsets = torch.arange(-radius, radius + 1, device=x.device)
    grid = torch.cartesian_prod(offsets, offsets)
    delta = uv.to(x) + 0.5 - xy
    dx = delta[:, 0, None] + grid[None, :, 0]
    dy = delta[:, 1, None] + grid[None, :, 1]
    qa, qb, qc = conic[:, None].unbind(-1)
    power = (qa * dx + 2.0 * qb * dy) * dx + qc * dy.square()
    row, column = torch.where(power < 12.25)
    col, line = (uv[row] + grid[column]).unbind(1)
    inside = (col >= 0) & (line >= 0) & (col < width) & (line < height)
    col, line = col.clamp(0, width - 1), line.clamp(0, height - 1)
    keep = (
        inside & (trust[line, col] > 0.0) & (dominant[line, col] == labels[sites[row]])
    )
    row, column, col, line = row[keep], column[keep], col[keep], line[keep]
    site = sites[row]
    n = plane[line, col]
    gap = ((x[site] - anchor[line, col]) * n).sum(-1).abs()
    match = _gate((normal[site] * n).sum(-1), 0.78, 0.94)
    match *= 1.0 - _gate(gap, thickness * 0.28, thickness)
    # A smooth taper makes contributions vanish before raster support or
    # the finite stencil changes membership at a subpixel pan.
    distance = torch.maximum(dx[row, column].abs(), dy[row, column].abs())
    support = 1.0 - _gate(distance, radius - 0.25, radius + 0.5)
    exponent = power[row, column]
    support *= 1.0 - _gate(exponent, 9.0, 12.25)
    density = opacity[site] * match * support * torch.exp(-0.5 * exponent)
    pixel = line * width + col
    amount = x.new_zeros(width * height).index_add_(0, pixel, density)
    second = x.new_zeros(width * height).index_add_(0, pixel, density.square())
    effective = amount.square() / second.clamp_min(1e-7)
    admitted = _gate(amount, 0.23, 1.2) * _gate(effective, 1.9, 3.8)
    blend = trust * admitted.view(height, width)
    weight = density * ((blend * mass).flatten() / amount.clamp_min(1e-5))[pixel]
    use = weight > 0
    return Sampling(
        charts, site[use].int(), pixel[use].int(), weight[use], dominant.int(), blend
    )
