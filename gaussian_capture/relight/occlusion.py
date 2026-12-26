# SPDX-License-Identifier: MIT
"""Power-independent shadow queries for a triangle surface interleaved with splats.

Use a solid depth test for the watertight pieces of a model and a deep
transmittance map for fibres and other partial occluders. Compare first,
then filter. Averaging depths at a discontinuity invents a third surface.
World coordinates, offsets and radii use the same units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .light import Rays


def basis(z):
    """Light frame continuous across yaw arcs, including the frontal view."""
    z = F.normalize(z, dim=0)
    axis = torch.where(
        z[1].abs() < 0.999999,
        z.new_tensor([0.0, 1.0, 0.0]),
        z.new_tensor([0.0, 0.0, 1.0]),
    )
    u = F.normalize(torch.linalg.cross(axis, z), dim=0)
    return torch.stack([u, torch.linalg.cross(z, u), z])


@dataclass(frozen=True)
class Projection:
    origin: torch.Tensor
    frame: torch.Tensor
    size: int
    radius: float
    distance: float | None

    def __post_init__(self):
        if self.size < 2 or not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("invalid shadow extent")
        d = self.distance
        if d is not None and (not math.isfinite(d) or d <= self.radius):
            raise ValueError("light must lie outside the bounding sphere")

    @property
    def pixel(self):
        correction = (
            1.0
            if self.distance is None
            else math.sqrt(1.0 - (self.radius / self.distance) ** 2)
        )
        return self.radius / (0.49 * self.size * correction)

    def project(self, xyz):
        """Zero-based pixel centres and distance relative to the object centre."""
        local = (xyz - self.origin) @ self.frame.T
        depth = local[:, 2]
        xy = local[:, :2] / self.pixel
        if self.distance is not None:
            xy = xy / (1.0 + depth[:, None] / self.distance)
        return xy + 0.5 * (self.size - 1), depth

    def camera(self):
        """Pinhole equivalent for a splat rasterizer with finite clipping planes.

        Rescale positions AND all three radii by the same returned factor.
        In the parallel limit parallax at the rim stays below 1/16 texel.
        """
        reach = self.radius * 8 * self.size if self.distance is None else self.distance
        scale = 2048.0 / reach
        w = torch.eye(4, device=self.frame.device, dtype=self.frame.dtype)
        w[:3, :3] = self.frame
        w[2, 3] = reach * scale
        k = torch.eye(3, device=w.device, dtype=w.dtype)
        k[:2, :2] *= reach / self.pixel
        k[:2, 2] = self.size / 2.0
        return scale, w, k

    def slope(self, normal, xy, depth):
        """dz/d(pixel) of the receiver plane, with finite grazing behaviour."""
        local = normal @ self.frame.T
        jac = local[:, 2]
        texel = self.pixel
        if self.distance is not None:
            jac = jac + (local[:, :2] * (xy - 0.5 * (self.size - 1))).sum(1) * (
                texel / self.distance
            )
            texel = texel * (1.0 + depth / self.distance)
        factor = -texel * jac.sign() / jac.abs().clamp_min(0.15)
        return factor[:, None] * local[:, :2]


@torch.no_grad()
def depth_map(projection, vertices, triangles):
    """Two-sided nearest surface with perspective-correct depth interpolation.

    The mesh is inside the supplied bounding ball. Infinity denotes a miss.
    Back-to-front winding and zero-area triangles are safe. Store relative
    depths even with finite sources so precision survives long focal lengths.
    """
    n = projection.size
    z = vertices.new_full((n * n,), torch.inf)
    uv, depth = projection.project(vertices)
    tri = uv[triangles]
    lo = tri.amin(1).ceil().long().clamp(0, n)
    hi = tri.amax(1).floor().long().clamp(-1, n - 1)
    wh = (hi - lo + 1).clamp_min(0)
    count = wh.prod(1)
    ids = torch.repeat_interleave(count)
    ordinal = (
        torch.arange(len(ids), device=vertices.device) - (count.cumsum(0) - count)[ids]
    )
    x = lo[ids, 0] + ordinal % wh[ids, 0]
    y = lo[ids, 1] + ordinal // wh[ids, 0]
    a, b, c = tri.unbind(1)
    b, c = b - a, c - a
    area = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    dx, dy = x - a[ids, 0], y - a[ids, 1]
    u = (dx * c[ids, 1] - dy * c[ids, 0]) / area[ids]
    v = (dy * b[ids, 0] - dx * b[ids, 1]) / area[ids]
    w = 1.0 - u - v
    good = (torch.minimum(w, torch.minimum(u, v)) >= -1.0e-5) & (
        area[ids].abs() > 1.0e-10
    )

    def interp(values):
        f = values[triangles]
        return w * f[ids, 0] + u * f[ids, 1] + v * f[ids, 2]

    if projection.distance is None:
        hit = interp(depth)
    else:
        perspective = (1.0 + depth / projection.distance).reciprocal()
        hit = interp(depth * perspective) / interp(perspective).clamp_min(1.0e-10)
    z.scatter_reduce_(0, x + n * y, hit.masked_fill_(~good, torch.inf), "amin")
    return z.view(n, n)


def _compare(image, xy, depth, slope, bias, width, shift):
    """Tent filter of four comparisons with receiver-plane compensation."""
    coordinate = xy + shift
    base = torch.floor(coordinate)
    frac = coordinate - base
    ix = base.long()
    samples = []
    separation = []
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x = ix[:, 0] + dx
        y = ix[:, 1] + dy
        inside = (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
        front = image[y.clamp(0, image.shape[0] - 1), x.clamp(0, image.shape[1] - 1)]
        dz = (x - xy[:, 0]) * slope[:, 0] + (y - xy[:, 1]) * slope[:, 1]
        gap = depth + dz - front
        ratio = (0.5 + (gap - bias) / width).clamp(0, 1)
        value = inside * (ratio.square() * (3.0 - 2.0 * ratio))
        samples.append(value)
        separation.append(value * gap.clamp_min(0.0))

    def filter4(a, b, c, d):
        # A fully covered tent should yield exactly one even in float32.
        u, v = frac.unbind(1)
        return torch.lerp(torch.lerp(a, b, u), torch.lerp(c, d, u), v)

    return filter4(*samples), filter4(*separation)


@torch.no_grad()
def coverage(projection, image, xyz, normal, *, bias, spread=0.0, samples=1):
    """Coverage and path length through an opaque surface.

    A receiver-plane test estimates the distance to the first blocker.
    A finite disk lights a penumbra proportional to this separation. The
    surrounding taps are integrals of comparisons in a fixed pattern so
    neighbouring receivers and successive frames cannot pick different noise.
    """
    if samples < 1 or not math.isfinite(spread) or spread < 0:
        raise ValueError("invalid disk sampling")
    xy, depth = projection.project(xyz)
    slope = projection.slope(normal, xy, depth)
    width = 0.72 * projection.pixel
    mass, integral = _compare(image, xy, depth, slope, bias, width, 0.0)
    if samples > 1 and spread > 0:
        # Clamp only the filter support. For large disks use more sources,
        # each with a correspondingly smaller angular spread.
        # Search beyond the lit side of a discontinuity too. Otherwise the
        # shadow would jump from half strength to zero at the geometric edge.
        w = min(16, math.ceil(spread * projection.radius * 2 / projection.pixel))
        neg = -image[None]
        nearest = F.max_pool2d(neg, (1, 2 * w + 1), 1, (0, w))
        nearest = F.max_pool2d(nearest, (2 * w + 1, 1), 1, (w, 0))
        grid = (xy + 0.5) * (2.0 / projection.size) - 1.0
        lower = F.grid_sample(
            nearest[None].clamp_min(-projection.radius),
            grid[None, None],
            padding_mode="border",
            align_corners=False,
        ).reshape(-1)
        extent = (depth + lower).clamp_min(0.0)
        limit = (0.9 * extent * spread / projection.pixel).clamp(max=16.0)
        for i in range(1, samples):
            a = i * math.pi * (3.0 - math.sqrt(5.0))
            r = math.sqrt((i - 0.5) / (samples - 1))
            delta = xy.new_tensor([r * math.cos(a), r * math.sin(a)])
            q, t = _compare(
                image, xy, depth, slope, bias, width, limit[:, None] * delta
            )
            mass += q
            integral += t
    else:
        samples = 1
    return (mass / samples).clamp(0, 1), integral / samples


@dataclass
class Medium:
    """A translucent caster. Set pixel_variance for conservative depth filtering.

    Supply the actual low-pass variance added by draw in square pixels. None
    keeps the original uncorrected peak and linear depth interpolation.
    """

    x: torch.Tensor
    q: torch.Tensor
    s: torch.Tensor
    o: torch.Tensor
    pixel_variance: float | None = None


def deep_map(projection, cloud, draw, slices=32):
    """Deposit each splat into two adjacent depth planes before integration.

    Each feature is composited with the *full* front-to-back alpha. A slice
    never restarts the transmittance at one. The returned texture contains
    remaining power with planes at the front and back boundaries.
    """
    if slices < 2:
        raise ValueError("need at least two layers")
    loc = cloud.x - projection.origin
    depth = loc @ projection.frame[2]
    coord = ((depth / projection.radius + 1) * (0.5 * (slices - 1))).clamp(
        0, slices - 1
    )
    i = coord.long().clamp_max(slices - 2)
    layers = coord.new_zeros(len(depth), slices)
    layers.scatter_(
        1, torch.stack([i, i + 1], 1), torch.stack([1 - (coord - i), coord - i], 1)
    )
    scale, w, k = projection.camera()
    if cloud.pixel_variance is not None:
        from .deep_transport import conserving_draw

        draw = conserving_draw(draw, variance=cloud.pixel_variance)
    color = draw(
        loc * scale, cloud.q, cloud.s * scale, cloud.o, layers, w, k, projection.size
    )[0]
    remaining = (1.0 - color.cumsum(2)).clamp(0.0, 1.0)
    return F.pad(remaining, (1, 0), value=1.0)


def transmission(projection, texture, xyz, lift=0.0):
    """Trilinear transmittance with half weight at the centre of a layer."""
    uv, z = projection.project(xyz)
    n = texture.shape[-1]
    plane = ((z - lift) / projection.radius + 1) * (0.5 * (n - 2)) + 0.5
    xy = (uv + 0.5) * (2.0 / projection.size) - 1.0
    zz = (plane + 0.5) * (2.0 / n) - 1.0
    grid = torch.cat([xy, zz[:, None]], dim=1)
    samples = F.grid_sample(
        texture.permute(2, 0, 1)[None, None],
        grid[None, None, None],
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return samples.reshape(-1)


@dataclass
class Scene:
    """Power-independent opaque and translucent occluders. Radius encloses both."""

    center: torch.Tensor
    radius: float
    vertices: torch.Tensor
    faces: torch.Tensor
    medium: Medium | None = None

    @torch.no_grad()
    def cast(
        self,
        toward,
        xyz,
        normals,
        draw,
        *,
        size=1024,
        distance=None,
        spread=0.0,
        samples=1,
        lift=0.0,
        bias=None,
        medium_size=768,
        medium_lift=0.0,
        slices=32,
        solid=None,
    ):
        """Return direct visibility, medium transmission and solid separation.

        Pass a DiskVisibility to replace the opaque depth map with rays.
        In that mode only the true receiver lift and the ray tolerance are
        applied. The raster bias and PCF sample count are map-specific.
        """
        frame = basis(-toward)
        proj = Projection(self.center, frame, size, self.radius, distance)
        lifted = xyz + torch.as_tensor(lift, device=xyz.device)[..., None] * normals
        if solid is None:
            z = depth_map(proj, self.vertices, self.faces)
            blocked, depth = coverage(
                proj,
                z,
                lifted,
                normals,
                bias=0.5 * proj.pixel if bias is None else bias,
                spread=spread,
                samples=samples,
            )
        else:
            blocked, depth = solid.coverage(
                proj, self.vertices, self.faces, lifted, spread
            )
        depth = (depth + blocked * ((xyz - lifted) @ frame[2])).clamp_min(0.0)
        if self.medium is None or not len(self.medium.x):
            veil = torch.ones_like(blocked)
        else:
            small = Projection(
                self.center, frame, min(medium_size, size), self.radius, distance
            )
            sample = transmission
            if self.medium.pixel_variance is not None:
                from .deep_transport import optical_transmission

                sample = optical_transmission
            tex = deep_map(small, self.medium, draw, slices)
            veil = sample(small, tex, xyz, medium_lift)
        return (1.0 - blocked) * veil, veil, depth

    def rays(self, lamp, xyz, normals, draw, **kwargs):
        """Integrate an area source. Power multiplies visibility only at shading."""
        d = lamp.distance
        if lamp.samples < 1 or lamp.radius < 0 or not math.isfinite(lamp.radius):
            raise ValueError("invalid area source")
        t = xyz.new_tensor(lamp.toward)
        power = xyz.new_tensor(lamp.power)
        if (
            not torch.isfinite(t).all()
            or not t.norm()
            or not torch.isfinite(power).all()
            or (power < 0).any()
        ):
            raise ValueError("invalid light")
        if d is not None and (not math.isfinite(d) or d <= self.radius):
            raise ValueError("light inside scene")
        r = lamp.radius if d is None else lamp.radius / d
        n = lamp.samples
        b = basis(t)
        u = torch.arange(n, dtype=xyz.dtype, device=xyz.device) + 0.5
        a = u * (math.pi * (3.0 - math.sqrt(5.0)))
        offset = (u / n).sqrt() * r * (n > 1)
        rays = (
            b[2]
            + (offset * a.cos())[:, None] * b[0]
            + (offset * a.sin())[:, None] * b[1]
        )
        spread = r / math.sqrt(n)
        unit = F.normalize(rays, dim=1)
        reach = [None] * n if d is None else (d * rays.norm(dim=1)).tolist()
        seen = [
            self.cast(
                axis, xyz, normals, draw, distance=distance, spread=spread, **kwargs
            )
            for axis, distance in zip(unit, reach, strict=True)
        ]
        fields = [torch.stack(values, 1) for values in zip(*seen, strict=True)]
        flux = power[None, None] / n
        width = t.new_full((n,), spread)
        if d is None:
            return Rays(unit[None], flux.expand(1, n, 3), width, *fields)
        delta = self.center + d * rays[None] - xyz[:, None]
        squared = delta.square().sum(-1, keepdim=True)
        return Rays(delta / squared.sqrt(), flux * d**2 / squared, width, *fields)
