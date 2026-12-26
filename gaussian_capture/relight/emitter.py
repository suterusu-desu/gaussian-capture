# SPDX-License-Identifier: MIT
"""Finite emitter visibility on a triangle mesh, evaluated at Gaussian receivers.

Each sample joins a point on the source to a point on the receiving
ellipse. Test occlusion *before* integration. The reference intersects rays
and triangles directly. The optional CUDA implementation instead projects
the scene for each source point, bins faces, and evaluates the same
intersection at continuous sample locations. Bin size affects cost only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=16)
def _pairs(count):
    """Symmetric product quadrature of a disk and a bivariate normal."""
    if count == 1:
        return torch.zeros(1, 4, dtype=torch.float32, device="cpu")
    # A fixed sequence avoids temporally uncorrelated shadow noise. Keep
    # disk area and receiver probability independent in the joint rule.
    samples = torch.quasirandom.SobolEngine(4, scramble=True, seed=149)
    u = samples.draw(count // 2, dtype=torch.float32)

    def radial(azimuth, radius):
        phi = azimuth * math.tau
        return torch.stack((phi.cos(), phi.sin()), dim=1) * radius[:, None]

    source = radial(u[:, 0], u[:, 1].sqrt())
    footprint = radial(u[:, 2], (-2 * u[:, 3].clamp_min(0.016).log()).sqrt())
    joint = torch.cat((source, footprint), dim=1)
    return torch.cat((joint, -joint), dim=0)


def _brute(vertices, faces, x, tangent, samples, inv, epsilon):
    """Reference with bounded temporary storage. One unit is one scene radius."""
    total = x.new_zeros(len(x), 2)
    a, b, c = vertices[faces].unbind(dim=1)
    t1, t2 = b - a, c - a
    normal = torch.linalg.cross(t1, t2)
    enough = torch.finfo(x.dtype).eps
    for s in samples:
        p = x + tangent[:, 0] * s[2] + tangent[:, 1] * s[3]
        # Parameterize z so that a finite source lies at t = 1/inv.
        axis = torch.stack((s[0], s[1], -s.new_ones(())))
        direction = axis - p * inv
        for j in range(0, len(x), 256):
            ids = slice(j, j + 256)
            d = direction[ids]
            best = p[ids, 2].new_zeros(len(d))
            for start in range(0, len(a), 1024):
                f = slice(start, start + 1024)
                q = p[ids, None] - a[f]
                det = -(d @ normal[f].T)
                parallel = det.abs() <= enough * normal[f].norm(dim=1)
                denom = det.masked_fill(parallel, 1.0)
                cross = torch.linalg.cross(q, d[:, None], dim=-1)
                u = (cross * t2[f]).sum(-1) / denom
                v = -(cross * t1[f]).sum(-1) / denom
                t = (q * normal[f]).sum(-1) / denom
                inside = (u >= -2e-6) & (v >= -2e-6) & (u + v <= 1.000002)
                dep = -d[:, 2, None] * t
                ok = inside & ~parallel & (t * inv < 1) & (dep > epsilon)
                best = torch.maximum(best, dep.masked_fill(~ok, 0).amax(1))
            total[ids, 0] += best > 0
            total[ids, 1] += best
    return total


@lru_cache(maxsize=32)
def _module(device):
    import cupy

    with cupy.cuda.Device(device):
        cu = Path(__file__).with_name("emitter.cu")
        m = cupy.RawModule(code=cu.read_text("utf8"), options=("--std=c++17",))
        return m.get_function("bins"), m.get_function("rays")


def _cuda(vertices, faces, x, tangent, samples, inv, epsilon):
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError(
            "Install CuPy for your CUDA version to enable triangle ray visibility"
        ) from exc

    # All allocations stay with the PyTorch allocator. Run on its current
    # stream, including the two count operations around the prefix sum.
    n, nf = len(x), len(faces)
    g = 320
    total = x.new_zeros(n, 2)
    with (
        cp.cuda.Device(x.device.index),
        cp.cuda.ExternalStream(torch.cuda.current_stream(x.device).cuda_stream),
    ):
        bins, rays = _module(x.device.index)
        view = cp.from_dlpack
        i, f = cp.int32, cp.float32
        faces = faces.int().contiguous()
        for batch in samples.split(12):
            m = len(batch)
            angles = batch[:, :2].contiguous()
            offset = batch[:, 2:].contiguous()
            equations = x.new_empty((nf * m, 3, 4))
            count = faces.new_zeros(g * g * m + 1)
            scale = f(0.48 * g)
            args = (
                view(vertices),
                view(faces),
                view(angles),
                i(nf),
                i(g),
                f(inv),
                scale,
                view(equations),
                view(count),
            )
            grid = ((nf + 127) // 128, m)
            bins(grid, (128,), args + (view(count), view(count), i(0)))
            # count is bounded by the number of faces per bin. The sum
            # over all bins can be much larger, even in a tiny scene.
            starts64 = torch.cumsum(count, dim=0, dtype=torch.int64) - count
            size = int(starts64[-1])
            if not 0 <= size <= 120_000_000:
                raise ValueError("triangle bin storage exceeds the ray budget")
            starts = starts64.int()
            indices = faces.new_empty(max(size, 1))
            count.zero_()
            bins(grid, (128,), args + (view(starts), view(indices), i(1)))
            if not torch.equal(starts[1:] - starts[:-1], count[:-1]):
                raise RuntimeError("inconsistent face bin counts")
            result = x.new_empty(m, n, 2)
            rays(
                ((n + 127) // 128, m),
                (128,),
                (
                    view(x),
                    view(tangent),
                    view(angles),
                    view(offset),
                    i(n),
                    i(g),
                    f(inv),
                    scale,
                    f(epsilon),
                    view(equations),
                    view(starts),
                    view(indices),
                    view(result),
                ),
            )
            total += result.sum(0)
    return total


@dataclass(frozen=True)
class DiskVisibility:
    """Optional opaque shadow integrator for `Scene.cast`.

    `tangents` stores two one-standard-deviation tangent vectors per
    receiving site, shape (N, 2, 3), in the same units as the mesh.
    Omit to test point receivers. With one sample only the central ray
    is used. A point light still illuminates a finite receiver footprint.
    Use `backend="torch"` to force the small-scene ray reference.
    """

    samples: int = 32
    tangents: torch.Tensor | None = None
    backend: str = "auto"
    epsilon: float = 6e-5

    def __post_init__(self):
        m = self.samples
        if type(m) is not int or m < 1 or m > 512 or (m != 1 and m % 2):
            raise ValueError("provide one ray or an even count up to 512")
        if self.backend not in ("auto", "torch", "cuda"):
            raise ValueError("expected auto, torch, or cuda")
        if not math.isfinite(self.epsilon) or self.epsilon < 0:
            raise ValueError("invalid relative depth tolerance")

    @torch.no_grad()
    def coverage(self, projection, vertices, faces, positions, spread=0.0):
        """Blocked area fraction and its first blocker-depth moment."""
        if not math.isfinite(spread) or spread < 0:
            raise ValueError("invalid emitter width")
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or positions.ndim != 2
            or positions.shape[1] != 3
        ):
            raise ValueError("expected (N,3) vertex and position arrays")
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or faces.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected (F,3) integer faces")
        a, b = projection.origin, projection.frame
        if a.shape != (3,) or b.shape != (3, 3):
            raise ValueError("invalid light frame")
        tangents = self.tangents
        n = len(positions)
        if tangents is None:
            tangents = positions.new_zeros(n, 2, 3)
        if tangents.shape != (n, 2, 3):
            raise ValueError("expected two receiver tangents per site")
        fields = (vertices, positions, a, b, tangents)
        if any(t.device != positions.device for t in (*fields, faces)):
            raise ValueError("all shadow data must share a device")
        if any(t.dtype != positions.dtype for t in fields) or positions.dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise ValueError("expected a single floating-point precision")
        if len(faces) > 10_000_000 or len(vertices) > 10_000_000 or n > 10_000_000:
            raise ValueError("ray problem exceeds index bounds")
        if ((faces < 0) | (faces >= len(vertices))).any():
            raise ValueError("invalid triangle index")
        radius = projection.radius
        inv = 0.0 if projection.distance is None else radius / projection.distance
        v = (((vertices - a) / radius) @ b.T).contiguous()
        x = (((positions - a) / radius) @ b.T).contiguous()
        axis = ((tangents / radius) @ b.T).contiguous()
        if not all(torch.isfinite(t).all() for t in (x, v, axis)):
            raise ValueError("nonfinite projected geometry")
        if inv:
            lower = x[:, 2] - 3.0 * axis[:, :, 2].norm(dim=1)
            if (1 + inv * v[:, 2] < 1e-6).any() or (1 + inv * lower < 1e-6).any():
                raise ValueError("geometry crosses the emitter plane")
        if not n or not len(faces):
            return positions.new_zeros(n), positions.new_zeros(n)
        count = 1 if spread == 0 and self.tangents is None else self.samples
        samples = _pairs(count).to(x) * x.new_tensor([spread, spread, 1.0, 1.0])
        use_cuda = self.backend == "cuda" or (x.is_cuda and self.backend == "auto")
        if use_cuda and (not x.is_cuda or x.dtype != torch.float32):
            raise ValueError("the CUDA visibility kernel requires CUDA float32")
        trace = _cuda if use_cuda else _brute
        result = trace(v, faces, x, axis, samples, inv, self.epsilon)
        return result[:, 0] / count, result[:, 1] * (radius / count)
