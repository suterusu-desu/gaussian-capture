# SPDX-License-Identifier: MIT
"""Finite pixel integration for depth discontinuities on one surface chart.

The center ray owns occlusion. A symmetric four-ray quadrature replaces
only the conditional radiance of the selected chart, on pixels where all
five rays see that same nearly opaque chart. The gate uses only geometry.
Use linear incident-light responses before adding a background or encoding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .surface_sampling import Sampling


def _ramp(x, low, high):
    t = ((x - low) / (high - low)).clamp(0, 1)
    return t.square() * (3 - 2 * t)


def _support(moments):
    """Depth spread in footprint units, plus loss of normal coherence."""
    mass = moments[..., 0].clamp_min(1e-7)
    front = moments[..., 1].clamp_min(1e-7)
    mean, square, radius = (moments[..., 2:5] / front[..., None]).unbind(-1)
    # Normalize by physical footprint, not a fixed length in scene units.
    safe = torch.where(radius > 0, radius, torch.ones_like(radius))
    spread = ((square - mean.square()).clamp_min(0) / safe).sqrt()
    coherence = moments[..., 5:8].norm(dim=-1) / mass
    depth = _ramp(spread, 1, 3) * _ramp(front / mass, 0.12, 0.50)
    step = torch.maximum(depth, 1 - _ramp(coherence, 0.90, 0.985))
    # A neighboring occlusion can span this pixel's sensor aperture.
    # Extend only the scalar gate. No color is filtered across pixels.
    step = step * _ramp(mass, 0.94, 0.9995)
    step = F.max_pool2d(step[None, None], 3, 1, 1)
    tent = step.new_tensor([0.25, 0.5, 0.25])
    kernel = (tent[:, None] * tent[None, :])[None, None]
    return F.conv2d(F.pad(step, (1, 1, 1, 1), mode="replicate"), kernel)[0, 0]


@dataclass(frozen=True)
class Aperture:
    """Optional supplement to an existing fixed-geometry Sampling plan.

    chart is a positive compact index in plan.charts.index. Populate the
    radiance of every required site. Shading is shared across all rays.
    """

    plan: Sampling
    chart: int

    def __post_init__(self):
        if type(self.chart) is not int or not 1 <= self.chart <= self.plan.charts.count:
            raise ValueError("expected a positive compact chart index")

    def required(self, visible):
        """Include sites visible only from an offset ray on this chart."""
        keep = self.plan.charts.index == self.chart
        keep[self.plan.required(visible)] = True
        return torch.where(keep)[0]

    def integrate(
        self,
        features,
        rasterize,
        x,
        normal,
        scales,
        view,
        intrinsics,
        *,
        channels=3,
        return_weight=False,
    ):
        """Return the center's premultiplied features and original alpha.

        rasterize(values, K) draws the SAME scene with the supplied intrinsics
        and black backing, returning H x W x C and H x W arrays. Use posed
        geometric normals and positive physical principal-axis scales. The
        extra four draws resolve just the selected radiance and its mass.
        """
        index = self.plan.charts.index
        if (
            x.shape != (len(index), 3)
            or normal.shape != x.shape
            or scales.shape != x.shape
            or view.shape != (4, 4)
            or intrinsics.shape != (3, 3)
            or not intrinsics.is_floating_point()
            or features.ndim != 2
            or len(features) != len(index)
            or not 1 <= channels <= features.shape[1]
        ):
            raise ValueError("incompatible aperture inputs")
        selected = (index == self.chart)[:, None]
        rgb = features[:, :channels]
        with torch.no_grad():
            origin = x.mean(0)
            depth = (x - origin) @ view[2, :3]
            radius = scales.amax(1).square()
            # Even a tiny transmittance tail can reach a distant back wall
            # of the same closed sheet. It must not dominate depth variance.
            # Keep the original mass and all normals for coverage/coherence.
            eye = -(view[:3, :3].T @ view[:3, 3])
            facing = (F.normalize(eye - x, dim=1) * normal).sum(1)
            front = _ramp(facing, -0.50, -0.08)
            terms = torch.stack(
                (
                    torch.ones_like(depth),
                    front,
                    front * depth,
                    front * depth.square(),
                    front * radius,
                ),
                1,
            )
            moments = torch.where(selected, torch.cat((terms, normal), 1), 0.0)

        # At a selected pixel all other charts retain their ordinary sum.
        # Append that exact sum as auxiliary data to the unshifted draw.
        others = torch.where(selected, 0.0, rgb)
        pack = torch.cat((features, others, moments.to(features)), 1)
        center, alpha = self.plan.integrate(
            pack, lambda f: rasterize(f, intrinsics), channels=channels
        )
        primary, rest, stats = center.split((features.shape[1], channels, 8), -1)
        mass = stats[..., 0]
        lowest = mass
        # Tensor product of two-point Gauss-Legendre on the unit pixel.
        half_step = 1.0 / math.sqrt(12.0)
        payload = torch.cat((torch.where(selected, rgb, 0.0), selected.to(rgb)), 1)
        estimate = torch.zeros_like(rest)
        for dx in (-half_step, half_step):
            for dy in (-half_step, half_step):
                k = intrinsics.clone()
                k[0, 2] += dx
                k[1, 2] += dy
                shot, _ = rasterize(payload, k)
                if shot.shape != (*mass.shape, channels + 1):
                    raise ValueError("unexpected offset raster shape")
                amount = shot[..., -1]
                lowest = torch.minimum(lowest, amount)
                estimate = estimate + shot[..., :-1] / amount.clamp_min(1e-7)[..., None]
        with torch.no_grad():
            gate = _support(stats) * _ramp(lowest, 0.995, 0.9995)
            gate = gate * (self.plan.dominant == self.chart)
        replacement = rest + estimate * (0.25 * mass[..., None])
        result = torch.lerp(primary[..., :channels], replacement, gate[..., None])
        values = torch.cat((result, primary[..., channels:]), -1)
        if return_weight:
            return values, alpha, gate
        return values, alpha
