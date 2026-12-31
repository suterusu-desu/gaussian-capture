# SPDX-License-Identifier: MIT
"""Bound excess optical depth using two backing observations.

For alpha-composited primitives, optical depths add along a ray, irrespective
of depth order. Consequently a front disc is not the only possible cause of
saturation. The same upper bound must hold for the entire stack. Compute
a soft constraint at projected primitive centres using *unoccluded and
occluded* primitives. Only act on repeated, high-confidence contradictions.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .carve import below_cut


def _patch(x, pool=F.avg_pool2d):
    return pool(x[None, None], 3, 1, 1)[0, 0]


def coverage_bound(coverage, trust, cut=None):
    """Upper envelope allowing a one-pixel registration margin and map noise."""
    peak = _patch(coverage, F.max_pool2d)
    allowance = 0.036 + (1 - trust) * 0.31
    upper = torch.lerp(_patch(coverage), peak, 0.36) + allowance
    if cut is not None:
        upper = torch.maximum(upper, _patch(cut.float()) * 0.96)
    return upper.clamp(0, 1)


def optical_gap(alpha, bound):
    """Positive log ratio of optical depths with a small uncertainty floor."""

    def tau(x):
        return -torch.log1p(-x.clamp(0, 1 - 4.0e-5))

    return torch.log((tau(alpha) + 0.07) / (tau(bound) + 0.07)).clamp(0, 4)


def _ramp(x):
    u = x.clamp(0.0, 1.0)
    return u.square() * (3 - 2 * u)


@dataclass
class RayEvidence:
    count: torch.Tensor
    low: torch.Tensor
    excess: torch.Tensor
    power: torch.Tensor
    weak: torch.Tensor
    near: torch.Tensor
    clear: torch.Tensor
    observations: torch.Tensor

    @classmethod
    def zeros(cls, ref):
        return cls(*(torch.zeros_like(ref) for _ in range(8)))

    def observe(self, valid, shown, upper):
        delta = optical_gap(shown, upper)
        weight = valid * ((0.89 - upper) * 3).clamp(0, 1)
        low = weight * (upper < 0.38)
        self.count += weight
        self.low += low
        self.excess += weight * delta
        self.power += weight * delta.square()
        self.weak += low * delta
        self.near += weight * (shown - upper > 0.33)
        self.clear += weight * (upper < 0.19)
        self.observations += valid

    def attenuation(self, scale):
        """Return a factor in [0,1], with small-sample shrinkage for rare views."""
        mean = self.excess / (self.count + 1.5)
        rms = (self.power / (self.count + 2)).sqrt()
        weak = self.weak / (self.low + 1.5)
        excess = torch.maximum(torch.lerp(mean, rms, 0.43), 0.78 * weak)
        seen = self.observations.clamp_min(1)
        repeated = _ramp((self.near / seen - 0.05) / 0.065)
        repeated *= _ramp((self.clear / seen - 0.03) / 0.055)
        repeated *= (self.near >= 3) & (self.clear >= 2)
        axes = scale.sort(dim=1).values
        sheet = _ramp((axes[:, 1] / axes[:, 0].clamp_min(1.0e-9) - 1.35) / 2.4)
        trust = repeated * _ramp((excess - 0.46) / 0.9)
        return (-1.8 * excess * trust * (0.87 + 0.28 * sheet)).exp()


def opacity_limits(opacity, factor):
    """Correct the seed and limit re-growth, leaving low-risk samples free."""
    corrected = opacity * factor
    limit = corrected + 0.0035 + 0.0015 * (1 - factor) + 1.21 * factor.square()
    return corrected, limit.clamp(0.005, 0.99999), factor >= 0.018


@torch.no_grad()
def constrain(field, pair, cameras, intrinsics, target, bg, closed, rasterize, ignored=None):
    """A single preliminary multi-view sweep at fixed training calibration.

    `ignored(j)` marks pixels of a view that tell nothing about its rays.
    """
    x, _, scale, opacity = field[:4]
    hits = RayEvidence.zeros(opacity)
    for j in pair.indices:
        matte, confidence = pair.matte(j, target(j), bg)
        matte = matte[..., 0]
        height, width = matte.shape
        cut = None
        if not closed:
            cut = torch.as_tensor(
                below_cut((matte > 0.24).cpu().numpy(), jump=9), device=x.device
            )
        skip = None if ignored is None else ignored(j)
        if skip is not None:
            cut = skip if cut is None else cut | skip
        upper = coverage_bound(matte, confidence[..., 0], cut)
        _, alpha = rasterize(
            field, cameras[j], intrinsics[j], bg, res=(width, height), with_alpha=True
        )
        p = x @ cameras[j, :3, :3].T + cameras[j, :3, 3]
        uv = p @ intrinsics[j].T
        coords = uv[:, :2] / uv[:, 2:].clamp_min(1.0e-4)
        valid = (p[:, 2] > 0) & (coords[:, 0] >= 3) & (coords[:, 0] < width - 3)
        valid &= (coords[:, 1] >= 3) & (coords[:, 1] < height - 3)
        col, row = coords.long().unbind(1)
        col = col.clamp(0, width - 1)
        row = row.clamp(0, height - 1)
        shown = _patch(alpha[..., 0])[row, col]
        hits.observe(valid, shown, upper[row, col])
    return opacity_limits(opacity, hits.attenuation(scale))
