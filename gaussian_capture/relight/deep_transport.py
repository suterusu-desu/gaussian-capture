# SPDX-License-Identifier: MIT
"""Opt-in conservative filtering of a light-space medium, independent of camera alpha."""

from __future__ import annotations

import math
from functools import wraps

import torch

from gaussian_capture.geometry import quat_to_rotmat


def footprint_fraction(x, rotation, scales, view, intrinsics, *, variance=0.09):
    """Support lost to a normalized 2D Gaussian low pass, in projected pixels.

    If adding variance * I to C, preserve the integral by multiplying peak
    opacity by sqrt(det(C) / det(C + variance * I)). The cross product of
    the two rows of the projected root computes det(C) without subtracting
    large near-equal products. Use only on a light-space medium draw with
    the same variance already applied by the rasterizer.
    """
    if not math.isfinite(variance) or variance < 0:
        raise ValueError("Expected a finite nonnegative footprint variance")
    if (
        x.shape != scales.shape
        or x.shape != (len(x), 3)
        or rotation.shape != (len(x), 4)
    ):
        raise ValueError("Expected positions, rotations and radii for the same sites")
    if view.shape != (4, 4) or intrinsics.shape != (3, 3):
        raise ValueError("Expected a single pinhole camera")
    if variance == 0:
        return x.new_ones(len(x))
    R = view[:3, :3]
    local = x @ R.T + view[:3, 3]
    depth = local[:, 2:3].clamp_min(1.0e-8)
    uv = local[:, :2] / depth
    jac = (R[:2] - uv[:, :, None] * R[2]) * (intrinsics.diagonal()[:2] / depth)[
        :, :, None
    ]
    basis = (jac @ quat_to_rotmat(rotation)) * scales[:, None, :]
    det = torch.linalg.cross(basis[:, 0, :], basis[:, 1, :]).square().sum(1)
    trace = basis.square().sum((1, 2))
    return (det / (det + variance * (trace + variance))).clamp(0.0, 1.0).sqrt()


def conserving_draw(draw, *, variance=0.09):
    """Wrap only a medium rasterizer. Do not replace the foreground draw."""

    @wraps(draw)
    def filtered(x, rotation, scales, opacity, values, view, intrinsics, size):
        if opacity.shape != (len(x),):
            raise ValueError("Expected one scalar peak opacity per Gaussian")
        fraction = footprint_fraction(
            x, rotation, scales, view, intrinsics, variance=variance
        )
        return draw(
            x, rotation, scales, opacity * fraction, values, view, intrinsics, size
        )

    return filtered


def optical_transmission(projection, texture, xyz, lift=0.0, *, floor=1.0e-7):
    """Piecewise constant extinction in depth, linear coverage between rays.

    A ray segment attenuates by exp(-integral sigma ds). Interpolate the
    optical depth *on each of the four rays* before bilinear interpolation
    across neighbouring rays. Averaging their logarithms would mix opaque
    and transparent paths incorrectly. A small regularizer permits exact
    zero endpoints without a logarithm singularity. A transparent segment
    remains transparent. Opaque geometry uses a separate test.
    """
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("Expected a finite positive transmission regularizer")
    size = projection.size
    if texture.ndim != 3 or texture.shape[:2] != (size, size) or texture.shape[2] < 3:
        raise ValueError("Expected light-space deep map with at least two depth slices")
    uv, z = projection.project(xyz)
    planes = texture.shape[2]
    plane = ((z - lift) / projection.radius + 1.0) * (0.5 * (planes - 2)) + 0.5
    plane = plane.clamp(0.0, planes - 1.0)
    layer = plane.long().clamp_max(planes - 2)
    t = (plane - layer)[:, None]
    uv = uv.clamp(0.0, size - 1.0)
    p = uv.long().clamp_max(size - 2)
    a, b = p.unbind(1)
    u, v = (uv - p).unbind(1)
    pixel = a + b * size
    index = torch.stack([pixel, pixel + 1, pixel + size, pixel + size + 1], 1)
    offset = index * planes + layer[:, None]
    data = texture.reshape(-1)
    begin = data[offset]
    end = data[offset + 1]
    # Equivalent to exp(lerp(log(begin+floor),log(end+floor),t))-floor.
    # This form is exact at t=0 and on a constant interval.
    weight = torch.expm1(t * ((end + floor) / (begin + floor)).log())
    value = begin + (begin + floor) * weight
    value = torch.where(t >= 1.0, end, value)
    value = value.clamp(torch.minimum(begin, end), torch.maximum(begin, end))
    x0, x1, x2, x3 = value.unbind(1)
    return torch.lerp(torch.lerp(x0, x1, u), torch.lerp(x2, x3, u), v)
