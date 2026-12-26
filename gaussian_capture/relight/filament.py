# SPDX-License-Identifier: MIT
"""Reciprocal light transport for unoriented, pigmented dielectric fibres."""

import math

import torch


def _cone(u, variance, offset):
    # Sign of the optical axis is unobservable. Average the two tilt signs.
    inv = 0.5 / variance
    a = torch.exp(-inv * (u - offset).square())
    b = torch.exp(-inv * (u + offset).square())
    return 0.5 * (a + b) / (2 * math.pi * variance).sqrt()


def filament(sin_i, sin_o, cos_vl, alpha, f0, spread):
    """Return neutral reflection and pigmented scatter times projected area.

    Parameterize a direction by its axial projection u and azimuth phi.
    Sphere area is exactly du dphi. The longitudinal kernels integrate to
    at most one on [-1, 1]. The three azimuth kernels integrate to one on
    [0, 2 pi]. Axial spread is broadened by the lamp's projected variance.

    The first lobe reflects off the interface. The energy remaining after
    entry and exit is shared by body scatter, direct transmission between
    interfaces and a shifted internal reflection. This is a reduced model,
    with symmetric tilts because the sign of a measured line is arbitrary.
    All terms are reciprocal before multiplying by the incident cosine.
    """
    ci = (1 - sin_i.square()).clamp_min(1e-8).sqrt()
    co = (1 - sin_o.square()).clamp_min(1e-8).sqrt()
    azimuth = ((cos_vl - sin_i * sin_o) / (ci * co)).clamp(-1.0, 1.0)
    forward = 0.5 * (1.0 + azimuth)
    same = forward.clamp_min(1e-12).sqrt() * 0.25
    # Integral of cos(phi/2)^8 over a turn = 2 pi * 35/128.
    norm = 64.0 / (35 * math.pi)
    internal = norm * forward**4
    through = norm * (1 - forward) ** 4
    u = sin_i + sin_o
    var = (alpha.square() + 0.25 * spread.square()).clamp_min(1e-6)
    shift = 0.06 * (ci * co).sqrt()
    r = _cone(u, var, shift) * same
    trt = _cone(u, 2.25 * var, 2.0 * shift) * internal
    tt = _cone(u, 0.64 * var, 0.0) * through
    # Limit reflection by the smaller of the entrance and exit budgets.
    # The diffuse term integrates against the projected cylinder cosine
    # (integral pi^2). Its constant is different from Lambert's 1/pi.
    fi = f0 + (1 - f0) * (1 - ci) ** 5
    fo = f0 + (1 - f0) * (1 - co) ** 5
    body = 0.60 / math.pi**2 + 0.22 * trt + 0.18 * tt
    return ci * torch.minimum(fi, fo) * r, ci * (1 - fi) * (1 - fo) * body
