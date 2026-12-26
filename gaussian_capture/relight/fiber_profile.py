# SPDX-License-Identifier: MIT
"""Sub-footprint variation of a reciprocal dielectric fiber.

A normalized material coordinate is attached to each measured Gaussian.
Opacity, pigment and the fitted tangent stay shared across its cross section.
Only the interface reflectance and relative population of tilted facets vary.
"""

from __future__ import annotations

import math

import torch

from .filament import filament
from .shading import along, gather

# Band boundaries in standard deviations of the unfiltered carrier.
EDGES = (-1.4, -0.83, -0.43, -0.15, 0.15, 0.43, 0.83, 1.4)
BANDS = len(EDGES) + 1


def balanced_kernel(si, so, vl, alpha, f0, spread):
    """Grazing, symmetric, positive tilt, negative tilt and body responses.

    Divide each by the incident projected area to recover reciprocity.
    At fixed projected cosines the symmetric interface has axial offsets
    +/-d, within-cone variance v and total variance v+d². Giving each
    directed cohort variance v+d² prevents narrow, flashing glints.
    Mixing a fraction p of either cohort with the symmetric population
    adds p(1-p)d² of between-center variance before angular clipping.
    """
    reflection, body = filament(si, so, vl, alpha, f0, spread)
    ci = (1.0 - si.square()).clamp_min(1e-8).sqrt()
    co = (1.0 - so.square()).clamp_min(1e-8).sqrt()
    g = (1.0 - torch.maximum(ci, co)).pow(5)
    cone = reflection / (f0 + (1.0 - f0) * g)
    shift = 0.06 * (ci * co).sqrt()
    variance = (alpha.square() + 0.25 * spread.square()).clamp_min(
        1e-6
    ) + shift.square()
    azimuth = ((vl - si * so) / (ci * co)).clamp(-1.0, 1.0)
    axis = 0.25 * (0.5 * (1.0 + azimuth)).clamp_min(1e-12).sqrt()
    envelope = axis * ci * (1.0 - g) / (2.0 * math.pi * variance).sqrt()
    u = si + so
    pos = envelope * torch.exp(-0.5 * (u - shift).square() / variance)
    neg = envelope * torch.exp(-0.5 * (u + shift).square() / variance)
    return cone * g, cone * (1.0 - g), pos, neg, body / (1.0 - f0).square()


def illumination(axis, view, roughness, f0, dye, rays, visibility):
    """Evaluate each angular basis once per carrier in linear light.

    Supply unit axis and view vectors, positive roughness, 0 < f0 < 1,
    and the same incidence and visibility used by the original coating.
    Reversing the axis swaps the two directed responses.
    """
    si = along(rays.toward, axis).clamp(-1.0, 1.0)
    so = (axis * view).sum(-1, True).clamp(-1.0, 1.0)
    basis = balanced_kernel(
        si,
        so,
        along(rays.toward, view),
        roughness[:, None].square(),
        f0[:, None],
        rays.spread,
    )
    grazing, sym, pos, neg, body = (gather(b * visibility, rays.power) for b in basis)
    return grazing, sym, pos, neg, body * dye


def band_light(basis, reflectance, polarity):
    """Linear RGB per band for absolute reflectance and signed tilted share.

    Bound the magnitude of the tilted share by the available non-grazing
    reflectance. The body retains the light transmitted at both interfaces.
    For a flat profile with zero polarity this reproduces filament().
    """
    if (
        len(basis) != 5
        or reflectance.ndim != 2
        or reflectance.shape[1] != BANDS
        or polarity.shape != reflectance.shape
        or any(b.shape != (len(reflectance), 3) for b in basis)
    ):
        raise ValueError("Expected five RGB terms and two material profiles per site")
    grazing, sym, pos, neg, body = (b[:, None] for b in basis)
    f = reflectance[..., None].clamp(0.0, 1.0)
    h = polarity[..., None].clamp(-f, f)
    return (
        grazing
        + (f - h.abs()) * sym
        + h.relu() * pos
        + (-h).relu() * neg
        + (1.0 - f).square() * body
    )


def projection(cross, view, depth, k, xy, conic, width):
    """Return the gradient of the conditional mean and inverse standard deviation.

    For a unit vector n in standardized Gaussian space, pass R diag(s) n
    in world units as cross. Its projected image r is the covariance
    between the material coordinate and camera position. Given the conic
    Q (inverse projected covariance, including the pixel filter) the
    conditional distribution at offset d has mean dᵀQ r and variance
    1 − rᵀQ r. Width is an additional intrinsic blur in material units.
    """
    n = len(cross)
    if (
        cross.shape != (n, 3)
        or depth.shape != (n,)
        or xy.shape != (n, 2)
        or conic.shape != (n, 3)
        or width.shape != (n,)
        or view.shape != (4, 4)
        or k.shape != (3, 3)
    ):
        raise ValueError("Incompatible fiber projection inputs")
    # Clipped carriers can have undefined raster attributes. They own no rays.
    v = cross @ view[:3, :3].T
    r = (v[:, :2] * k.diagonal()[:2] - (xy - k[:2, 2]) * v[:, 2:]) / depth[
        :, None
    ].clamp_min(1e-7)
    a, b, c = conic.unbind(1)
    u, w = r.unbind(1)
    slope = torch.stack((a * u + b * w, b * u + c * w), 1)
    variance = (1.0 - (slope * r).sum(1)).clamp(0.0, 1.0) + width.square()
    return slope, variance.rsqrt()


def occupancy(mu, inverse):
    """Conditional probability in each material band, including both tails."""
    cuts = mu.new_tensor(EDGES)
    cdf = torch.special.ndtr((cuts - mu[..., None]) * inverse[..., None])
    return torch.cat(
        (cdf[..., :1], cdf[..., 1:] - cdf[..., :-1], 1.0 - cdf[..., -1:]), dim=-1
    )
