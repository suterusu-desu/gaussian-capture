# SPDX-License-Identifier: MIT
"""Constrained inverse optics for a measured, registered fiber volume.

Two scalars per band describe the interface. The fit uses only linear
luminance. It cannot paint colors, translate a carrier or change opacity.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .fiber_profile import BANDS, occupancy
from .filament import filament
from .shading import along, gather

# Natural scale of a dielectric response step. The variables in the solver
# are dimensionless changes in units of STEP.
STEP = 0.012
F_MIN = 0.00033
F_MAX = 0.09697


def luma(rgb):
    return rgb @ rgb.new_tensor([0.2126, 0.7152, 0.0722])


def plate_features(photo):
    """Structure estimates and a local, contrast-normalized matching vector."""
    source = 255.0 * luma(photo)

    def blur(image, sigma):
        x = source.new_tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        v = (-0.5 * (x / sigma).square()).softmax(0)
        kernel = v[None, :] * v[:, None]
        return F.conv2d(
            F.pad(image[None, None], (2,) * 4, mode="reflect"), kernel[None, None]
        )[0, 0]

    kernel = source.new_tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]]) / 32
    stack = torch.stack((kernel, kernel.T))[:, None]
    gx, gy = F.conv2d(
        F.pad(blur(source, 0.62)[None, None], (1,) * 4, mode="reflect"), stack
    )[0]
    energy = gx.square() + gy.square()
    a, b, c = (blur(x, 1.05) for x in (gx.square(), gx * gy, gy.square()))
    anisotropy = ((a - c).square() + 4.0 * b.square()).sqrt() / (a + c + 0.8)
    quality = (0.15 + 0.85 * anisotropy) * energy / (energy + 2.0)
    high = source - blur(source, 0.9)
    descriptor = (
        torch.stack((gx, gy, high), -1)
        / (energy + high.square() + 0.72).sqrt()[..., None]
    )
    return torch.stack((gx, gy), -1), quality, descriptor


def chart_coordinates(moment, tangent, scales, *, physical_width):
    """Dominant direction of observed change in standardized carrier space.

    The tangent is expressed in the local *physical* principal-axis frame.
    Attenuate along-strand votes, retaining a nonzero response for actual
    transverse kinks. Convert the supplied spatial smoothing width into
    units of the recovered coordinate.
    """
    if (
        not math.isfinite(physical_width)
        or physical_width <= 0.0
        or moment.shape != (len(tangent), 3, 3)
        or scales.shape != (len(tangent), 3)
        or tangent.shape != scales.shape
        or not torch.isfinite(moment).all()
        or not torch.isfinite(tangent).all()
        or not torch.isfinite(scales).all()
        or (tangent.norm(dim=1) < 1.0e-8).any()
        or (scales <= 0).any()
    ):
        raise ValueError("Invalid carrier axes or width")
    t = F.normalize(tangent / scales, dim=1)
    eye = torch.eye(3, dtype=t.dtype, device=t.device)
    plane = eye - 0.8 * t[:, :, None] * t[:, None]
    # This one-time decomposition transfers only nine floats per carrier.
    # Some GPU eigensolvers allocate enormous scratch even for 3x3 batches.
    covariance = (plane @ moment @ plane).cpu()
    eigenvalues, axes = torch.linalg.eigh(covariance)
    normal = axes[..., 2].to(t)
    eigenvalues = eigenvalues.to(t)
    coherence = (eigenvalues[:, 2] - eigenvalues[:, 1]) / eigenvalues[:, 2].clamp_min(
        1e-7
    )
    width = (physical_width * (normal / scales).norm(dim=1)).clamp(0.065, 0.72)
    return normal, width, coherence.clamp(0, 1)


def depth_confidence(
    xy,
    center,
    deviation,
    depth,
    row,
    view,
    k,
    descriptor,
    neighbors,
    *,
    units_per_mm=1.0,
):
    """Downweight assignments far from a ridge's multiview parallax depth.

    This regularizes the fit only. No coordinates are displaced. The prior
    spans the calibrated contributing depths, independently for each ray.
    Lengths default to millimeters. Set units_per_mm for other unit systems.
    """
    if not math.isfinite(units_per_mm) or units_per_mm <= 0:
        raise ValueError("Expected a positive length scale")
    if len(neighbors) < 2 or not len(xy):
        return torch.ones_like(depth)
    source = descriptor[xy[:, 1], xy[:, 0]]
    base = F.pad(xy.to(k) + 0.5, (0, 1), value=1.0) @ torch.linalg.inv(k).T
    radius = deviation.clamp_min(3.0 * units_per_mm)
    step = center.new_tensor([-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    distance = center[:, None] + radius[:, None] * step
    score = torch.zeros_like(distance)
    inverse = torch.linalg.inv(view)
    for other, lens, features in neighbors:
        matrix = lens @ (other @ inverse)[:3]
        positions = (base @ matrix[:, :3].T)[:, None] * distance[..., None] + matrix[
            :, 3
        ]
        uv = positions[..., :2] / positions[..., 2:].clamp_min(1e-6)
        h, w = features.shape[:2]
        grid = uv * uv.new_tensor([2.0 / w, 2.0 / h]) - 1.0
        other_values = F.grid_sample(
            features.permute(2, 0, 1)[None], grid[None], align_corners=False
        )
        score += (source.T[..., None] * other_values[0]).sum(0)
    votes = torch.softmax(14.0 * score / len(neighbors) - 0.16 * step.square(), 1)
    mean = (votes * distance).sum(1)
    variance = (votes * (distance - mean[:, None]).square()).sum(1)
    confidence = 0.25 + 0.75 / (
        1.0
        + 0.8
        * (depth - mean[row]).square()
        / ((2.0 * units_per_mm) ** 2 + 0.06 * radius.square() + variance)[row]
    )
    return torch.where(source.square().sum(1)[row] >= 0.05, confidence, 1.0)


def linear_response(axis, view, channels, rays, visibility):
    """Estimate reflectance and signed tilt propensity at the symmetric fit.

    During fitting use the odd component of the original two cones. Their
    normalized difference is tanh((sin_i+sin_o) d / variance). Deployment
    preserves the second central moment of the ensemble by broadening the
    directed population. This prevents a hard lamp resolving a fitted sign
    as an unrealistically sharp single cone.
    """
    si = along(rays.toward, axis).clamp(-1.0, 1.0)
    so = (view * axis).sum(-1, True).clamp(-1.0, 1.0)
    f = channels.specular[:, None]
    alpha = channels.roughness[:, None].square()
    reflection, transmission = filament(
        si, so, along(rays.toward, view), alpha, f, rays.spread
    )
    body = luma(channels.albedo * gather(transmission * visibility, rays.power))
    center = luma(gather(reflection * visibility, rays.power)) + body
    ci, co = ((1.0 - s.square()).clamp_min(1e-8).sqrt() for s in (si, so))
    g = (1.0 - torch.maximum(ci, co)).pow(5)
    variance = (alpha.square() + 0.25 * rays.spread.square()).clamp_min(1e-6)
    odd = ((si + so) * 0.06 * (ci * co).sqrt() / variance).tanh()
    response = visibility * reflection * ((1.0 - g) / (f + (1.0 - f) * g))
    t = 1.0 - channels.specular
    df = luma(gather(response, rays.power)) - 2.0 * body / t
    tilt = luma(gather(response * odd, rays.power))
    return center, STEP * torch.stack((df, tilt), 1), STEP**2 * body / t.square()


def constrain(g, h, f):
    """Maximum of a concave two-variable quadratic over the dielectric wedge.

    Shift F by x and let y be the signed tilted population. Check the
    conditional optimum with F clamped and both sloping edges y=±(F+x).
    This also checks all corners, without an iterative constrained solve.
    """
    a, b, c = h.unbind(-1)
    p, q = g.unbind(-1)
    low, high = F_MIN / STEP - f, F_MAX / STEP - f
    x = ((p * c - q * b) / (a * c - b * b).clamp_min(1e-30)).clamp(low, high)
    y = ((q - b * x) / c).clamp(-x - f, x + f)

    def score(u, v):
        return p * u + q * v - 0.5 * ((a * u + 2.0 * b * v) * u + c * v * v)

    best = score(x, y)
    for sign in (-1.0, 1.0):
        u = (
            (p + sign * q - (c + sign * b) * f)
            / (a + c + 2 * sign * b).clamp_min(1e-20)
        ).clamp(low, high)
        v = sign * (u + f)
        trial = score(u, v)
        x = torch.where(trial > best, u, x)
        y = torch.where(trial > best, v, y)
        best = torch.maximum(trial, best)
    return torch.stack((x, y), -1)


def normal_equations(state, response, support, shape, target, contrast):
    """Accumulate two-by-two curvature blocks and one gradient per band.

    For row sensitivity S=sum_i area_i ||u_i||, Cauchy-Schwarz bounds
    the squared linearized change by sum_i area_i S (u_i·x_i)^2 / ||u_i||.
    This accounts for heavy overlap without storing the dense ray Hessian.
    A robust local mean separates fine structure from slowly varying bias.
    """
    row, col, area, probability, parallax_weight, xy = support
    base, slope, quadratic = response
    h, w = shape
    z = state
    bands = (
        base[:, None]
        + (slope[:, None, :] * z).sum(-1)
        + quadratic[:, None] * z[..., 0].square()
    )
    sensitivity = (slope.square().sum(-1) + 1e-8).sqrt()
    light = (probability * bands[col]).sum(-1)
    v = target.new_zeros(len(target), 3)
    values = torch.stack((light, torch.ones_like(light), sensitivity[col]), -1)
    v.index_add_(0, row, values * area[:, None])
    current, total, strength = v.unbind(-1)
    error = total * target - current
    den = 0.0013 + 0.5 * (current + target)
    weight = (den * (1.0 + error.square() / (0.0035 * den)).sqrt()).reciprocal()
    patch = weight.new_zeros(h, w, 2)
    patch[xy[:, 1], xy[:, 0]] = torch.stack((weight * error, weight), 1)
    sums = F.avg_pool2d(patch.permute(2, 0, 1), 5, 1, 2, divisor_override=1)
    local, mass = sums[:, xy[:, 1], xy[:, 0]]
    error -= contrast * torch.where(mass > 10.0, local / mass.clamp_min(1e-7), 0.0)
    amount = area * parallax_weight * weight[row]
    moments = z.new_zeros(z.shape)
    factors = torch.stack((amount * error[row], amount * strength[row]), 1)
    moments.index_add_(0, col, probability[..., None] * factors[:, None])
    gx = moments[..., 0:1] * slope[:, None]
    u, v = slope.unbind(1)
    shape_terms = torch.stack((u * u, u * v, v * v), 1) / sensitivity[:, None]
    return gx, moments[..., 1:2] * shape_terms[:, None]


class ProfileSolver:
    """Keep registered carriers fixed, fit full-view blocks then ordered subsets."""

    def __init__(self, f0, width, coherence, coverage, share):
        if (
            f0.ndim != 1
            or not len(f0)
            or any(
                v.shape != f0.shape or not torch.isfinite(v).all()
                for v in (f0, width, coherence, coverage, share)
            )
            or ((f0 <= 0) | (f0 >= 1) | (width <= 0) | (coverage < 0)).any()
        ):
            raise ValueError("Invalid profile statistics")
        self.f = f0[:, None] / STEP
        self.probability = occupancy(
            torch.zeros_like(width), (1.0 + width.square()).rsqrt()
        )
        self.trust = (share / 0.82).clamp(0, 1) * (coverage / 12.0).clamp(0, 1)
        self.quality = coherence.clamp(0.0, 1.0).sqrt() * (coverage / 3.0).clamp(0, 1)
        self.z = f0.new_zeros(len(f0), BANDS, 2)
        self.gradient = torch.zeros_like(self.z)
        self.curvature = f0.new_zeros(len(f0), BANDS, 3)
        self.full = None
        self.mean = None
        self.velocity = torch.zeros_like(self.z)

    def accumulate(
        self, response, support, shape, target, importance, *, contrast=0.79
    ):
        g, h = normal_equations(self.z, response, support, shape, target, contrast)
        self.gradient.add_(g, alpha=importance)
        self.curvature.add_(h, alpha=importance)

    def advance(self, *, sweep=None, fraction=None, progress=0.0):
        global_step = sweep is not None
        if global_step:
            if sweep not in (0, 1):
                raise ValueError("Expected one of the two full calibration sweeps")
            self.full = self.curvature.clone()
            flux = self.full[..., 0] + self.full[..., 2]
            seen = flux.sum(1)
            if not (seen > 1e-6).any():
                raise ValueError("Insufficient measured reflection")
            self.median = seen[seen > 1e-6].median()
            metric = self.full * (0.10 if sweep == 0 else 0.15)
            prior = 0.012 * flux + 0.022 * self.median * self.probability + 1e-10
        else:
            if (
                self.full is None
                or fraction is None
                or not 0 < fraction <= 1
                or not 0 <= progress <= 1
            ):
                raise ValueError("Invalid calibration subset")
            reference = fraction * self.full
            flux = reference[..., 0] + reference[..., 2]
            metric = (0.68 * reference + 0.32 * self.curvature) * (
                0.36 + 0.18 * progress
            )
            prior = (
                0.0015 * flux
                + 0.0035 * self.median * self.probability * fraction
                + 1e-12
            )
        a, b, c = metric.unbind(-1)
        p, q = self.z.unbind(-1)
        gradient = self.gradient + torch.stack((a * p + b * q, b * p + c * q), -1)
        a.add_(prior)
        c.add_(
            prior
            * ((0.15 if global_step else 0.25) + 0.25 * (1.0 - self.quality[:, None]))
        )
        proposal = constrain(gradient, metric, self.f)
        change = (proposal - self.z) * self.trust[:, None, None]
        if global_step:
            self.z.add_(change)
            self.mean = self.z.clone()
        else:
            self.velocity.mul_(0.52).add_(change, alpha=0.77)
            step = (0.98 - 0.78 * progress**2) * self.velocity
            self.z.add_(torch.where((flux > 1e-12)[..., None], step, 0.0))
            self.z[..., 0].clamp_(F_MIN / STEP - self.f, F_MAX / STEP - self.f)
            limit = self.f + self.z[..., 0]
            self.z[..., 1].clamp_(-limit, limit)
            self.mean.lerp_(self.z, 0.37)
        self.gradient.zero_()
        self.curvature.zero_()

    def material(self):
        if self.mean is None:
            raise ValueError("Calibrate before exporting a material")
        f = ((self.mean[..., 0] + self.f) * STEP).clamp(F_MIN, F_MAX)
        p = (self.mean[..., 1] * STEP).clamp(-f, f)
        # A box projection can move a dormant site at the upper F0 bound.
        # Require actual measured support before replacing its material.
        measured = (self.full[..., 0] + self.full[..., 2]).sum(1) > 1e-12
        supported = measured & (self.trust > 0) & (self.mean != 0).any((1, 2))
        return f, p, supported
