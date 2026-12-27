# SPDX-License-Identifier: MIT
"""Robust photometric stereo and variable projection of a rough dielectric.

All per-observation arrays here are (frame, sample[, RGB]). We integrate the
same finite-emitter GGX lobe and two dielectric transmissions as the forward
renderer. A normal is estimated without a shape prior so an honest check can
compare it with the supplied proxy. Coverage gates apply before any fusion.
"""

from __future__ import annotations

import numpy as np
import torch

from ..shading import ggx, half_vector, reflected, widened
from .lights import dot, luminance
from .surface import unit


def _stereo(light, normal, signal, base, *, steps=6):
    """Estimate rho*n, robust to low-side cast shadows and high-side glints."""
    n = normal
    amplitude = np.maximum(signal.max(0) * 0.8, 0.005)
    for step in range(steps):
        cosine = dot(n, light)
        w = base * np.clip((cosine - 0.015) / 0.16, 0, 1)
        if step:
            scale = 0.002 + 0.055 * amplitude
            r = (signal - cosine * amplitude) / scale
            w *= 1 / (1 + (r / max(1.75, 4 - step)) ** 2)
        matrix = np.einsum("tni,tnj->nij", light * w[..., None], light)
        rhs = np.einsum("tn,tni->ni", signal * w, light)
        fit = np.linalg.solve(matrix + np.eye(3) * 1.0e-7, rhs[:, :, None])[:, :, 0]
        amplitude = np.linalg.norm(fit, axis=1)
        n = unit(fit)
    eig = np.linalg.eigvalsh(matrix)
    rank = eig[:, 0] / np.maximum(eig[:, 2], 1e-6)
    neff = w.sum(0) ** 2 / np.maximum((w * w).sum(0), 1.0e-8)
    return n, amplitude, rank, neff


def _lobes(light, view, n, spread, roughness, f0):
    """Lobes for diffuse RGB plus an affine Fresnel fit about F0=0."""
    nl = torch.from_numpy(dot(light, n)).float()
    nv = torch.from_numpy(dot(view, n)).float()
    vl = torch.from_numpy(dot(light, view)).float()
    nh, vh, radius = half_vector(nl, nv, vl, torch.from_numpy(spread).float())
    lit, facing = nl.clamp(0, 1), nv.clamp(0.001, 1)
    edge = (1 - vh).clamp(0, 1) ** 5
    fresnel = torch.as_tensor(f0, dtype=torch.float32)
    for rough in roughness:
        alpha = torch.as_tensor(rough, dtype=torch.float32).square()
        specular = lit * ggx(lit, facing, nh, vh, widened(alpha, radius), 1.0)
        trans = (1.0 - reflected(lit, alpha, fresnel)) * (
            1.0 - reflected(facing, alpha, fresnel)
        )
        yield (
            (lit * trans / np.pi).numpy(),
            (specular * edge).numpy(),
            (specular * (1 - edge)).numpy(),
        )


def _project(rgb, weights, diffuse, intercept, slope):
    """Eliminate three diffuse coefficients before the scalar Fresnel fit.

    Only the component of the reflectance lobe orthogonal to diffuse can
    identify F0. Score its strength to distinguish a measured broad highlight
    from an unidentifiable surface with low residual.
    """
    dd = (weights * diffuse**2).sum(0).clip(1e-9)
    ratio = (weights * diffuse * slope).sum(0) / dd
    residual = slope - diffuse * ratio
    energy = (weights * residual**2).sum(0)
    measured = rgb - intercept[..., None]
    value = (weights * residual * measured.mean(2)).sum(0)
    f0 = ((value + 0.035 * 0.02) / (energy + 0.02)).clip(0, 0.12)
    highlight = intercept + slope * f0
    color = (
        np.einsum("tn,tnc->nc", weights * diffuse, rgb - highlight[..., None])
        / dd[:, None]
    )
    return color.clip(0, 1), f0, highlight, energy


def _material(rgb, base, light, view, n, spread):
    """Robust bounded fit over roughness, with separate lobe identifiability."""
    grid = np.array(
        [
            0.12,
            0.16,
            0.20,
            0.24,
            0.28,
            0.32,
            0.36,
            0.40,
            0.44,
            0.48,
            0.52,
            0.57,
            0.62,
            0.68,
            0.75,
            0.83,
            0.92,
        ]
    )
    nl = dot(light, n).clip(0, 1)
    w0 = base * np.clip((nl - 0.055) / 0.22, 0, 1)
    # Noise floor in radiance per unit irradiance. A robust fit, with a
    # common loss across candidates, permits a high sample to be a highlight.
    costs = []
    best = np.full(len(n), np.inf)
    best_rough = np.zeros(len(n))
    for rough, (d, a, b) in zip(grid, _lobes(light, view, n, spread, grid, 0.04)):
        w = w0
        for _ in range(2):
            color, f0, spec, energy = _project(rgb, w, d, a, b)
            predicted = d[..., None] * color + spec[..., None]
            square = np.mean((rgb - predicted) ** 2, axis=2)
            w = w0 / (1.0 + square / 0.012**2)
        cost = (w0 * np.log1p(square / 0.006**2)).sum(0)
        costs.append(cost)
        update = cost < best
        best_rough[update] = rough
        best = np.minimum(cost, best)
    # Profile likelihood against any materially different roughness. A flat
    # optimum has no material confidence even with many incident directions.
    far = np.abs(grid[:, None] - best_rough) >= 0.12 - 1.0e-6
    margin = np.maximum(np.where(far, np.array(costs), np.inf).min(0) - best, 0.0)
    f0 = 0.04
    w = w0
    for _ in range(3):
        d, a, b = next(_lobes(light, view, n, spread, [best_rough], f0))
        color, f0, spec, energy = _project(rgb, w, d, a, b)
        pred = d[:, :, None] * color + spec[:, :, None]
        square = np.mean((rgb - pred) ** 2, axis=2)
        w = w0 / (1.0 + square / 0.012**2)
    rms = np.sqrt((w * square).sum(0) / w.sum(0).clip(1.0e-9))
    separation = np.minimum(1.0, np.sqrt(energy) * f0 / 0.04) * (
        1.0 - np.exp(-margin / 1.5)
    )
    return color, f0, best_rough, spec, separation, rms, d, pred


def invert(surface, measurements, trajectory, visibility, ids, min_frames):
    """Recover normal, material, per-point confidence and per-ray evidence."""
    xyz, reference = surface.points[ids], surface.orientation[ids]
    v = trajectory.xyz[:, None, :] - xyz
    view = unit(measurements.camera[:, None, :] - xyz)
    light = unit(v)
    square = dot(v, v).clip(1e-10)
    power = trajectory.power[:, None] * trajectory.distance[:, None] ** 2 / square
    spread = trajectory.radius / np.sqrt(square)
    input_rgb = measurements.linear[:, ids]
    rgb = np.clip(input_rgb / power.clip(1.0e-7)[..., None], 0, 1)
    geom = visibility[:, ids]
    # Never amplify partial occlusion into a confident estimate.
    base = (
        measurements.weight[:, ids]
        * np.clip((geom - 0.5) * 2, 0, 1) ** 2
        * np.clip(power / 0.2, 0, 1)
        * trajectory.accepted[:, None]
    )
    signal = luminance(rgb)
    n, amplitude, rank, neff = _stereo(light, reference, signal, base)
    first = _material(rgb, base, light, view, n, spread)
    # Strip the predicted white reflection and the two dielectric losses,
    # then repeat the normal solve. Do not divide by a vanishing cosine.
    nl = dot(light, n).clip(0, 1)
    through = first[6] / np.maximum(nl, 1.0e-6)
    residual = (signal - first[3]) * (0.3 / through.clip(0.18, 0.33))
    n, amplitude, rank, neff = _stereo(light, n, residual, base)
    color, f0, rough, spec, separation, rms, _, predicted = _material(
        rgb, base, light, view, n, spread
    )
    matched = np.clip(dot(n, reference), 0, 1)
    reliability = (
        np.clip((neff - 3) / 12, 0, 1)
        * np.clip(rank / 0.10, 0, 1)
        * np.clip(amplitude / 0.03, 0, 1)
        * np.clip((matched - 0.65) / 0.28, 0, 1)
        / (1 + (rms / 0.008) ** 2)
    )
    good = (
        ((base > 0.1).sum(0) >= min_frames)
        & (rank > 0.008)
        & (neff > 4)
        & (matched > 0.65)
    )
    confidence = np.where(good, reliability, 0.0)
    # High residual dimming on a geometrically visible lit patch can be a
    # missing occluder. Surface observations screen both kinds of shadow.
    expected = luminance(predicted)
    shadow = (geom < 0.75) | ((expected > 0.009) & (signal < 0.58 * expected))
    seen = (measurements.weight[:, ids] > 0) & trajectory.accepted[:, None]
    return {
        "normals": np.where(good[:, None], n, reference),
        "confidence": confidence,
        "albedo": color,
        "roughness": rough,
        "specular": f0,
        "material_confidence": confidence * separation,
        "effective": neff,
        "rank": rank,
        "residual": rms,
        "shadow": shadow & seen,
        "seen": seen,
        "highlight": spec * power * (base > 0.1) * confidence[None, :],
    }
