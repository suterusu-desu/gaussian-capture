# SPDX-License-Identifier: MIT
"""Freeze a per-object solution before testing independent illumination.

Reserve whole exposures, including their registration residuals. Lamp position
and sensor gain in a reserved exposure are nuisance variables. Estimate these
from one subset of visible sites, then measure linear response on the rest.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ...rays import TriangleRays
from ..light import Lamp
from .lights import Options, _fit_frame, disk_transmission, dot, luminance
from .materials import _lobes
from .surface import unit
from .track import reprojection

_DEFAULT_OPTIONS = Options()


def restrict(surface, tracking, data, selected):
    """Retain timing while removing unselected rows from all fit statistics.

    Pass the original sidecar for a single clip. Combining restricted clips
    afterwards preserves their separate camera calibrations and boundaries.
    """
    selected = np.asarray(selected)
    if selected.dtype != bool or selected.shape != data.registration.accepted.shape:
        raise ValueError("expected one boolean selection per exposure")
    if len(data.clip_starts()) != 1:
        raise ValueError("split exposures before combining clips")
    tr = tracking.validate()
    if len(tr.K) != len(selected):
        raise ValueError("inconsistent tracking length")
    keep = data.registration.accepted & selected
    reg = replace(data.registration, accepted=keep)
    linear = np.where(keep[:, None, None], data.linear, 0)
    return replace(
        data,
        registration=reg,
        linear=linear,
        weight=np.where(keep[:, None], data.weight, 0),
        cues=np.where(keep[:, None], data.cues, np.nan),
        anchors=reprojection(surface, tr, reg),
    )


@dataclass
class Replay:
    """A point-light replay in scene units. Errors use only scoring sites."""

    xyz: np.ndarray
    power: float
    fit_error: float
    image: np.ndarray
    shadow: np.ndarray
    calibration: np.ndarray
    scored: np.ndarray
    mae: float
    relative: float


def replay(
    surface, evidence, data, index, calibration, options=_DEFAULT_OPTIONS, *, rays=None
):
    """Estimate only a new lamp, holding shape and all material fields fixed.

    Nothing from the scoring set, including its intensities or cue locations,
    enters the emitter fit. Calibration and scoring sets are masks in surface
    sample order. The returned image is an array of linear RGB site radiances.
    """
    if not np.array_equal(surface.indices, evidence.indices) or not np.allclose(
        surface.points, evidence.points, rtol=0, atol=1.0e-7 * surface.radius
    ):
        raise ValueError("replay requires the same measured surface")
    if data.sample_indices is not None and not np.array_equal(
        data.sample_indices, surface.indices
    ):
        raise ValueError("replay sample order mismatch")
    if not 0 <= index < len(data.weight) or not data.registration.accepted[index]:
        raise ValueError("cannot replay an unregistered frame")
    cal = np.asarray(calibration)
    if cal.dtype != bool or cal.shape != surface.indices.shape:
        raise ValueError("expected one boolean per measured site")
    x = surface.points
    n = evidence.normals
    w = data.weight[index]
    active = (
        (w > 0.1) & (evidence.confidence >= 0.1) & (luminance(evidence.albedo) > 0.005)
    )
    use = active & cal
    scored = active & ~cal
    if min(use.sum(), scored.sum()) < options.min_points:
        raise ValueError("too few independent illuminated sites")
    center = surface.center
    p = x - center
    nominal = options.distance if options.distance is not None else 4.0 * surface.radius
    near = 1.08 * surface.radius + options.radius
    if nominal <= near:
        raise ValueError("emitter intersects proxy")
    diffuse = luminance(evidence.albedo) * (0.94 / np.pi)
    observed = data.linear[index]
    y = luminance(observed)
    if (y[use] > 0.002).sum() < options.min_points:
        raise ValueError("insufficient light in exposure")
    weight = w[use]
    rays = rays or TriangleRays(surface.vertices, surface.triangles)
    vector = np.zeros(3)
    power = 0.0
    spec = np.zeros_like(y)
    view = unit(data.camera[index] - x)
    for turn in range(3):
        vector, power, error, _, _ = _fit_frame(
            p[use],
            n[use],
            np.maximum(y - spec, 0)[use],
            weight,
            diffuse[use],
            vector,
            power,
            nominal,
            near,
            None,
            12 if turn == 0 else 8,
        )
        if not np.isfinite(power) or power <= 0:
            raise ValueError("invalid exposure")
        delta = vector - p
        dist = np.linalg.norm(vector)
        lamp = Lamp(
            tuple(vector), (power,) * 3, options.radius, dist, options.shadow_samples
        )
        vis = disk_transmission(rays, center, surface.radius, lamp, x)
        weight = w[use] * (0.05 + 0.95 * vis[use])
        square = dot(delta, delta).clip(1.0e-12)
        falloff = power * vis * dist**2 / square
        spread = options.radius / np.sqrt(square)
        d, b, m = next(
            _lobes(
                unit(delta), view, n, spread, [evidence.roughness], evidence.specular
            )
        )
        spec = (b + m * evidence.specular) * falloff
    if not np.isfinite(error):
        raise ValueError("lamp calibration underconstrained")
    color = spec[:, None] + (d * falloff)[:, None] * evidence.albedo
    # Include lit, grazing and dark sites. A shadow error matters to either side.
    norm = np.mean(abs(color[scored] - observed[scored]), axis=1)
    signal = np.maximum(luminance(color[scored]), luminance(observed[scored]))
    if np.count_nonzero(signal > 0.002) < options.min_points:
        raise ValueError("no independently illuminated targets")
    mae = float(np.average(norm, weights=w[scored]))
    relative = float(np.median(norm / (0.003 + signal)))
    return Replay(
        vector + center,
        float(power),
        float(error),
        color,
        1.0 - vis,
        use,
        scored,
        mae,
        relative,
    )
