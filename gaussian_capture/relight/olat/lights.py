# SPDX-License-Identifier: MIT
"""Near-field, uncalibrated, one-light-at-a-time radiometry.

The fitted scalar is *exposed irradiance at the reference origin*. A single
recording cannot distinguish lamp flux, gain and a global albedo multiplier.
The distance is inferred from spatial variation, never from signal magnitude.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..emitter import _pairs
from ..light import Lamp
from ..occlusion import Projection, basis
from .surface import unit


def luminance(rgb):
    return np.einsum("...i,i->...", rgb, [0.2126, 0.7152, 0.0722])


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


@dataclass(frozen=True)
class Options:
    distance: float | None = None
    radius: float = 0.0
    median_albedo: float = 0.25
    iterations: int = 5
    shadow_samples: int = 4
    max_frame_samples: int = 4096
    min_frames: int = 8
    min_points: int = 24
    chunk: int = 2048
    smooth: float = 0.25

    def __post_init__(self):
        counts = (
            self.iterations,
            self.shadow_samples,
            self.min_frames,
            self.min_points,
            self.max_frame_samples,
            self.chunk,
        )
        if any(not isinstance(x, int) or x < 1 for x in counts):
            raise ValueError("invalid solver dimensions")
        if (
            not 0 <= self.radius < np.inf
            or not 0 < self.median_albedo < 1
            or not 0 <= self.smooth <= 1
            or self.min_frames < 6
            or self.min_points < 12
            or self.max_frame_samples < self.min_points
            or self.iterations < 2
            or self.shadow_samples > 64
            or (self.shadow_samples > 1 and self.shadow_samples % 2)
        ):
            raise ValueError("invalid light calibration options")
        if self.distance is not None and not 0 < self.distance < np.inf:
            raise ValueError("invalid initial lamp distance")


@dataclass
class Trajectory:
    center: np.ndarray
    xyz: np.ndarray
    power: np.ndarray
    accepted: np.ndarray
    fit_error: np.ndarray
    distance_information: np.ndarray
    bulb_used: np.ndarray
    radius: float

    @property
    def distance(self):
        return np.linalg.norm(self.xyz - self.center, axis=-1)

    @property
    def toward(self):
        return unit(self.xyz - self.center)

    def lamp(self, index, samples=1):
        if not self.accepted[index]:
            raise ValueError("cannot replay a rejected frame")
        return Lamp(
            tuple(self.toward[index]),
            (float(self.power[index]),) * 3,
            self.radius,
            float(self.distance[index]),
            samples,
        )


def disk_transmission(rays, center, bound, lamp, points):
    """Open segment tests over the renderer's symmetric source quadrature."""
    if lamp.distance is None or lamp.distance <= bound:
        raise ValueError("expected a finite source outside the proxy")
    if lamp.samples < 1 or (lamp.samples != 1 and lamp.samples % 2):
        raise ValueError("expected a single ray or an even quadrature size")
    axis = torch.as_tensor(lamp.toward, dtype=torch.float64)
    projection = Projection(
        torch.as_tensor(center), basis(-axis), 2, bound, lamp.distance
    )
    uv = _pairs(lamp.samples if lamp.radius else 1)[:, :2].numpy()
    frame = projection.frame.numpy()
    source = center - lamp.distance * frame[2]
    targets = source + lamp.radius * (uv @ frame[:2])
    return np.mean([rays.visible(x, points) for x in targets], axis=0)


def _seed(normals, signal, weight):
    # Hemisphere cut by each candidate direction, not signed least squares
    # on black backfaces. Correlation eliminates exposure in closed form.
    i = np.arange(288)
    z = (i + 0.5) * (2.0 / len(i)) - 1
    phase = i * np.pi * (3 - np.sqrt(5.0))
    r = np.sqrt(1 - z * z)
    directions = np.stack([np.cos(phase) * r, np.sin(phase) * r, z], axis=1)
    stencil = (normals @ directions.T).clip(0)
    numerator = (weight * signal) @ stencil
    energy = weight @ (stencil * stencil)
    score = numerator / np.sqrt(energy + 0.001 * weight.sum())
    j = score.argmax()
    return directions[j], max(numerator[j] / max(energy[j], 1.0e-9), 1.0e-5)


def _fit_frame(x, n, y, weight, diffuse, vector, power, nominal, near, cue, steps):
    """Gauss-Newton in Cartesian emitter coordinates and independent log gain.

    x and vector are relative to the same scene origin. Normalize coordinate
    increments by distance. Holding gain fixed across frames, or tying power
    to distance, would convert exposure changes directly into radial motion.
    """
    if power <= 0:
        ratio = y / diffuse.clip(1e-5)
        direction, power = _seed(n, ratio.clip(0, np.percentile(ratio, 96)), weight)
        vector = direction * nominal
    error = np.inf
    information = 0.0
    used = False
    for iteration in range(steps):
        distance = np.linalg.norm(vector)
        u = vector / distance
        v = vector - x
        square = dot(v, v)
        radius = np.sqrt(square)
        proj = dot(v, n)
        cosine = proj / radius
        factor = power * diffuse * distance**2 / (square * radius)
        predicted = factor * np.maximum(0, proj)
        # Start broad enough to leave a bad initializer. Then suppress cast
        # shadows, positive highlight outliers and soft terminator mismatch.
        scale = 0.0018 + power * diffuse * (0.04 + 0.095 * cosine.clip(0))
        z = (y - predicted) / scale
        tolerance = max(1.45, 3.5 - 0.65 * iteration)
        keep = np.clip((cosine - 0.025) / 0.18, 0, 1)
        w = weight * keep / (1 + (z / tolerance) ** 2) / scale**2
        # d(g d² n.v / |v|³)/d v including derivative of reference d².
        jac = (factor * distance)[:, None] * (n - 3 * (proj / square)[:, None] * v)
        jac += 2 * predicted[:, None] * u
        j = np.column_stack((jac, predicted))
        h = j.T @ (w[:, None] * j)
        b = j.T @ (w * (y - predicted))
        regularizer = np.r_[u, 0.0]
        # Modest log-distance anchor for near-planar data. The Schur
        # information below excludes this prior.
        h += np.eye(4) * 1.0e-7
        information = float(
            1.0 / max(regularizer @ np.linalg.solve(h, regularizer), 1.0e-9)
        )
        strength = 1 / 0.6**2
        h += strength * np.outer(regularizer, regularizer)
        b -= strength * np.log(distance / nominal) * regularizer
        if cue is not None:
            origin, ray = cue
            transverse = np.eye(3) - np.outer(ray, ray)
            rel = vector - origin
            miss = transverse @ rel
            if rel @ ray > 0 and np.linalg.norm(miss) < 0.13 * distance:
                gain = 1 / (0.01**2 + dot(miss, miss) / distance**2)
                h[:3, :3] += gain * transverse
                b[:3] -= gain * miss / distance
                used = True
        delta = np.linalg.solve(h, b)
        delta[:3] *= min(1.0, 0.35 / max(np.linalg.norm(delta[:3]), 1.0e-9))
        proposed = vector + distance * delta[:3]
        vector = unit(proposed) * np.clip(np.linalg.norm(proposed), near, nominal * 5.0)
        power *= np.exp(np.clip(delta[3], -0.6, 0.6))
        lit = (cosine > 0.18) & (weight > 0.1)
        if lit.sum() >= 10:
            error = np.median(np.abs(y - predicted)[lit] / (predicted[lit] + 0.003))
        else:
            error = np.inf
        if iteration >= 4 and abs(delta).max() < 1.0e-5:
            break
    return vector, power, error, information, used


def _regularize(xyz, keep, strength, cuts=()):
    """Weak second difference prior, broken at rejected frames and cuts."""
    if not strength or len(xyz) < 3:
        return xyz
    from scipy.sparse import diags_array, eye_array
    from scipy.sparse.linalg import spsolve

    t = len(xyz)
    rows = keep[2:] & keep[1:-1] & keep[:-2]
    for cut in cuts:
        if cut:
            rows[max(0, int(cut) - 2) : int(cut)] = False
    d = diags_array(
        [np.ones(t - 2), np.full(t - 2, -2.0), np.ones(t - 2)],
        offsets=[0, 1, 2],
        shape=(t - 2, t),
        format="csr",
    )[rows]
    curvature = np.linalg.norm(d @ xyz, axis=1)
    weight = strength / (1.0 + (curvature / 0.08) ** 2)
    m = eye_array(t, format="csc") + d.T @ diags_array(weight) @ d
    return spsolve(m, xyz)


def _normalise(diffuse, use, prior, target):
    """Fix the one global radiometric gauge. No local ground-truth borrowing."""
    if prior is not None:
        reliable = use & (prior > 0.03)
        if not reliable.any():
            raise ValueError("no albedo reference in the observable surface")
        return np.median(prior[reliable] / diffuse[reliable])
    return target / np.median(diffuse[use])


def _quantile(x, weight, fraction):
    """Weighted temporal quantile for each surface point, with explicit unknowns."""
    order = np.argsort(x, axis=0)
    cdf = np.cumsum(np.take_along_axis(weight, order, axis=0), axis=0)
    j = (cdf < fraction * cdf[-1]).sum(0).clip(0, len(x) - 1)
    i = np.arange(x.shape[1])
    return x[order[j, i], i], cdf[-1]


def calibrate(surface, data, rays, options=Options(), *, specular=None, initial=None):
    """Alternate per-frame lamp estimates and a shared diffuse image.

    The final transmission matrix includes camera-hidden points as zero
    support. It is only used where measurement weight is positive.
    """
    p, n = surface.points, surface.orientation
    x = p - surface.center
    t = len(data.weight)
    d0 = options.distance if options.distance is not None else 4 * surface.radius
    near = 1.08 * surface.radius + options.radius
    if not d0 > near:
        raise ValueError("initial source must clear the proxy and emitter")
    signal = luminance(data.linear)
    if specular is not None:
        signal = np.maximum(signal - specular, 0.0)
    # Approximate diffuse radiance loss at the two interfaces. The subsequent
    # BRDF fit uses direction-dependent transmission instead.
    transmission = 0.94 / np.pi
    weight = data.weight.astype(float)
    support = (weight > 0.1).sum(0) >= options.min_frames
    if support.sum() < options.min_points:
        raise ValueError(
            "too few co-visible unclipped samples for photometric calibration"
        )
    hint = (
        None if surface.albedo is None else luminance(surface.albedo[surface.indices])
    )
    peak = _quantile(signal, weight, 0.80)[0].clip(1e-4)
    diffuse = (peak / np.median(peak[support])).clip(
        0.2, 2.0
    ) ** 0.5 * options.median_albedo
    if hint is not None:
        diffuse = hint.clip(0.008)
    kept = data.registration.accepted.copy()
    xyz = np.tile(np.array([0.0, 0.0, -d0]), (t, 1))
    power, error, info = np.zeros((3, t))
    if initial is not None:
        xyz = initial.xyz - surface.center
        power = initial.power.copy()
    used = np.zeros(t, bool)
    visibility = np.ones_like(weight)
    geometric = np.zeros_like(weight)
    for iteration in range(options.iterations):
        for i in np.flatnonzero(kept):
            active = (weight[i] > 0.02) & support & (diffuse > 0.006)
            chosen = np.flatnonzero(active)
            if len(chosen) > options.max_frame_samples:
                chosen = np.random.default_rng(821).choice(
                    chosen, options.max_frame_samples, replace=False
                )
            if (
                len(chosen) < options.min_points
                or (signal[i, chosen] > 0.002).sum() < options.min_points
            ):
                kept[i] = False
                continue
            w = weight[i, chosen] * (0.05 + 0.95 * visibility[i, chosen])
            cue = None
            if iteration and np.isfinite(data.cues[i]).all():
                a = np.linalg.solve(data.K[i], np.r_[data.cues[i], 1.0])
                cue = (
                    data.camera[i] - surface.center,
                    unit(data.registration.W[i, :3, :3].T @ a),
                )
            xyz[i], power[i], error[i], info[i], used[i] = _fit_frame(
                x[chosen],
                n[chosen],
                signal[i, chosen],
                w,
                transmission * diffuse[chosen],
                xyz[i],
                power[i],
                d0,
                near,
                cue,
                10 if not iteration else 6,
            )
            if not np.isfinite(power[i]) or power[i] <= 0 or error[i] > 0.55:
                kept[i] = False
        if kept.sum() < options.min_frames:
            raise ValueError("too few well-explained lamp frames")
        smooth = _regularize(xyz / d0, kept, options.smooth, data.clip_starts()) * d0
        xyz = unit(smooth) * np.maximum(np.linalg.norm(smooth, axis=1), near)[:, None]
        visibility.fill(0)
        geometric.fill(0)
        for i in np.flatnonzero(kept):
            v = xyz[i] - x
            distance = np.linalg.norm(xyz[i])
            nl = dot(n, unit(v))
            tested = (weight[i] > 0) & (nl > -0.2)
            lamp = Lamp(
                tuple(xyz[i]),
                (power[i],) * 3,
                options.radius,
                distance,
                options.shadow_samples if iteration == options.iterations - 1 else 1,
            )
            visibility[i, tested] = disk_transmission(
                rays, surface.center, surface.radius, lamp, p[tested]
            )
            geometric[i] = nl.clip(0) * distance**2 / dot(v, v)
        factor = power[:, None] * geometric * transmission
        use = weight * (visibility > 0.9) * np.clip((geometric - 0.12) / 0.4, 0, 1)
        update, count = _quantile(signal / (factor + 0.00001), use, 0.42)
        valid = support & (count >= 3.0) & (update > 0.001)
        if valid.sum() < options.min_points:
            raise ValueError("insufficient jointly illuminated surface")
        scale = _normalise(update, valid, hint, options.median_albedo)
        power /= scale
        diffuse[valid] = (scale * update[valid]).clip(0.002, 1.0)
    power[~kept] = 0.0
    xyz[~kept] = 0.0
    error[~kept] = np.inf
    info[~kept] = 0.0
    used &= kept
    directions = unit(xyz[kept])
    if np.linalg.eigvalsh(directions.T @ directions / len(directions))[0] < 0.008:
        raise ValueError("rank deficient lamp motion")
    return (
        Trajectory(
            surface.center,
            xyz + surface.center,
            power,
            kept,
            error,
            info,
            used,
            options.radius,
        ),
        visibility,
    )
