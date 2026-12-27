# SPDX-License-Identifier: MIT
"""Calibrate a clip and serialize *measurements*, never a replacement surface."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields

import numpy as np

from ...rays import TriangleRays
from .holdout import replay, restrict
from .lights import Options, Trajectory, calibrate
from .materials import invert
from .surface import Surface, finite
from .track import Gates, Measurements, Registration, Tracking, combine, sample

FORMAT = "gaussian-capture.olat/1"
_DEFAULT_GATES = Gates()
_DEFAULT_OPTIONS = Options()


@dataclass
class Evidence:
    """Photometric observations on specific proxy vertices in scene units.

    Low or zero confidence is not an observation. Roughness is perceptual
    (GGX alpha = roughness²), specular is normal-incidence dielectric F0.
    """

    indices: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    tensor: np.ndarray
    confidence: np.ndarray
    albedo: np.ndarray
    specular: np.ndarray
    roughness: np.ndarray
    material_confidence: np.ndarray
    anchors: np.ndarray | None = None

    def __post_init__(self):
        i = np.asarray(self.indices)
        if (
            i.ndim != 1
            or not i.size
            or i.dtype.kind not in "iu"
            or i.min() < 0
            or len(i) != len(np.unique(i))
        ):
            raise ValueError("expected unique nonnegative observation indices")
        self.indices = i
        n = len(i)
        if self.anchors is None:
            self.anchors = np.zeros((n, 3, 4))
        self.anchors = finite(self.anchors, (n, 3, 4), "reprojection rows")
        self.points = finite(self.points, (n, 3), "points")
        self.normals = finite(self.normals, (n, 3), "normals")
        self.tensor = finite(self.tensor, (n, 3, 3), "normal tensors")
        if not np.allclose(
            np.linalg.norm(self.normals, axis=1), 1.0, atol=2.0e-5
        ) or not np.allclose(
            self.tensor,
            self.normals[:, :, None] * self.normals[:, None, :],
            atol=2.0e-5,
        ):
            raise ValueError("expected unit normals and consistent projectors")
        for key in (
            "albedo",
            "roughness",
            "specular",
            "confidence",
            "material_confidence",
        ):
            value = finite(getattr(self, key), (n, 3) if key == "albedo" else (n,), key)
            if not (value.min() >= 0 and value.max() <= 1):
                raise ValueError(f"{key} outside [0,1]")
            setattr(self, key, value)
        if (self.material_confidence > self.confidence).any() or (
            self.specular > 0.13
        ).any():
            raise ValueError("inconsistent material observations")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if "format" not in z or z["format"].item() != FORMAT:
                raise ValueError(f"expected {FORMAT}")
            keys = [
                f.name for f in fields(cls) if f.name != "anchors" or "anchors" in z
            ]
            if not set(keys).issubset(z.files):
                raise ValueError("incomplete photometric evidence")
            return cls(**{k: z[k] for k in keys})


@dataclass
class Solution:
    evidence: Evidence
    trajectory: Trajectory
    registration: Registration
    seen: np.ndarray
    shadow: np.ndarray
    transmission: np.ndarray
    residual: np.ndarray
    effective: np.ndarray
    rank: np.ndarray
    clip_starts: np.ndarray
    validation: list[dict] | None = None

    def save(self, path):
        """One frame-aligned, non-pickled archive, including rejected frames."""
        if not str(path).lower().endswith(".npz"):
            raise ValueError("use an .npz output path")
        arrays = asdict(self.evidence)
        arrays.update({"lamp_" + k: v for k, v in asdict(self.trajectory).items()})
        arrays.update({"track_" + k: v for k, v in asdict(self.registration).items()})
        if self.validation is not None:
            arrays["validation"] = np.asarray(
                json.dumps(self.validation, allow_nan=False)
            )
            reserved = np.zeros(len(self.trajectory.accepted), bool)
            reserved[[r["frame"] for r in self.validation]] = True
            arrays["held_frames"] = reserved
        np.savez_compressed(
            path,
            format=FORMAT,
            clip_starts=self.clip_starts,
            **arrays,
            seen=self.seen,
            shadow=self.shadow,
            transmission=self.transmission.astype("f"),
            effective=self.effective,
            rank=self.rank,
            residual=self.residual,
        )

    def summary(self):
        good = self.evidence.confidence > 0.1
        taken = self.trajectory.accepted
        held = [row["frame"] for row in self.validation or ()]
        rejected = ~taken
        rejected[held] = False
        return {
            "format": FORMAT,
            **({"validation": self.validation} if self.validation is not None else {}),
            "clip_starts": self.clip_starts.tolist(),
            "frames": len(taken),
            "registered": int(self.registration.accepted.sum()),
            "calibrated": int(taken.sum()),
            "held_frames": held,
            "rejected": np.flatnonzero(rejected).tolist(),
            "bulb_cues": int(self.trajectory.bulb_used.sum()),
            "median_fit_error": float(np.median(self.trajectory.fit_error[taken])),
            "median_distance": float(np.median(self.trajectory.distance[taken])),
            "samples": len(good),
            "normals_above_point_one": int(good.sum()),
            "materials_above_point_one": int(
                (self.evidence.material_confidence > 0.1).sum()
            ),
        }


def _reconstruct(surface, measurements, light, visibility, options):
    chunks = []
    for start in range(0, len(surface.indices), options.chunk):
        ids = slice(start, start + options.chunk)
        chunks.append(
            invert(surface, measurements, light, visibility, ids, options.min_frames)
        )
    return {
        k: np.concatenate(
            [q[k] for q in chunks], axis=int(k in ("shadow", "seen", "highlight"))
        )
        for k in chunks[0]
    }


def estimate(
    surface: Surface,
    measurements: Measurements,
    options=_DEFAULT_OPTIONS,
    *,
    rays=None,
    refine=True,
):
    """Invert registered samples and re-estimate light after removing speculars."""
    if measurements.sample_indices is not None and not np.array_equal(
        surface.indices, measurements.sample_indices
    ):
        raise ValueError("surface/sample order mismatch")
    rays = rays or TriangleRays(surface.vertices, surface.triangles)
    light, vis = calibrate(surface, measurements, rays, options)
    fit = _reconstruct(surface, measurements, light, vis, options)
    if refine:
        light, vis = calibrate(
            surface,
            measurements,
            rays,
            options,
            specular=fit["highlight"],
            initial=light,
        )
        fit = _reconstruct(surface, measurements, light, vis, options)
    if (fit["confidence"] > 0.1).sum() < options.min_points:
        raise ValueError("insufficient high-confidence photometric normals")
    n = fit["normals"]
    evidence = Evidence(
        indices=surface.indices,
        points=surface.points,
        anchors=measurements.anchors,
        tensor=n[:, :, None] * n[:, None, :],
        **{
            k: fit[k]
            for k in (
                "normals",
                "albedo",
                "specular",
                "roughness",
                "confidence",
                "material_confidence",
            )
        },
    )
    return Solution(
        evidence,
        light,
        measurements.registration,
        fit["seen"],
        fit["shadow"],
        vis,
        fit["residual"],
        fit["effective"],
        fit["rank"],
        measurements.clip_starts(),
    )


def solve(
    surface: Surface,
    frames,
    tracking: Tracking,
    *,
    gates=_DEFAULT_GATES,
    options=_DEFAULT_OPTIONS,
    detect=True,
    backend="auto",
    refine=True,
):
    return solve_clips(
        surface,
        [(frames, tracking)],
        gates=gates,
        options=options,
        detect=detect,
        backend=backend,
        refine=refine,
    )


def solve_clips(
    surface: Surface,
    pairs,
    *,
    gates=_DEFAULT_GATES,
    options=_DEFAULT_OPTIONS,
    detect=True,
    backend="auto",
    refine=True,
):
    """Register each (frame iterator, tracking) in its own camera, then fit jointly."""
    rays = TriangleRays(surface.vertices, surface.triangles, backend=backend)
    parts = []
    reserved = []
    start = 0
    for clip, (sequence, tracking) in enumerate(pairs):
        data = sample(surface, sequence, tracking, gates, rays=rays, detect=detect)
        if tracking.held_frames is not None and np.any(tracking.held_frames):
            hold = np.asarray(tracking.held_frames)
            reserved.extend((clip, start, data, int(i)) for i in np.flatnonzero(hold))
            data = restrict(surface, tracking, data, ~hold)
        parts.append(data)
        start += len(data.weight)
    measurements = parts[0] if len(parts) == 1 else combine(parts)
    fitted = estimate(surface, measurements, options, rays=rays, refine=refine)
    if reserved:
        # A fixed, data-independent spatial split for all clips and lamps.
        calibration = (
            np.random.default_rng(42).permutation(len(surface.indices)) % 2 == 0
        )
        records = []
        for clip, start, original, index in reserved:
            row = {"clip": clip, "local": index, "frame": start + index}
            try:
                shot = replay(
                    surface,
                    fitted.evidence,
                    original,
                    index,
                    calibration,
                    options,
                    rays=rays,
                )
            except ValueError as error:
                row["error"] = str(error)
            else:
                row.update(
                    xyz=shot.xyz.tolist(),
                    power=float(shot.power),
                    fit_error=float(shot.fit_error),
                    mae=float(shot.mae),
                    relative=float(shot.relative),
                    calibration=int(shot.calibration.sum()),
                    scored=int(shot.scored.sum()),
                )
            records.append(row)
        fitted.validation = records
    return fitted
