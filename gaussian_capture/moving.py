# SPDX-License-Identifier: MIT
"""Bring a capture into the frame of another capture of the same subject.

Two videos of one person share neither a frame nor a scale. Their measured
surfaces do share the parts that did not change, such as the face when only one
of them has hair. A similarity between those parts moves the whole capture, with
its splats, their view-dependent color, its cameras and its stills.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .contributions import _real_harmonics
from .surface import Surface


@dataclass(frozen=True)
class Similarity:
    """New point = scale * turn @ point + shift."""

    scale: float
    turn: np.ndarray
    shift: np.ndarray

    def points(self, x):
        return self.scale * np.asarray(x, float) @ self.turn.T + self.shift

    def cameras(self, W):
        """The same pictures of the moved subject. Depth grows with the scale."""
        W = np.asarray(W, float)
        moved = W.copy()
        moved[..., :3, :3] = W[..., :3, :3] @ self.turn.T
        moved[..., :3, 3] = self.scale * W[..., :3, 3] - moved[..., :3, :3] @ self.shift
        return moved

    def surface(self, surface: Surface) -> Surface:
        return replace(
            surface,
            position=self.points(surface.position),
            normal=surface.normal @ self.turn.T,
            spread=surface.spread * self.scale,
        )

    def splats(self, splats):
        """Move the arrays of a bundle. Opacity and base color stay."""
        moved = dict(splats)
        moved["x"] = self.points(splats["x"])
        old = Rotation.from_quat(np.asarray(splats["q"], float), scalar_first=True)
        moved["q"] = (Rotation.from_matrix(self.turn) * old).as_quat(scalar_first=True)
        moved["s"] = np.asarray(splats["s"]) * self.scale
        if splats.get("H") is not None:
            moved["H"] = turned(splats["H"], self.turn)
        return moved


def turned(harmonics, turn):
    """Rotate the coefficients (N, C, 3) of all degrees above zero."""
    harmonics = np.asarray(harmonics, float)
    degree = round(np.sqrt(harmonics.shape[1] + 1)) - 1
    ray = np.random.default_rng(3).normal(size=(400, 3))
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    # What was seen along a ray is now seen along the turned ray.
    matrix = np.linalg.lstsq(
        _real_harmonics(ray, degree), _real_harmonics(ray @ turn, degree), rcond=None
    )[0]
    return np.einsum("ij,njc->nic", matrix, harmonics)


def fit(x, y, weight):
    """Least-squares similarity from points x to points y."""
    w = weight / weight.sum()
    a, b = w @ x, w @ y
    u, s, v = np.linalg.svd(((y - b) * w[:, None]).T @ (x - a))
    sign = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ v))])
    turn = u * sign @ v
    scale = float((s * sign).sum() / (w @ np.square(x - a).sum(1)))
    return Similarity(scale, turn, b - scale * turn @ a)


def match(moving: Surface, fixed: Surface, *, reach=30.0, count=30000):
    """Find the similarity between the parts that both surfaces show.

    The captures must already face the same way, within some 15 degrees. The
    reach, in units of the fixed capture, shrinks to 1.5, so that a part which
    only one of them has, or which changed, loses its say. Where such a part is
    large it also misleads the start. So the frames as they are, both centers
    and both front ends are tried, and the pose that matches most is kept.
    """
    moving, fixed = (s.take(s.views > 0) for s in (moving, fixed))
    tree = cKDTree(fixed.position)
    pick = np.random.default_rng(7).permutation(len(moving))[:count]
    x, normal = moving.position[pick], moving.normal[pick]

    def front(p):
        """Middle of the parts that lie nearest to the reference camera."""
        return np.median(p[p[:, 2] < np.quantile(p[:, 2], 0.1)], 0)

    def solve(now, share, rounds, reach):
        y, n = x[::share], normal[::share]
        for i in range(rounds):
            z = now.points(y)
            limit = max(1.5, reach * 0.85**i)
            gap, j = tree.query(z, workers=-1)
            use = (gap < limit) & (np.sum(n @ now.turn.T * fixed.normal[j], 1) > 0.7)
            if use.sum() < 200:
                return now, 0.0, np.full(1, np.inf)
            m = fixed.normal[j[use]]
            off = np.sum((fixed.position[j[use]] - z[use]) * m, 1)
            # Points slide along the skin freely: point to plane.
            center = z[use].mean(0)
            arm = z[use] - center
            width = max(0.3, 1.5 * np.median(abs(off)))
            root = 1 / np.sqrt(1 + np.square(off / width))
            rows = np.column_stack((np.sum(arm * m, 1), np.cross(arm, m), m)) * root[:, None]
            step = np.linalg.lstsq(rows, off * root, rcond=None)[0]
            goal = z[use] + step[0] * arm + np.cross(step[1:4], arm) + step[4:]
            now = fit(y[use], goal, np.ones(use.sum()))
        return now, float(use.mean()), abs(off)

    shifts = [np.zeros(3)] + [f(fixed.position) - f(x) for f in (lambda p: np.median(p, 0), front)]
    starts = [solve(Similarity(1.0, np.eye(3), shift), 6, 40, reach) for shift in shifts]
    now, matched, off = solve(max(starts, key=lambda r: r[1])[0], 1, 40, 3.0)
    if not matched:
        raise ValueError("The two surfaces do not overlap")
    return now, {
        "matched": matched,
        "starts": [round(r[1], 3) for r in starts],
        "scale": now.scale,
        "turn_deg": float(np.degrees(Rotation.from_matrix(now.turn).magnitude())),
        "median": float(np.median(off)),
        "p90": float(np.percentile(off, 90)),
    }


def move_bundle(source, out, similarity: Similarity, *, note=None):
    """Write a moved copy of a bundle, with its cameras and stills."""
    from .bundle import read_bundle, validate_bundle, write_bundle

    b, out = read_bundle(source), Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("Write the moved bundle into a new directory")
    k = similarity.scale
    meta = dict(b.manifest.get("metadata", {}))
    for name, factor in (("max_radius_mm", k), ("seed_radius", k), ("pixels_per_unit", 1 / k)):
        if meta.get(name) is not None:
            meta[name] = meta[name] * factor
    # The elevations follow from the cameras and are written anew.
    meta.pop("elevation_deg", None)
    up = meta.pop("world_up", None)
    if up is not None:
        up = similarity.turn @ np.asarray(up, float)
    meta["moved"] = {
        "scale": k, "turn": similarity.turn.tolist(), "shift": similarity.shift.tolist(), **(note or {}),
    }  # fmt: skip
    dest = write_bundle(
        out, W=similarity.cameras(b.W), K=b.K, resolution=b.resolution, units=b.manifest["units"],
        axes=b.manifest["axes"], splats=similarity.splats(b.splats),
        points_mm=None if b.points_mm is None else similarity.points(b.points_mm), colors_u8=b.colors_u8,
        frame_paths=[p.resolve() for p in b.frame_paths], matte_paths=[p.resolve() for p in b.matte_paths],
        stills=[replace(s, W=similarity.cameras(s.W)) for s in b.stills], metadata=meta, splits=b.splits,
        world_up=up, export_ply=False,
    )  # fmt: skip
    issues = validate_bundle(dest)
    if issues:
        raise RuntimeError(", ".join(issues))
    return dest


def move_capture(source, surface, onto, out, *, surface_out=None):
    """Move a bundle and its surface onto another surface. Returns the report."""
    if surface_out is not None and Path(surface_out).exists():
        raise FileExistsError("Use a new file for the moved surface")
    own = Surface.load(surface)
    similarity, report = match(own, Surface.load(onto))
    move_bundle(source, out, similarity, note={"match": report})
    if surface_out is not None:
        similarity.surface(own).save(surface_out)
    return report
