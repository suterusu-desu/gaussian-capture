# SPDX-License-Identifier: MIT
"""A registered triangle proxy, with immutable vertex identities for co-observation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def finite(x, shape, label):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite {label} with shape {shape}")
    return a


def vertex_normals(vertices, triangles):
    p, q, r = vertices[triangles].transpose(1, 0, 2)
    area = np.cross(q - p, r - p)
    normals = np.zeros_like(vertices, dtype=float)
    for idx in triangles.T:
        np.add.at(normals, idx, area)
    return unit(normals)


@dataclass
class Surface:
    """Proxy in calibrated world units. The whole proxy casts shadows.

    Only entries in indices are sampled. Optional per-vertex arrays have the
    full vertex order. Supply an approximate linear RGB albedo for radiometric
    calibration, never the unknown single-light measurements.
    """

    vertices: np.ndarray
    triangles: np.ndarray
    indices: np.ndarray | None = None
    normals: np.ndarray | None = None
    albedo: np.ndarray | None = None
    center: np.ndarray | None = None
    radius: float = field(init=False)

    def __post_init__(self):
        v, tri = np.asarray(self.vertices), np.asarray(self.triangles)
        if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3:
            raise ValueError("expected (V,3) vertices")
        self.vertices = v = finite(v, v.shape, "vertices")
        if (
            tri.ndim != 2
            or tri.shape[1] != 3
            or not len(tri)
            or tri.dtype.kind not in "iu"
            or tri.max() >= len(v)
            or tri.min() < 0
        ):
            raise ValueError("invalid triangle indices")
        self.triangles = tri = tri.astype(np.int64, copy=False)
        indices = (
            np.arange(len(v)) if self.indices is None else np.asarray(self.indices)
        )
        if (
            indices.ndim != 1
            or not len(indices)
            or indices.dtype.kind not in "iu"
            or indices.max() >= len(v)
            or indices.min() < 0
            or len(np.unique(indices)) != len(indices)
        ):
            raise ValueError("expected unique, in-bounds sample indices")
        self.indices = indices.astype(np.int64, copy=False)
        if self.normals is None:
            self.normals = vertex_normals(v, tri)
        normal = finite(self.normals, v.shape, "normals")
        if np.any(np.linalg.norm(normal[self.indices], axis=1) < 1e-8):
            raise ValueError("sampled vertices require nonzero oriented normals")
        self.normals = unit(normal)
        if self.albedo is not None:
            self.albedo = finite(self.albedo, v.shape, "linear albedo")
            if (self.albedo < 0).any() or (self.albedo > 1).any():
                raise ValueError("linear albedo outside [0,1]")
        if self.center is None:
            self.center = (v.min(0) + v.max(0)) * 0.5
        self.center = finite(self.center, (3,), "light origin")
        self.radius = float(np.linalg.norm(v - self.center, axis=1).max())
        if not 0 < self.radius < np.inf:
            raise ValueError("invalid scene radius")

    @property
    def points(self):
        return self.vertices[self.indices]

    @property
    def orientation(self):
        return self.normals[self.indices]

    @classmethod
    def load(cls, path: str | Path) -> Surface:
        with np.load(path, allow_pickle=False) as z:
            missing = {"vertices", "triangles"}.difference(z.files)
            if missing:
                raise ValueError(f"missing proxy arrays: {sorted(missing)}")
            return cls(
                **{
                    k: z[k]
                    for k in (
                        "vertices",
                        "triangles",
                        "indices",
                        "normals",
                        "albedo",
                        "center",
                    )
                    if k in z
                }
            )
