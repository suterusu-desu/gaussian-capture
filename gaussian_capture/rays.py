# SPDX-License-Identifier: MIT
"""CPU triangle ray queries in scene coordinates, with an optional Embree fast path."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class _Node:
    lower: np.ndarray
    upper: np.ndarray
    leaves: np.ndarray | None
    children: tuple


def _tree(points, centers, indices):
    subset = points[indices]
    lower = subset.min(axis=(0, 1))
    upper = subset.max(axis=(0, 1))
    if len(indices) <= 12:
        return _Node(lower, upper, indices, ())
    axis = np.ptp(centers[indices], axis=0).argmax()
    order = indices[np.argsort(centers[indices, axis], kind="stable")]
    children = tuple(_tree(points, centers, part) for part in np.array_split(order, 2))
    return _Node(lower, upper, None, children)


def _nearest(eyes, rays, triangles):
    # Two-sided Möller–Trumbore. A back-facing sheet is still a blocker.
    v, b, c = triangles.transpose(1, 0, 2)
    e, f = b - v, c - v
    h = np.cross(rays[:, None], f)
    det = np.einsum("mni,ni->mn", h, e)
    safe = np.abs(det) > 1e-14
    inverse = np.divide(1.0, det, out=np.zeros_like(det), where=safe)
    start = eyes[:, None] - v
    u = inverse * np.einsum("mni,mni->mn", h, start)
    q = np.cross(start, e)
    t = inverse * np.einsum("mni,ni->mn", q, f)
    w = inverse * np.einsum("mni,mi->mn", q, rays)
    valid = safe & (u >= -1e-10) & (w >= -1e-10) & (u + w <= 1.0 + 1e-10)
    t[~valid | (t <= 0.0)] = np.inf
    hit = t.argmin(1)
    return hit, t[np.arange(len(hit)), hit]


def _xyz(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError(f"Expected finite (N, 3) {name}")
    return array


class TriangleRays:
    """Two-sided opaque triangle queries using Embree or a NumPy box tree.

    Copy the supplied surface into a normalized local coordinate system. Rebuild
    the object when geometry changes. No graphics context is required.
    """

    def __init__(self, vertices, triangles, backend="auto"):
        vertices = _xyz(vertices, "vertices")
        triangles = np.asarray(triangles)
        if (
            triangles.ndim != 2
            or triangles.shape[1] != 3
            or triangles.dtype.kind not in "iu"
            or not len(triangles)
            or triangles.min() < 0
            or triangles.max() >= len(vertices)
        ):
            raise ValueError("Expected a nonempty, valid integer triangle table")
        if not np.ptp(vertices, axis=0).max() > 0:
            raise ValueError("Surface has no extent")
        if backend not in ("auto", "numpy", "embree"):
            raise ValueError("Expected auto, numpy or embree visibility")
        self.origin = vertices.mean(0)
        self.size = np.ptp(vertices, axis=0).max()
        points = (vertices - self.origin) / self.size
        self.backend = "numpy"
        if backend != "numpy":
            try:
                from embreex.mesh_construction import TriangleMesh
                from embreex.rtcore_scene import EmbreeScene
            except ImportError:
                if backend == "embree":
                    raise
            else:
                self.backend = "embree"
                self.scene = EmbreeScene()
                self.mesh = TriangleMesh(
                    self.scene,
                    np.ascontiguousarray(points, dtype=np.float32),
                    np.ascontiguousarray(triangles, dtype=np.int32),
                )
                return
        self.triangles = points[triangles]
        self.root = _tree(
            self.triangles, self.triangles.mean(axis=1), np.arange(len(triangles))
        )

    def first_hit(self, origins, directions):
        """Return triangle IDs and scene distances, with -1 and infinity for misses.

        Supply one origin (3,) or one per direction (N, 3). Direction magnitudes
        are ignored. Offset origins slightly when starting on a surface.
        """
        rays = _xyz(directions, "directions")
        starts = np.asarray(origins, dtype=float)
        if starts.shape not in ((3,), rays.shape) or not np.isfinite(starts).all():
            raise ValueError("Expected one finite origin or an origin per ray")
        norm = np.linalg.norm(rays, axis=1)
        if not np.all(np.isfinite(norm) & (norm > 0)):
            raise ValueError("Expected nonzero directions")
        local = (starts - self.origin) / self.size
        ids, distance = self._cast(
            np.broadcast_to(local, rays.shape), rays / norm[:, None]
        )
        return ids, distance * self.size

    def visible(self, eye, samples):
        """Visibility along the open segment from an eye or light to each sample."""
        samples = _xyz(samples, "surface samples")
        eye = np.asarray(eye, dtype=float)
        if eye.shape != (3,) or not np.isfinite(eye).all():
            raise ValueError("Expected a finite eye position")
        direction = (eye - samples) / self.size
        distance = np.linalg.norm(direction, axis=1)
        direction /= np.maximum(distance[:, None], 1.0e-30)
        # Start at the sample end and avoid distant-eye subtraction near the
        # endpoint triangle. A segment shorter than this offset is unobstructed.
        epsilon = 2.0e-6
        starts = (samples - self.origin) / self.size + epsilon * direction
        live = distance > epsilon
        visible = np.ones(len(samples), dtype=bool)
        if live.any():
            _, depth = self._cast(starts[live], direction[live])
            visible[live] = depth >= distance[live] - epsilon
        return visible

    def _cast(self, starts, rays):
        ids = np.full(len(rays), -1, dtype=np.int32)
        depth = np.full(len(rays), np.inf)
        for j in range(0, len(rays), 65536):
            rows = slice(j, j + 65536)
            if self.backend == "embree":
                result = self.scene.run(
                    np.ascontiguousarray(starts[rows], dtype=np.float32),
                    np.ascontiguousarray(rays[rows], dtype=np.float32),
                    query="INTERSECT",
                    output=1,
                )
                ids[rows] = result["primID"]
                depth[rows] = np.where(ids[rows] < 0, np.inf, result["tfar"])
            else:
                self._query(starts[rows], rays[rows], ids[rows], depth[rows])
        return ids, depth

    def _query(self, starts, rays, ids, depth):
        inv = np.divide(
            1.0, rays, out=np.full_like(rays, 1.0e30), where=np.abs(rays) > 1.0e-15
        )
        stack = [(self.root, np.arange(len(rays)))]
        while stack:
            node, rows = stack.pop()
            entry = (node.lower - starts[rows] - 1e-12) * inv[rows]
            end = (node.upper - starts[rows] + 1e-12) * inv[rows]
            near = np.maximum(np.minimum(entry, end).max(1), 0.0)
            far = np.minimum(np.maximum(entry, end).min(1), depth[rows])
            rows = rows[near <= far]
            if not len(rows):
                continue
            if node.children:
                stack.extend((child, rows) for child in node.children)
            else:
                hit, distance = _nearest(
                    starts[rows], rays[rows], self.triangles[node.leaves]
                )
                update = distance < depth[rows]
                ids[rows[update]] = node.leaves[hit[update]]
                depth[rows[update]] = distance[update]
