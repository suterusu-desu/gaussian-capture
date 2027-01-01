# SPDX-License-Identifier: MIT
"""Measured camera support for triangle patches or a projected point proxy."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .orbits import WORLD_UP, elevations, labels, training_indices, unit_up
from .rays import TriangleRays


@dataclass(frozen=True)
class Coverage:
    """Per-sample results, plus area-weighted summaries of overlapping regions.

    Rows follow triangle order for a mesh. Columns of visibility follow
    camera_ids, so the input calibration order is always recoverable.
    """

    samples: np.ndarray
    area: np.ndarray
    visibility: np.ndarray
    camera_ids: np.ndarray
    take_ids: np.ndarray
    elevation_deg: np.ndarray
    metrics: dict[str, np.ndarray]
    regions: dict[str, np.ndarray]
    summary: dict

    def save(self, path):
        """Write a non-pickled archive with an embedded JSON summary."""
        with Path(path).open("xb") as out:
            np.savez_compressed(
                out,
                samples=self.samples,
                area=self.area,
                visibility=self.visibility,
                camera_ids=self.camera_ids,
                take_ids=self.take_ids,
                elevation_deg=self.elevation_deg,
                region_names=np.asarray(list(self.regions), dtype=str),
                region_masks=np.stack(list(self.regions.values())),
                summary=np.asarray(json.dumps(self.summary, allow_nan=False)),
                **self.metrics,
            )


def _cameras(W, K, resolution, ids):
    w = np.asarray(W, dtype=float)
    k = np.asarray(K, dtype=float)
    if k.shape == (3, 3):
        k = np.broadcast_to(k, (len(w), 3, 3))
    if w.shape != (len(w), 4, 4) or k.shape != (len(w), 3, 3):
        raise ValueError("Expected world-to-camera transforms and pinhole intrinsics")
    w, k = w[ids], k[ids]
    rotations = w[:, :3, :3]
    if (
        not np.isfinite(w).all()
        or not np.isfinite(k).all()
        or not np.allclose(w[:, 3], [0.0, 0.0, 0.0, 1.0], atol=1.0e-5)
        or not np.allclose(
            rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1.0e-4
        )
        or np.any(np.linalg.det(rotations) <= 0)
        or not np.allclose(k[:, 2], [0.0, 0.0, 1.0], atol=1.0e-6)
        or np.any(k[:, (0, 1), (0, 1)] <= 0.0)
    ):
        raise ValueError("Expected calibrated rigid cameras and positive focal lengths")
    res = np.asarray(resolution)
    if res.shape != (2,) or res.dtype.kind not in "iu" or np.any(res < 1):
        raise ValueError("Expected resolution (width, height) in pixels")
    eyes = -np.einsum("nji,nj->ni", rotations, w[:, :3, 3])
    return w, k, res, eyes


def _project(points, view, intrinsics, resolution):
    xyz = points @ view[:3, :3].T + view[:3, 3]
    z = xyz[:, 2]
    uv = (xyz @ intrinsics[:2].T) / np.where(z[:, None] > 0.0, z[:, None], 1.0)
    inside = (z > 0.0) & (uv >= 0.0).all(1) & (uv < resolution).all(1)
    return uv, z, inside


def _observe(points, faces, w, k, resolution, eyes, incidence, backend, max_samples):
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected nonempty finite 3D points")
    if faces is not None:
        tester = TriangleRays(points, faces, backend)
        a, b, c = points[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        double = np.linalg.norm(normal, axis=1)
        if (double <= 0.0).any():
            raise ValueError("Degenerate surface triangle")
        normal /= double[:, None]
        area = double * 0.5
        samples = (a + b + c) / 3.0
        method = f"triangles-{tester.backend}"
        rows = np.arange(len(samples))
    else:
        if not isinstance(max_samples, int) or max_samples < 1:
            raise ValueError("Expected a positive point sample limit")
        rows = (
            np.linspace(0, len(points) - 1, min(max_samples, len(points)))
            .round()
            .astype(int)
        )
        samples = points[rows]
        normal = None
        area = np.ones(len(samples))
        method = "point-center-proxy"

    visible = np.zeros((len(samples), len(eyes)), dtype=bool)
    eligible = np.zeros(len(samples), dtype=np.int32)
    peak = np.full(len(samples), -1.0)
    for index, (view, lens, eye) in enumerate(zip(w, k, eyes, strict=True)):
        if normal is not None:
            _, _, inside = _project(samples, view, lens, resolution)
            delta = eye - samples
            length = np.linalg.norm(delta, axis=1)
            cosine = np.sum(normal * delta, axis=1) / np.maximum(length, 1.0e-30)
            allowed = inside & (cosine >= np.cos(np.deg2rad(incidence)))
            candidates = np.flatnonzero(allowed)
            good = candidates[tester.visible(eye, samples[candidates])]
            visible[good, index] = True
            peak[good] = np.maximum(peak[good], cosine[good])
            eligible += allowed
        else:
            # One sample per projected pixel, without guessing normals or opacity.
            uv, z, inside = _project(points, view, lens, resolution)
            index_xy = np.floor(uv[inside]).astype(np.int64)
            cells = index_xy[:, 1] * int(resolution[0]) + index_xy[:, 0]
            _, inverse = np.unique(cells, return_inverse=True)
            nearest = np.full(int(inverse.max(initial=-1)) + 1, np.inf)
            np.minimum.at(nearest, inverse, z[inside])
            front = np.zeros(len(points), dtype=bool)
            front[inside] = z[inside] <= nearest[inverse]
            visible[:, index] = front[rows]
            eligible += inside[rows]
    metrics = {
        "sample_ids": rows,
        "observations": visible.sum(1, dtype=np.int32),
        "eligible": eligible,
        "best_incidence_deg": np.where(
            peak >= 0.0, np.rad2deg(np.arccos(np.clip(peak, -1.0, 1.0))), np.nan
        ),
    }
    return samples, normal, area, visible, method, metrics


def _pair_angles(rays, valid):
    # A nearly opposite pair has a large span but parallel triangulation lines.
    # Keep the maximum acute angle as well as the maximum directed angle.
    minimum = np.ones(len(rays))
    absolute = np.ones(len(rays))
    for start in range(0, rays.shape[1], 256):
        width = slice(start, start + 256)
        for end in range(start, rays.shape[1], 256):
            height = slice(end, end + 256)
            cosine = rays[:, width] @ rays[:, height].transpose(0, 2, 1)
            usable = valid[:, width, None] & valid[:, None, height]
            cosine[~usable] = 1.0
            minimum = np.minimum(minimum, cosine.min((1, 2)))
            absolute = np.minimum(absolute, np.abs(cosine).min((1, 2)))
    return np.rad2deg(np.arccos(minimum.clip(-1.0, 1.0))), np.rad2deg(
        np.arccos(absolute)
    )


def _azimuth_span(headings, valid):
    """Smallest circular arc containing all headings per row, including wraparound."""
    first = np.where(valid, headings, np.inf).min(1)
    first = np.where(np.isfinite(first), first, 0.0)
    ordered = np.sort(np.where(valid, headings, first[:, None]), axis=1)
    gaps = np.diff(ordered, axis=1, append=first[:, None] + 360.0)
    return np.maximum(0.0, 360.0 - gaps.max(1))


def _angles(samples, eyes, visible, up, normals, incidence):
    n = len(samples)
    low = np.full(n, -90.0)
    high = np.full(n, 90.0)
    if normals is not None:
        tilt = np.rad2deg(np.arcsin((normals @ up).clip(-1.0, 1.0)))
        low = np.maximum(low, tilt - incidence)
        high = np.minimum(high, tilt + incidence)
    minimum = np.full(n, np.nan)
    maximum = np.full(n, np.nan)
    largest = high - low
    angle = np.zeros(n)
    parallax = np.zeros(n)
    low_views = np.zeros(n, np.int32)
    high_views = np.zeros(n, np.int32)
    low_azimuth = np.zeros(n)
    high_azimuth = np.zeros(n)
    horizontal = np.cross(up, np.eye(3)[np.abs(up).argmin()])
    horizontal /= np.linalg.norm(horizontal)
    lateral = np.cross(up, horizontal)
    counts = visible.sum(axis=1)
    # Group similar lengths so the pairwise calculation needs little padding.
    order = np.argsort(counts)
    order = order[counts[order] > 0]
    for start in range(0, len(order), 32):
        batch = order[start : start + 32]
        use = visible[batch]
        size = counts[batch].max()
        col = np.argsort(~use, axis=1, kind="stable")[:, :size]
        valid = np.arange(size) < counts[batch, None]
        rays = eyes[col] - samples[batch, None]
        rays /= np.maximum(np.linalg.norm(rays, axis=2, keepdims=True), 1.0e-30)
        elevation = np.rad2deg(np.arcsin((rays @ up).clip(-1.0, 1.0)))
        below = valid & (elevation <= -15.0)
        above = valid & (elevation >= 15.0)
        low_views[batch] = below.sum(1)
        high_views[batch] = above.sum(1)
        # A vertical sweep can cover extreme elevations from only one side.
        heading = np.rad2deg(np.arctan2(rays @ lateral, rays @ horizontal))
        defined = np.abs(elevation) < 90.0 - 1.0e-5
        low_azimuth[batch] = _azimuth_span(heading, below & defined)
        high_azimuth[batch] = _azimuth_span(heading, above & defined)
        minimum[batch] = np.where(valid, elevation, np.inf).min(1)
        maximum[batch] = np.where(valid, elevation, -np.inf).max(1)
        slots = np.where(valid, elevation, high[batch, None])
        gaps = np.diff(np.sort(np.c_[low[batch], slots, high[batch]], axis=1), axis=1)
        largest[batch] = gaps.max(1)
        angle[batch], parallax[batch] = _pair_angles(rays, valid)
    angle[counts < 2] = parallax[counts < 2] = 0.0
    return {
        "angular_span_deg": angle,
        "parallax_deg": parallax,
        "min_elevation_deg": minimum,
        "max_elevation_deg": maximum,
        "elevation_span_deg": np.nan_to_num(maximum - minimum),
        "elevation_gap_deg": largest,
        "low_views": low_views,
        "high_views": high_views,
        "low_azimuth_span_deg": low_azimuth,
        "high_azimuth_span_deg": high_azimuth,
    }


def _regions(regions, n):
    result = {"all": np.ones(n, bool)}
    if regions is not None:
        for name, mask in regions.items():
            m = np.asarray(mask)
            if not isinstance(name, str) or not name.strip() or name in result:
                raise ValueError("Expected unique region names distinct from 'all'")
            if m.shape != (n,) or m.dtype != bool or not m.any():
                raise ValueError(f"Expected a nonempty Boolean sample mask for {name}")
            result[name] = m
    return result


def _summarize(weights, metrics, masks, min_parallax, min_elevation, min_azimuth):
    out = {}
    for name, mask in masks.items():
        w = weights[mask]
        total = float(w.sum())

        def fraction(condition, mask=mask, w=w, total=total):
            return float(w[condition[mask]].sum() / total)

        summary = {
            "samples": int(mask.sum()),
            "support": total,
            "unseen": fraction(metrics["observations"] == 0),
            "single_take_or_less": fraction(metrics["take_count"] < 2),
            "weak_parallax": fraction(metrics["parallax_deg"] < min_parallax),
            "narrow_elevation": fraction(metrics["elevation_span_deg"] < min_elevation),
            "no_low": fraction(metrics["low_views"] == 0),
            "no_high": fraction(metrics["high_views"] == 0),
            "narrow_low_azimuth": fraction(
                metrics["low_azimuth_span_deg"] < min_azimuth
            ),
            "narrow_high_azimuth": fraction(
                metrics["high_azimuth_span_deg"] < min_azimuth
            ),
        }
        for key in (
            "observations",
            "parallax_deg",
            "elevation_span_deg",
            "elevation_gap_deg",
            "low_azimuth_span_deg",
            "high_azimuth_span_deg",
        ):
            values = metrics[key][mask]
            idx = np.argsort(values)
            i = np.searchsorted(w[idx].cumsum(), 0.5 * total)
            summary["median_" + key] = float(values[idx[i]])
        out[name] = summary
    return out


def audit_cameras(
    W,
    K,
    resolution,
    vertices,
    triangles=None,
    *,
    train=None,
    takes=None,
    up=WORLD_UP,
    regions: Mapping[str, np.ndarray] | None = None,
    max_incidence=80.0,
    min_parallax=10.0,
    min_elevation=12.0,
    min_azimuth=30.0,
    backend="auto",
    max_samples=8192,
) -> Coverage:
    """Count visible calibrated views and measure usable baselines at each patch.

    Triangle centroids require front incidence, a projected pixel inside the
    image and an unoccluded segment through the supplied surface. Without
    triangles, nearest projected centers provide a coarser diagnostic only.
    Coordinates, areas and the up vector must refer to the same world frame.
    """
    if not (
        0 < max_incidence <= 90
        and 0 < min_parallax <= 90
        and 0 < min_elevation <= 180
        and 0 < min_azimuth < 360
    ):
        raise ValueError("Invalid coverage thresholds in degrees")
    ids = training_indices(len(W), {}, train)
    paths = labels(takes, len(W))[ids]
    up = unit_up(up)
    w, k, res, eyes = _cameras(W, K, resolution, ids)
    points = np.asarray(vertices, dtype=float)
    faces = None if triangles is None else np.asarray(triangles)
    samples, normals, area, visible, method, metrics = _observe(
        points, faces, w, k, res, eyes, max_incidence, backend, max_samples
    )
    if faces is None and regions is not None:
        regions = {
            name: mask[metrics["sample_ids"]]
            for name, mask in _regions(regions, len(points)).items()
            if name != "all"
        }
    masks = _regions(regions, len(samples))
    metrics.update(_angles(samples, eyes, visible, up, normals, max_incidence))
    unique = list(dict.fromkeys(paths.tolist()))
    metrics["take_count"] = sum(
        visible[:, paths == label].any(1).astype(np.int32) for label in unique
    )
    angles = elevations(w, up)
    summary = {
        "method": method,
        "weighting": "surface area" if faces is not None else "sample count",
        "views": len(ids),
        "takes": [
            {
                "id": label,
                "views": int((paths == label).sum()),
                "min_elevation_deg": float(angles[paths == label].min()),
                "max_elevation_deg": float(angles[paths == label].max()),
            }
            for label in unique
        ],
        "up": up.tolist(),
        "max_incidence_deg": float(max_incidence) if faces is not None else None,
        "min_parallax_deg": float(min_parallax),
        "min_elevation_span_deg": float(min_elevation),
        "min_azimuth_span_deg": float(min_azimuth),
        "regions": _summarize(
            area, metrics, masks, min_parallax, min_elevation, min_azimuth
        ),
    }
    return Coverage(samples, area, visible, ids, paths, angles, metrics, masks, summary)


def audit_bundle(
    bundle, vertices=None, triangles=None, *, train=None, up=None, **kwargs
) -> Coverage:
    """Audit a registered surface or the bundle's splat centers, using training poses."""
    ids = training_indices(bundle.num_views, bundle.splits, train)
    if vertices is None:
        if triangles is not None:
            raise ValueError("Supply vertices with surface triangles")
        vertices = bundle.splats["x"]
    return audit_cameras(
        bundle.W,
        bundle.K,
        bundle.resolution,
        vertices,
        triangles,
        train=ids,
        takes=bundle.take_ids,
        up=bundle.world_up if up is None else up,
        **kwargs,
    )


def _surface(path):
    with np.load(path, allow_pickle=False) as data:
        if "vertices" not in data or "triangles" not in data:
            raise ValueError(
                "A surface needs vertices and triangles in camera world coordinates"
            )
        vertices, triangles = data["vertices"], data["triangles"]
        regions = None
        if "region_names" in data or "region_masks" in data:
            if "region_names" not in data or "region_masks" not in data:
                raise ValueError("Supply both region_names and region_masks")
            names, masks = data["region_names"], data["region_masks"]
            if (
                names.ndim != 1
                or names.dtype.kind != "U"
                or len(set(names)) != len(names)
                or masks.shape != (len(names), len(triangles))
            ):
                raise ValueError("Expected unique region names and one mask per region")
            regions = dict(zip(names.tolist(), masks, strict=True))
    return vertices, triangles, regions


def audit_path(
    source, surface=None, *, resolution=None, up=None, split="train", **kwargs
):
    """Audit an existing scene archive or bundle without decoding photographs."""
    if split not in ("train", "all"):
        raise ValueError("Expected train or all cameras")
    if Path(source).is_dir():
        from .bundle import read_bundle

        bundle = read_bundle(source)
        W, K, takes = bundle.W, bundle.K, bundle.take_ids
        stored, axis = bundle.resolution, bundle.world_up
        splits = bundle.splits
        points = bundle.splats["x"] if surface is None else None
    else:
        with np.load(source, allow_pickle=False) as data:
            if "W" not in data or "K" not in data:
                raise ValueError("Expected calibrated scene with W and K")
            W, K, takes = data["W"], data["K"], data.get("take_ids")
            stored, axis = data.get("resolution"), data.get("world_up", WORLD_UP)
            splits = {key: data[key] for key in ("train", "val", "test") if key in data}
            points = (
                data.get("p" if "p" in data else "xyz") if surface is None else None
            )
    if (
        resolution is not None
        and stored is not None
        and not np.array_equal(stored, resolution)
    ):
        raise ValueError("Resolution differs from the stored calibration")
    if resolution is None and stored is None:
        raise ValueError("Provide resolution (width, height) for this calibration")
    ids = training_indices(len(W), splits) if split == "train" else None
    if surface is not None:
        points, faces, regions = _surface(surface)
    else:
        if points is None:
            raise ValueError("Provide a surface for a scene without a point cloud")
        faces, regions = None, None
    result = audit_cameras(
        W,
        K,
        stored if resolution is None else resolution,
        points,
        faces,
        up=axis if up is None else up,
        takes=takes,
        train=ids,
        regions=regions,
        **kwargs,
    )
    result.summary["split"] = split
    if not Path(source).is_dir():
        from .dense_evidence import audit

        with np.load(source, allow_pickle=False) as data:
            measurements = audit(
                data, result.camera_ids, points, faces, kwargs.get("backend", "auto")
            )
        if measurements is not None:
            result.summary["registration"] = measurements
    return result
