# SPDX-License-Identifier: MIT
"""Camera paths and their measured elevations in a calibrated coordinate frame."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

WORLD_UP = (0.0, -1.0, 0.0)


def unit_up(up=WORLD_UP) -> np.ndarray:
    """Unit world-space vertical. The default assumes OpenCV axes."""
    v = np.asarray(up, dtype=float)
    if (
        v.shape != (3,)
        or not np.isfinite(v).all()
        or not 1e-12 < np.linalg.norm(v) < np.inf
    ):
        raise ValueError("Expected a nonzero world-up vector")
    return v / np.linalg.norm(v)


def directions(cameras: np.ndarray) -> np.ndarray:
    """Unit reverse optical axes, pointing from the subject toward each camera."""
    w = np.asarray(cameras)
    if w.ndim != 3 or w.shape[1:] != (4, 4) or not len(w):
        raise ValueError("Expected calibrated camera matrices (N, 4, 4)")
    v = np.asarray(w[:, 2, :3], dtype=float)
    norm = np.linalg.norm(v, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Invalid camera directions")
    return -v / norm[:, None]


def elevations(cameras: np.ndarray, up=WORLD_UP) -> np.ndarray:
    """Signed optical elevation in degrees. Positive cameras look downward."""
    return np.rad2deg(np.arcsin(np.clip(directions(cameras) @ unit_up(up), -1.0, 1.0)))


def labels(values: Sequence | None, count: int) -> np.ndarray:
    """Preserve sparse integer IDs and descriptive string labels without truncation."""
    if values is None:
        return np.zeros(count, dtype=np.int64)
    values = np.asarray(values, dtype=object)
    if values.shape != (count,):
        raise ValueError("Expected one take label per view")
    if all(isinstance(x, (str, np.str_)) and x.strip() for x in values):
        return np.asarray(values.tolist(), dtype=str)
    if all(
        isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))
        for x in values
    ):
        try:
            return values.astype(np.int64)
        except OverflowError as exc:
            raise ValueError("Expected 64-bit take IDs") from exc
    raise ValueError("Take IDs must be integers or nonempty strings of one type")


def training_indices(count: int, splits: Mapping, train=None) -> np.ndarray:
    """Choose a unique subset of the training rows. No splits means all cameras."""
    if splits and "train" not in splits:
        raise ValueError("A split capture needs explicit training views")
    declared = np.asarray(splits.get("train", np.arange(count)))
    ids = declared if train is None else np.asarray(train)
    for rows in (declared, ids):
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or not len(rows)
            or rows.min() < 0
            or rows.max() >= count
            or len(np.unique(rows)) != len(rows)
        ):
            raise ValueError("Expected nonempty unique training indices")
    if not np.isin(ids, declared).all():
        raise ValueError("Requested cameras include reserved views")
    for name, other in splits.items():
        if name != "train" and np.intersect1d(declared, other).size:
            raise ValueError("Training views overlap a reserved split")
    return ids


def orbit_metadata(cameras, takes, *, up=WORLD_UP, names=None, elevation=0.0):
    """Describe trajectories in encounter order. Labels identify rows even when interleaved."""
    if not 0 <= elevation <= 1:
        raise ValueError("Expected elevation weight in [0, 1]")
    labels_by_view = labels(takes, len(cameras))
    angles = elevations(cameras, up)
    order = list(dict.fromkeys(labels_by_view.tolist()))
    names = [str(x) for x in order] if names is None else list(names)
    if len(names) != len(order) or not all(
        isinstance(x, str) and x.strip() for x in names
    ):
        raise ValueError("Expected one nonempty name per take, in first-view order")
    records = []
    for key, name in zip(order, names, strict=True):
        subset = angles[labels_by_view == key]
        records.append(
            {
                "id": key,
                "name": name,
                "views": len(subset),
                "elevation_range_deg": [float(subset.min()), float(subset.max())],
            }
        )
    return {
        "take_ids": labels_by_view.tolist(),
        "takes": records,
        "world_up": unit_up(up).tolist(),
        "elevation_deg": angles.tolist(),
        "elevation_weight": float(elevation),
    }


def check_orbits(cameras, metadata):
    """Validate declared orbit fields while accepting older manifests without them."""
    if not isinstance(metadata, dict):
        raise TypeError("Expected metadata to be an object")
    if "take_ids" in metadata:
        labels(metadata["take_ids"], len(cameras))
    if "world_up" in metadata:
        unit_up(metadata["world_up"])
    for key in ("crossing", "elevation_weight"):
        value = metadata.get(key)
        if value is None and key == "crossing":
            continue
        if key in metadata and (
            type(value) not in (int, float)
            or not 0 <= value <= 1
            or (key == "crossing" and value == 1)
        ):
            raise ValueError(f"Invalid {key} weight")
    if "elevation_deg" not in metadata:
        return
    expected = orbit_metadata(
        cameras, metadata.get("take_ids"), up=metadata.get("world_up", WORLD_UP)
    )
    angle = np.asarray(metadata["elevation_deg"], dtype=float)
    if angle.shape != (len(cameras),) or not np.allclose(
        angle, expected["elevation_deg"], rtol=0.0, atol=1.0e-4
    ):
        raise ValueError("Stored elevation does not match camera orientation")
    if "takes" not in metadata:
        return
    actual = metadata["takes"]
    if not isinstance(actual, list) or len(actual) != len(expected["takes"]):
        raise ValueError("Expected metadata for each distinct take")
    for given, reference in zip(actual, expected["takes"], strict=True):
        if (
            not isinstance(given, dict)
            or given.get("id") != reference["id"]
            or type(given.get("id")) is not type(reference["id"])
            or type(given.get("views")) is not int
            or given["views"] != reference["views"]
            or not isinstance(given.get("name"), str)
            or not given["name"].strip()
        ):
            raise ValueError("Inconsistent take name, id or view count")
        bounds = np.asarray(given.get("elevation_range_deg"), dtype=float)
        if bounds.shape != (2,) or not np.allclose(
            bounds, reference["elevation_range_deg"], rtol=0.0, atol=1.0e-4
        ):
            raise ValueError("Stored elevation range does not match take")
