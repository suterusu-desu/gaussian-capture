"""Coverage and cross-take sampling in the training cameras' angular domain."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .orbits import WORLD_UP, directions, labels, training_indices, unit_up


def _crossings(axes, rows, base, width):
    """Allocate one vote per overlapping pair, without weighting distant endpoints."""
    extra = np.zeros_like(base)
    for k, left in enumerate(rows):
        for right in rows[k + 1 :]:
            nearest_left = np.empty(len(left))
            nearest_right = np.full(len(right), np.inf)
            for start in range(0, len(left), 512):
                part = slice(start, start + 512)
                distance = (1.0 - axes[left[part]] @ axes[right].T).clip(min=0.0)
                nearest_left[part] = distance.min(1)
                np.minimum(nearest_right, distance.min(0), out=nearest_right)
            proximity = np.exp(-np.r_[nearest_left, nearest_right] / (2 * width) ** 2)
            if proximity.max() <= 0.05:
                continue
            pair = np.r_[left, right]
            vote = base[pair] * proximity
            extra[pair] += vote / vote.sum()
    return extra / extra.sum() if extra.any() else base


def angular_weights(
    cameras: np.ndarray,
    train: Sequence[int],
    takes: Sequence,
    *,
    crossing: float = 0.0,
    elevation: float = 0.0,
    up: Sequence[float] = WORLD_UP,
    width: float = 0.08,
    density_power: float = 0.65,
) -> np.ndarray:
    """Probabilities in training-row order, independent of every reserved camera.

    Dwell frames share mass within each trajectory. The base gives each take
    equal weight. Elevation balancing discounts redundant height bands using
    the base-weighted angular density, then crossing adds an equal mixture of
    the genuinely overlapping take pairs. Kernel width is in radians.
    """
    if not (
        0 <= crossing < 1
        and 0 <= elevation <= 1
        and np.sqrt(np.finfo(float).tiny) <= width <= 1
        and 0 <= density_power <= 1
    ):
        raise ValueError("Invalid angular sampling parameters")
    ids = training_indices(len(cameras), {}, train)
    v = directions(np.asarray(cameras)[ids])
    angle = np.arcsin(np.clip(v @ unit_up(up), -1.0, 1.0))
    _, group = np.unique(labels(takes, len(cameras))[ids], return_inverse=True)
    rows = [np.flatnonzero(group == i) for i in range(int(group.max()) + 1)]
    density = np.empty(len(ids))
    for take in rows:
        for start in range(0, len(take), 512):
            block = take[start : start + 512]
            distance = (1.0 - v[block] @ v[take].T).clip(min=0.0)
            # Round-off must never erase a view's own contribution.
            np.fill_diagonal(distance[:, start:], 0.0)
            density[block] = np.exp(-distance / width**2).sum(axis=1)
    p = density ** (-density_power)
    p /= np.bincount(group, weights=p)[group]
    p /= p.sum()
    if elevation:
        vertical = np.empty_like(p)
        for start in range(0, len(ids), 512):
            part = slice(start, start + 512)
            delta = (angle[part, None] - angle) / width
            vertical[part] = np.exp(-0.5 * delta**2) @ p
        balanced = p / vertical
        p = (1 - elevation) * p + elevation * balanced / balanced.sum()
    if crossing and len(rows) > 1:
        p = (1 - crossing) * p + crossing * _crossings(v, rows, p, width)
    return p / p.sum()


def bundle_weights(bundle, train=None, *, crossing=None, elevation=None) -> np.ndarray:
    """Use a calibrated bundle's own up vector, paths and split by default.

    An explicit subset retains the caller's ordering. Explicit zero for either
    weight disables that contribution regardless of the recorded defaults.
    """
    ids = training_indices(bundle.num_views, bundle.splits, train)
    meta = bundle.manifest.get("metadata", {})
    if crossing is None:
        crossing = meta.get("crossing") or 0.0
    if elevation is None:
        elevation = meta.get("elevation_weight", 0.0)
    return angular_weights(
        bundle.W,
        ids,
        bundle.take_ids,
        crossing=crossing,
        elevation=elevation,
        up=bundle.world_up,
    )


def draw_epoch(ids, rng, weights=None):
    """Stratified draws with one shared random offset and a shuffled presentation order."""
    if weights is None:
        return rng.permutation(ids)
    p = np.asarray(weights, dtype=float)
    if (
        p.shape != (len(ids),)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or p.sum() <= 0
    ):
        raise ValueError("Invalid training weights")
    cumulative = p.cumsum()
    bins = (np.arange(len(ids)) + rng.random()) * (cumulative[-1] / len(ids))
    rows = np.searchsorted(cumulative, bins, side="right").clip(max=len(ids) - 1)
    return rng.permutation(np.asarray(ids)[rows])
