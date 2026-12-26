"""Coverage and cross-take sampling in the training cameras' angular domain."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def angular_weights(
    cameras: np.ndarray,
    train: Sequence[int],
    takes: Sequence,
    *,
    crossing: float = 0.0,
    width: float = 0.08,
    density_power: float = 0.65,
) -> np.ndarray:
    """Equal mass per trajectory, with extra weight where trajectories intersect.

    Kernels act on unit optical axes. Dwell frames share the mass of their
    neighborhood. The second distribution rewards proximity to a *different*
    trajectory. No validation camera participates, even as a density estimate.
    """
    ids = np.asarray(train)
    if (
        cameras.shape != (len(cameras), 4, 4)
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) == 0
        or len(np.unique(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= len(cameras)
        or np.shape(takes) != (len(cameras),)
    ):
        raise ValueError(
            "Expected calibrated views, unique training ids and one take per view"
        )
    if not (0 <= crossing < 1 and 0 < width <= 1 and 0 <= density_power <= 1):
        raise ValueError("Invalid angular sampling parameters")
    v = np.asarray(cameras[ids, 2, :3], dtype=float)
    norm = np.linalg.norm(v, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Invalid training camera directions")
    v /= norm[:, None]
    _, group = np.unique(np.asarray(takes)[ids], return_inverse=True)
    density = np.zeros(len(ids))
    proximity = np.zeros(len(ids))
    for lo in range(0, len(ids), 512):
        block = slice(lo, lo + 512)
        same = group[block, None] == group[None, :]
        distance = (1 - v[block] @ v.T).clip(min=0.0)
        density[block] = (np.exp(-distance / width**2) * same).sum(axis=1)
        nearest = np.where(same, np.inf, distance).min(axis=1)
        proximity[block] = np.exp(-nearest / (2 * width) ** 2)
    p = density ** (-density_power)
    p /= np.bincount(group, weights=p)[group]
    p /= p.sum()
    # Do not turn the nearest endpoints of disjoint trajectories into a seam.
    if crossing and proximity.max() > 0.05:
        overlap = p * proximity
        p = (1 - crossing) * p + crossing * overlap / overlap.sum()
    return p / p.sum()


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
