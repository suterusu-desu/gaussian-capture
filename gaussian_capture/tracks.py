"""Bidirectional subpixel tracks for refining an existing calibrated reconstruction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _project(world, w, k):
    camera = world @ w[:3, :3].T + w[:3, 3]
    image = camera @ k.T
    return image[:, :2] / image[:, 2:].clip(1e-6), camera[:, 2]


def _visible_seeds(world, w, k, width, height, radius):
    """Splat the front depth conservatively to avoid locking a corner to the back wall."""
    import cv2

    uv, z = _project(world, w, k)
    x, y = np.floor(uv).astype(np.int64).T
    valid = (z > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    idx = np.flatnonzero(valid)
    depth = np.full((height, width), np.inf, np.float32)
    np.minimum.at(depth, (y[idx], x[idx]), z[idx])
    window = 2 * radius + 1
    front = cv2.erode(depth, np.ones((window, window), np.uint8))
    return uv, idx[z[idx] <= front[y[idx], x[idx]] + radius * z[idx] / k[0, 0]]


def calibrated_tracks(
    frames: np.ndarray,
    W: np.ndarray,
    K: np.ndarray,
    points_mm: np.ndarray,
    train: Sequence[int],
    *,
    take_ids: Sequence[int] | None = None,
    stride: int = 4,
    max_features: int = 250,
    neighbors: int = 10,
    max_angle: float = 20.0,
    radius_px: int = 3,
    max_round_trip: float = 0.65,
    max_residual: float = 12.0,
    min_views: int = 3,
) -> dict[str, np.ndarray]:
    """Track visible texture across same- and cross-take neighbors, using only training pixels.

    The 3D seeds initialize patch search. The returned pixel observations are
    detected corners and bidirectionally verified optical flow in pixel-centre
    coordinates (+0.5), never projections copied from the input cameras.
    Camera indices in the result refer to the original full capture.
    """
    import cv2
    from scipy.spatial import cKDTree

    ids = np.asarray(train)
    xyz = np.asarray(points_mm, dtype=np.float32)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) < min_views
        or len(np.unique(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= len(W)
    ):
        raise ValueError("Expected unique in-range training indices")
    if (
        W.shape != (len(frames), 4, 4)
        or K.shape != (len(frames), 3, 3)
        or frames.ndim != 4
        or frames.shape[-1] != 3
        or frames.dtype != np.uint8
        or xyz.ndim != 2
        or xyz.shape[1] != 3
        or not len(xyz)
        or not np.isfinite(xyz).all()
        or not np.isfinite(W[ids]).all()
        or not np.isfinite(K[ids]).all()
        or (K[ids, 0, 0] <= 0).any()
    ):
        raise ValueError("Expected calibrated RGB frames and finite (N,3) seed points")
    if (
        min_views < 2
        or neighbors < min_views - 1
        or min(stride, max_features, radius_px, max_residual, max_round_trip) <= 0
        or not 0 < max_angle <= 180
    ):
        raise ValueError("Invalid patch search parameters")
    takes = np.zeros(len(frames), int) if take_ids is None else np.asarray(take_ids)
    if takes.shape != (len(frames),):
        raise ValueError("Expected one take label per frame")
    height, width = frames.shape[1:3]
    gray = {j: cv2.cvtColor(frames[j], cv2.COLOR_RGB2GRAY) for j in ids}
    optics = {
        "winSize": (15, 15),
        "maxLevel": 2,
        "flags": cv2.OPTFLOW_USE_INITIAL_FLOW,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 18, 0.01),
    }
    points, views, obs, labels = [], [], [], []
    for j in ids[::stride]:
        corners = cv2.goodFeaturesToTrack(
            gray[j],
            maxCorners=max_features,
            qualityLevel=0.002,
            minDistance=6,
            blockSize=5,
        )
        if corners is None:
            continue
        uv, front = _visible_seeds(xyz, W[j], K[j], width, height, radius_px)
        if not len(front):
            continue
        xy = corners[:, 0] + 0.5
        dist, near = cKDTree(uv[front]).query(xy, k=1)
        keep = dist < radius_px
        if not keep.any():
            continue
        # Unproject observed pixels at seed depth, eliminating initial lateral bias.
        centers = xy[keep]
        z = xyz[front[near[keep]]] @ W[j, 2, :3] + W[j, 2, 3]
        rays = np.column_stack((centers, np.ones(len(centers)))) @ np.linalg.inv(K[j]).T
        world = (rays * z[:, None] - W[j, :3, 3]) @ W[j, :3, :3]
        p = np.ascontiguousarray(centers - 0.5, dtype=np.float32)
        cos = W[ids, 2, :3] @ W[j, 2, :3]
        choice = (cos >= np.cos(np.deg2rad(max_angle))) & (ids != j)
        # Sample across the local angular range. A burst of repeated frames
        # should not crowd out the less frequent crossing trajectory.
        groups = np.unique(takes[ids[choice]])
        traces = [(j, np.ones(len(p), bool), centers)]
        for take in groups:
            ix = np.flatnonzero(choice & (takes[ids] == take))
            order = ix[np.argsort(-cos[ix], kind="stable")]
            selected = (
                np.linspace(0, len(ix) - 1, min(neighbors, len(ix))).round().astype(int)
            )
            for v in ids[order[selected]]:
                projected, depth = _project(world, W[v], K[v])
                init = np.asarray(projected - 0.5, dtype=np.float32, order="C")
                q, good, err = cv2.calcOpticalFlowPyrLK(
                    gray[j], gray[v], p, init.copy(), **optics
                )
                back, rev, _ = cv2.calcOpticalFlowPyrLK(
                    gray[v], gray[j], q, p.copy(), **optics
                )
                ok = (depth > 0) & (good[:, 0] != 0) & (rev[:, 0] != 0)
                ok &= np.linalg.norm(back - p, axis=1) < max_round_trip
                ok &= np.linalg.norm(q - init, axis=1) < max_residual
                ok &= (q >= 2).all(1) & (q < [width - 2, height - 2]).all(1)
                ok &= err[:, 0] < 18
                traces.append((v, ok, q + 0.5))
        used = np.sum([k for _, k, _ in traces], axis=0) >= min_views
        if not used.any():
            continue
        idx = sum(map(len, points)) + np.cumsum(used) - 1
        points.append(world[used])
        for v, ok, loc in traces:
            rows = ok & used
            views.append(np.full(rows.sum(), v, dtype=np.int64))
            labels.append(idx[rows])
            obs.append(loc[rows])
    if not points:
        raise ValueError("No bidirectionally consistent tracks")
    return {
        "points_3d": np.concatenate(points),
        "obs_point": np.concatenate(labels),
        "obs_view": np.concatenate(views),
        "obs_xy": np.concatenate(obs),
    }
