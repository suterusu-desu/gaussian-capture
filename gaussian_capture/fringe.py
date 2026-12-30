# SPDX-License-Identifier: MIT
"""Conservative removal of pale backing captured as foreground detail."""

from __future__ import annotations

import numpy as np

from ._observations import Observer
from .alignment import check_images
from .orbits import training_indices


def _ramp(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def _evidence(photo, plate, matte):
    """Exterior continuity distinguishes a flat plate from bright foreground."""
    import cv2

    error = np.max(np.abs(photo - plate), axis=2)
    if matte is None:
        # Only count low-contrast regions connected to a sensor boundary.
        # A neutral highlight inside an object is not exterior evidence.
        _, labels = cv2.connectedComponents((error < 0.15).astype("u1"), connectivity=8)
        border = np.r_[labels[0], labels[-1], labels[1:-1, 0], labels[1:-1, -1]]
        outside = (labels != 0) & np.isin(labels, np.unique(border))
        clear = outside * _ramp((0.13 - error) / 0.09)
    else:
        clear = _ramp((0.30 - matte / 255.0) / 0.25)
    dark = _ramp((plate.mean() - photo.mean(axis=2) - 0.12) / 0.24)
    return np.stack((np.ones_like(clear), clear, dark * (1 - clear)), axis=2).astype(
        "f"
    )


def clean_fringe(
    bundle, frames, *, mattes=None, background=None, device="cpu", observer=None
):
    """Return physically filtered splat arrays and aligned exposure evidence.

    Require repeated exterior observations *and* foreground crossings where
    reducing opacity would improve measured RGB. A candidate must be flat or
    filamentary and emit a pale, low-chroma colour in its actual visible rays.
    Never infer material from a partition label or from DC alone.
    """
    from .backing import plate_color

    train = training_indices(bundle.num_views, bundle.splits)
    check_images(bundle, frames)
    if len(train) < 3:
        raise ValueError("Fringe cleanup needs at least three training views")
    if mattes is not None and (
        mattes.shape != frames.shape[:3] or mattes.dtype != np.uint8
    ):
        raise ValueError("Expected uint8 foreground mattes (views, height, width)")
    if background is not None:
        background = np.asarray(background, dtype=np.float32)
        if (
            background.shape != (3,)
            or not np.isfinite(background).all()
            or background.min() < 0.5
            or background.max() > 1
            or np.ptp(background) > 0.1
        ):
            raise ValueError("Expected a pale neutral plate RGB in [0, 1]")
    observe = observer if observer is not None else Observer(bundle, device=device)
    cloud = bundle.splats
    n = bundle.num_splats
    if n > 2**24:
        raise ValueError("Source indices must be exactly representable in the bundle")
    if {"source_index", "fringe_views", "fringe_fraction"} & set(cloud):
        raise ValueError("Use the original volume before fringe cleanup")
    total, exterior, neutral, crossing, benefit, count, helped = np.zeros((7, n))
    direction = np.zeros((n, 3))
    for j in train:
        frame = frames[j]
        plate = plate_color(frame) if background is None else background
        photo = frame.astype("f") / 255
        probes = _evidence(photo, plate, None if mattes is None else mattes[j])
        w = bundle.W[j]
        shot = observe(
            w,
            bundle.K[j],
            bundle.resolution,
            probes=probes,
            target=photo,
            background=plate,
        )
        mass, clear, dark = shot.votes.T
        # A very broad footprint in one exposure cannot outvote all the
        # smaller projections. The visibility operator includes every splat.
        balance = 1 / (1 + 0.49 * mass)
        seen = mass > 0.01
        weight = balance * mass
        light = shot.radiance
        intensity = _ramp((light.mean(axis=1) / plate.mean() - 0.65) / 0.27)
        pale = intensity * _ramp((0.23 - np.ptp(light, axis=1)) / 0.16)
        total += weight
        exterior += balance * clear
        neutral += weight * pale
        crossing += balance * dark * pale
        benefit += balance * shot.opacity_gradient
        count += seen
        helped += seen & (dark > 0.04 * mass) & (shot.opacity_gradient > 0.001 * mass)
        direction += weight[:, None] * w[2, :3]
    denom = np.maximum(total, 1e-9)
    # Repeated copies of a single view cannot prove a silhouette crossing.
    spread = np.linalg.norm(direction, axis=1) / denom
    axis = np.sort(cloud["s"], axis=1)
    shape = axis[:, 2] >= 2.5 * axis[:, 0]
    remove = (
        shape
        & (cloud["o"].reshape(-1) < 0.8)
        & (count >= 3)
        & (spread < np.cos(np.deg2rad(2.0)))
        & (neutral > 0.80 * denom)
        & (exterior > 0.51 * denom)
        & (crossing > 0.018 * denom)
        & (helped >= 2)
        & (benefit > 0.0001 * denom)
    )
    if remove.all():
        raise ValueError("No foreground left after fringe cleanup")
    result = {key: value[~remove] for key, value in cloud.items()}
    result["source_index"] = np.flatnonzero(~remove).astype(np.float32)
    result["fringe_views"] = count[~remove].astype(np.float32)
    result["fringe_fraction"] = np.clip(exterior / denom, 0, 1)[~remove].astype(
        np.float32
    )
    return result
