"""Put a solid subject from a pale studio onto another flat backdrop.

Refinement with `--photos` compares both pictures and learns from them how
opaque every ray is. This works for skin, clothes and objects, whose outline is
one sharp edge. Loose hair needs a real matte.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy import ndimage

from .backing import plate_color


def coverage(photo, *, threshold=0.055, band=3.0):
    """Opacity of each pixel of a uint8 RGB photograph, and the plate behind it."""
    image = np.asarray(photo, np.float32) / 255
    flat = plate_color(np.asarray(photo))
    inside = np.abs(image - flat).max(-1) > threshold
    inside = ndimage.binary_opening(inside, iterations=2)
    label, count = ndimage.label(inside)
    if not count:
        raise ValueError("No subject in front of the plate")
    inside = label == 1 + np.argmax(np.bincount(label.ravel())[1:])
    inside = ndimage.binary_fill_holes(inside)
    # Shade of the backdrop, continued under the subject.
    away = (~ndimage.binary_dilation(inside, iterations=int(band) + 2)).astype(np.float32)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 24)
    plate = (blur(image * away[..., None]) + 1e-3 * flat) / (blur(away)[..., None] + 1e-3)
    # Along the edge, unmix the plate from the nearest color that is surely skin.
    depth = ndimage.distance_transform_edt(inside)
    core = depth > band
    _, (row, column) = ndimage.distance_transform_edt(~core, return_indices=True)
    solid = cv2.blur(image, (3, 3))[row, column]
    way = solid - plate
    alpha = ((image - plate) * way).sum(-1) / np.maximum((way**2).sum(-1), 0.004)
    beyond = ndimage.distance_transform_edt(~inside) > band
    alpha = np.where(core, 1, np.where(beyond, 0, alpha.clip(0, 1)))
    return alpha.astype(np.float32), plate


def on_backdrop(photo, background, **options):
    alpha, plate = coverage(photo, **options)
    rest = (1 - alpha)[..., None]
    image = np.asarray(photo, np.float32) / 255 + rest * (np.asarray(background, np.float32) - plate)
    image = np.where(rest == 1, np.asarray(background, np.float32), image)
    return (image.clip(0, 1) * 255).round().astype(np.uint8)


def cut_out(frames, background, *, workers=12, **options):
    """All RGB uint8 frames (N, H, W, 3) on the given RGB backdrop in [0, 1]."""
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(lambda f: on_backdrop(f, background, **options), frames)))
