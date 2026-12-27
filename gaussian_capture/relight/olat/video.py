# SPDX-License-Identifier: MIT
"""Decode measurements in acquisition order. No pose estimation via feature matching."""

from pathlib import Path

import numpy as np


def linearize(rgb):
    x = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def frames(path):
    """An 8-bit sRGB video or an NPZ with either uint8 srgb or float linear."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files) & {"srgb", "linear"}
            if len(keys) != 1:
                raise ValueError("expected exactly one of srgb or linear")
            key = next(iter(keys))
            data = z[key]
            if key == "srgb" and data.dtype == np.uint8:
                for im in data:
                    yield linearize(im)
            elif key == "linear" and data.dtype.kind == "f":
                yield from data
            else:
                raise ValueError("expected uint8 srgb or float linear")
        return
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Install opencv-python-headless to decode video") from exc
    clip = cv2.VideoCapture(str(path))
    try:
        if not clip.isOpened():
            raise ValueError(f"could not open clip {path}")
        while True:
            ok, image = clip.read()
            if not ok:
                break
            yield linearize(image[..., ::-1])
    finally:
        clip.release()
