# SPDX-License-Identifier: MIT
"""Independent pinhole exposures in a bundle's unmodified world frame."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .drift import _calibration


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"Expected a nonempty {name}")
    return value


def _path(value, root):
    if isinstance(value, Path):
        value = str(value)
    return (root / _text(value, "image path")).resolve()


@dataclass(frozen=True, eq=False)
class CalibratedStill:
    """One original exposure. Pixel centres are (x + 0.5, y + 0.5).

    W maps bundle-space coordinates to the camera. K is in original pixels,
    resolution is (width, height) and a matte is an optional foreground mask.
    Tags are opaque strings carried to consumers. Weight is relative.
    """

    id: str
    image: Path
    resolution: tuple[int, int]
    W: np.ndarray
    K: np.ndarray
    tags: tuple[str, ...] = ()
    matte: Path | None = None
    weight: float = 1.0

    def __post_init__(self):
        _text(self.id, "still id")
        if not isinstance(self.tags, (list, tuple)):
            raise TypeError("Expected a list of still tags")
        tags = tuple(_text(tag, "tag") for tag in self.tags)
        if len(tags) != len(set(tags)):
            raise ValueError("Duplicate still tags")
        if (
            isinstance(self.weight, (bool, np.bool_))
            or not isinstance(self.weight, (int, float, np.integer, np.floating))
            or not 0 < self.weight < np.inf
        ):
            raise ValueError("Still weight must be finite and positive")
        r = np.asarray(self.resolution)
        if r.shape != (2,) or r.dtype.kind not in "iu" or np.any(r <= 0):
            raise ValueError(
                "Expected positive integer still resolution (width, height)"
            )
        w, k = np.asarray(self.W), np.asarray(self.K)
        if (
            w.shape != (4, 4)
            or k.shape != (3, 3)
            or w.dtype.kind not in "iuf"
            or k.dtype.kind not in "iuf"
        ):
            raise ValueError("Expected numeric still matrices W (4,4) and K (3,3)")
        _calibration(w[None], k)
        for name, value in (("W", w), ("K", k)):
            a = np.array(value, dtype=np.float64, copy=True)
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        object.__setattr__(self, "resolution", tuple(map(int, r)))
        object.__setattr__(self, "tags", tags)
        object.__setattr__(self, "weight", float(self.weight))
        object.__setattr__(self, "image", _path(self.image, Path.cwd()))
        if self.matte is not None:
            object.__setattr__(self, "matte", _path(self.matte, Path.cwd()))

    def check_files(self):
        """Read image headers without decompressing a stack of large exposures."""
        for file in (self.image, self.matte):
            if file is None:
                continue
            try:
                opened = Image.open(file)
            except Image.DecompressionBombError as exc:
                raise ValueError(f"Unsafe image size for still {self.id!r}") from exc
            with opened as image:
                if image.size != self.resolution:
                    raise ValueError(
                        f"Resolution mismatch for still {self.id!r}: {file}"
                    )
                if file == self.matte and image.mode not in ("1", "L"):
                    raise ValueError(
                        f"Expected a single-channel foreground matte: {file}"
                    )

    def record(self, root: str | Path) -> dict:
        """Represent paths inside the bundle relative to its root."""
        base = Path(root).resolve()

        def path(p):
            return (p.relative_to(base) if p.is_relative_to(base) else p).as_posix()

        return {
            "id": self.id,
            "image": path(self.image),
            "matte": path(self.matte) if self.matte is not None else None,
            "resolution": list(self.resolution),
            "W": self.W.tolist(),
            "K": self.K.tolist(),
            "tags": list(self.tags),
            "weight": self.weight,
        }


def check_stills(stills):
    seen = set()
    for view in stills:
        if not isinstance(view, CalibratedStill):
            raise TypeError("Expected CalibratedStill entries")
        if view.id in seen:
            raise ValueError(f"Duplicate still id {view.id!r}")
        seen.add(view.id)
        view.check_files()


def parse_stills(records, root, *, check=True) -> tuple[CalibratedStill, ...]:
    if not isinstance(records, list):
        raise TypeError("Expected a JSON array of calibrated stills")
    views = []
    for i, item in enumerate(records):
        if not isinstance(item, dict):
            raise TypeError(f"Expected an object for still {i}")
        data = item.copy()
        try:
            data["image"] = _path(data["image"], Path(root))
            if data.get("matte") is not None:
                data["matte"] = _path(data["matte"], Path(root))
            views.append(CalibratedStill(**data))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid still {i}: {exc}") from exc
    if check:
        check_stills(views)
    return tuple(views)


def read_stills(path: str | Path) -> tuple[CalibratedStill, ...]:
    """Read a JSON array or a manifest, relative to its parent directory."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        data = data.get("stills")
    return parse_stills(data, path.parent)
