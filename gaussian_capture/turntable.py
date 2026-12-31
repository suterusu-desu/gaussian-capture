"""Look at a finished field from new, exactly known cameras.

Tools that work on pictures, such as a landmark detector, can then read the
field itself. Every view shows the same rigid subject, so what they find in
several views meets in one place.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np

from .orbits import unit_up
from .stills import CalibratedStill


def turned_cameras(
    camera: np.ndarray, target: np.ndarray, yaw, pitch, *, up, distance=None
) -> np.ndarray:
    """World-to-camera matrices on arcs around `target`, in degrees.

    Zero yaw and pitch look along the line from `camera` to the target. A
    positive yaw walks to the right of the picture, a positive pitch goes up.
    """
    up, target = unit_up(up), np.asarray(target, float)
    eye = -camera[:3, :3].T @ camera[:3, 3] - target
    level = eye - up * (eye @ up)
    if np.linalg.norm(level) < 1e-3 * np.linalg.norm(eye):
        raise ValueError("The reference camera looks along the vertical")
    tilt = np.arctan2(eye @ up, np.linalg.norm(level))
    front = level / np.linalg.norm(level)
    side = np.cross(up, front)
    if side @ camera[0, :3] < 0:
        side = -side
    distance = np.linalg.norm(eye) if distance is None else float(distance)
    result = []
    for b, a in product(np.radians(pitch), np.radians(yaw)):
        b = b + tilt
        if abs(b) > np.radians(85):
            raise ValueError("Views from above or below have no upright")
        out = np.cos(b) * (np.cos(a) * front + np.sin(a) * side) + np.sin(b) * up
        z = -out
        x = np.cross(z, up)
        x /= np.linalg.norm(x)
        w = np.eye(4)
        w[:3, :3] = np.stack((x, np.cross(z, x), z))
        w[:3, 3] = -w[:3, :3] @ (target + distance * out)
        result.append(w)
    return np.stack(result)


def render_views(
    bundle,
    out,
    *,
    yaw=(-40.0, -20.0, 0.0, 20.0, 40.0),
    pitch=(0.0,),
    reference: int = 0,
    target=None,
    width: float | None = None,
    size: int = 1536,
    tags=(),
    device: str = "cuda",
) -> Path:
    """Render a bundle and write the pictures with a `stills` manifest.

    `width` is how much of the subject a picture spans, in units of the
    capture. By default a view covers as much as the reference camera did.
    """
    import torch

    from .bundle import read_bundle
    from .freespace import _draw_freespace
    from .raster import save_png

    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new folder for the rendered views")
    bundle = read_bundle(bundle)
    cloud = [bundle.splats[k] for k in ("x", "q", "s", "o", "c", "H") if k in bundle.splats]
    solid = bundle.splats["x"][bundle.splats["o"] > 0.3]
    target = np.median(solid, 0) if target is None else np.asarray(target, float)
    camera, lens = bundle.W[reference].astype(float), bundle.K[reference].astype(float)
    cameras = turned_cameras(camera, target, yaw, pitch, up=bundle.world_up)
    depth = float(cameras[0, 2, :3] @ target + cameras[0, 2, 3])
    if width is None:
        width = 2 * lens[1, 2] * depth / lens[1, 1]
    focal = size * depth / width
    K = np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])

    def cast(value):
        return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)

    data, back = [cast(v) for v in cloud], cast((0.8, 0.8, 0.8))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for w, (b, a) in zip(cameras, product(pitch, yaw), strict=True):
        name = f"yaw{a:+04.0f}_pitch{b:+04.0f}"
        with torch.no_grad():
            image = _draw_freespace(data, cast(w), cast(K), back, res=size, eps=0.3)
        rgb = (image.clamp(0, 1) * 255).round().byte().cpu().numpy()
        save_png(out / f"{name}.png", rgb)
        still = CalibratedStill(name, out / f"{name}.png", (size, size), w, K, tags)
        rows.append(still.record(out) | {"rendered": True})
    (out / "manifest.json").write_text(json.dumps({"stills": rows}, indent=1))
    return out
