"""Standalone subject-agnostic capture-to-`splat-bundle` reconstruction pipeline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import dense_evidence
from .bundle import validate_bundle, write_bundle
from .orbits import WORLD_UP, labels, unit_up

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def load_frames(source: str | Path) -> np.ndarray:
    """Load an RGB uint8 frame stack `(N, H, W, 3)` from a `.npy` file, image folder, or video."""
    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise ValueError(f"No image files found in directory: {p}")
        frames = [np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8) for f in files]
        shapes = {im.shape for im in frames}
        if len(shapes) != 1:
            raise ValueError(f"Inconsistent image shapes in {p}: {sorted(shapes)}")
        return np.stack(frames, axis=0)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p, allow_pickle=False)
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8 or len(arr) == 0:
            raise ValueError(f"Expected non-empty RGB uint8 (N, H, W, 3) array in {p}, got {arr.shape} {arr.dtype}")
        return np.ascontiguousarray(arr)
    if suffix in VIDEO_EXTS:
        import cv2

        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise OSError(f"Failed to open video: {p}")
        frames = []
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        if not frames:
            raise ValueError(f"Video contained zero readable frames: {p}")
        return np.stack(frames, axis=0).astype(np.uint8, copy=False)
    raise ValueError(f"Unsupported frame source {p}; expected a .npy file, image folder, or video")


def load_mattes(source: str | Path, expected_count: int, expected_hw: tuple[int, int]) -> np.ndarray:
    """Load per-view mattes as uint8 `(N, H, W)`, `(N, H, W, 3)`, or `(N, H, W, 4)`."""
    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        if len(files) != expected_count:
            raise ValueError(f"Expected {expected_count} matte images in {p}, found {len(files)}")
        arr = np.stack([np.asarray(Image.open(f), dtype=np.uint8) for f in files], axis=0)
    elif p.suffix.lower() == ".npy":
        arr = np.load(p, allow_pickle=False)
    else:
        raise ValueError(f"Unsupported matte source {p}; expected a .npy file or image directory")
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 mattes, got {arr.dtype}")
    if arr.shape[0] != expected_count or arr.shape[1:3] != expected_hw:
        raise ValueError(
            f"Matte shape {arr.shape} does not match {expected_count} frames of size {expected_hw}"
        )
    if arr.ndim not in (3, 4) or (arr.ndim == 4 and arr.shape[3] not in (3, 4)):
        raise ValueError(f"Expected matte shape (N, H, W), (N, H, W, 3), or (N, H, W, 4), got {arr.shape}")
    return arr


def make_splits(
    num_views: int,
    *,
    holdout: Sequence[int] | None = None,
    holdout_every: int = 12,
) -> dict[str, list[int]]:
    """Build disjoint `train` and `val` index lists for `num_views` calibrated views."""
    if num_views < 2:
        raise ValueError(f"Need at least 2 views to form train/val splits, got {num_views}")
    if holdout is not None:
        val = sorted({int(i) for i in holdout})
        if any(i < 0 or i >= num_views for i in val):
            raise ValueError(f"Holdout indices out of range for {num_views} views: {val}")
    else:
        if holdout_every < 2:
            raise ValueError(f"holdout_every must be >= 2, got {holdout_every}")
        val = list(range(holdout_every - 1, num_views, holdout_every))
        if not val:
            val = [num_views - 1]
    val_set = set(val)
    train = [i for i in range(num_views) if i not in val_set]
    if not train:
        raise ValueError("Holdout leaves zero training views")
    return {"train": train, "val": val}


def _load_scene_npz(path: Path, expected_views: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        W = np.asarray(data["W"], dtype=np.float32)
        K = np.asarray(data["K"], dtype=np.float32)
        pts_key = "p" if "p" in data else ("xyz" if "xyz" in data else None)
        if pts_key is None or "rgb" not in data:
            raise ValueError(f"{path} must contain 'W', 'K', 'p' (or 'xyz'), and 'rgb'")
        pts = np.asarray(data[pts_key], dtype=np.float32)
        rgb = np.asarray(data["rgb"], dtype=np.uint8)
        extras = {
            key: data[key]
            for key in (
                "names",
                "train",
                "val",
                "take_ids",
                "take_names",
                "world_up",
                "resolution",
                "pixels_per_unit",
                "seed_radius",
                "focal_locked",
            )
            if key in data
        }
        # Validate before converting scene arrays to trainer precision.
        if dense_evidence.read(data) is not None:
            extras["dense_digest"] = data["dense_digest"]
    if K.shape == (3, 3):
        K = np.tile(K[None], (expected_views, 1, 1))
    if W.shape != (expected_views, 4, 4) or K.shape != (expected_views, 3, 3):
        raise ValueError(
            f"Scene cameras {W.shape}/{K.shape} do not match {expected_views} frames"
        )
    if pts.ndim != 2 or pts.shape[1] != 3 or rgb.shape != pts.shape or len(pts) < 4:
        raise ValueError(f"Invalid seed point cloud in {path}: pts={pts.shape}, rgb={rgb.shape}")
    if not (np.isfinite(W).all() and np.isfinite(K).all() and np.isfinite(pts).all()):
        raise ValueError(f"Non-finite camera or point values in {path}")
    out: dict[str, np.ndarray] = {"W": W, "K": K, "p": pts, "rgb": rgb}
    out.update(extras)
    return out


def _write_png_sequence(frames: np.ndarray, directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i, arr in enumerate(frames):
        dst = directory / f"{i:05d}.png"
        Image.fromarray(arr).save(dst)
        paths.append(dst)
    return paths


def _load_clips(sources, extra_orbits):
    clips = {}
    if isinstance(sources, dict):
        for name, frames in sources.items():
            if str(name) in clips or not str(name).strip():
                raise ValueError("Expected distinct nonempty clip names")
            clips[str(name)] = np.asarray(frames)
        sources = ()
    for item in (*sources, *extra_orbits):
        path = Path(item)
        key = path.stem
        suffix = 1
        while key in clips:
            suffix += 1
            key = f"{path.stem}_{suffix}"
        clips[key] = load_frames(path)
    if not clips:
        raise ValueError(
            "Provide at least one clip, image directory, or .npy frame stack"
        )
    if any(
        frames.ndim != 4
        or frames.shape[-1] != 3
        or frames.dtype != np.uint8
        or min(frames.shape) < 1
        for frames in clips.values()
    ):
        raise ValueError("Expected nonempty RGB uint8 (N, H, W, 3) clips")
    shapes = {arr.shape[1:] for arr in clips.values()}
    if len(shapes) != 1:
        raise ValueError(
            f"All clips must share the same (H, W, 3) frame shape, got {sorted(shapes)}"
        )
    return clips


def _register(
    clips, *, device, focal, stride, up, fixed_focals, pixels_per_unit, seed_radius
):
    from . import dense_register

    if pixels_per_unit is None:
        pixels_per_unit = dense_register.REFERENCE_PIXELS_PER_UNIT
    if seed_radius is None:
        seed_radius = dense_register.DEFAULT_SEED_RADIUS
    if (
        not np.isfinite(pixels_per_unit)
        or pixels_per_unit <= 0
        or not np.isfinite(seed_radius)
        or seed_radius < 0
    ):
        raise ValueError(
            "Expected positive reference pixels per unit and nonnegative seed radius"
        )
    views, grid = dense_register.register(
        clips, device=device, focal=focal, stride=stride, fixed_focals=fixed_focals
    )
    names = [
        [f"{name}_{i:04d}" for i in range(len(arr))] for name, arr in clips.items()
    ]
    scene, _ = dense_register.tables(
        views,
        grid,
        names,
        up=unit_up(WORLD_UP if up is None else up),
        pixels_per_unit=pixels_per_unit,
        seed_radius=seed_radius,
    )
    scene["focal_locked"] = fixed_focals is not None
    return scene


def register_orbits(
    sources: Sequence[str | Path] | dict[str, np.ndarray],
    *,
    extra_orbits: Sequence[str | Path] = (),
    world_up=None,
    focal: float = 2200.0,
    fixed_focals: Sequence[float] | None = None,
    pixels_per_unit: float | None = None,
    seed_radius: float | None = None,
    stride: int = 10,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Calibrate multiple paths into a common scene without training a splat field.

    Cameras follow the supplied clip order even when the solver joins the paths
    in a different order. The first path defines the reference frame.
    """
    clips = _load_clips(sources, extra_orbits)
    return _register(
        clips,
        device=device,
        focal=focal,
        stride=stride,
        up=world_up,
        fixed_focals=fixed_focals,
        pixels_per_unit=pixels_per_unit,
        seed_radius=seed_radius,
    )


def reconstruct_bundle(
    sources: Sequence[str | Path] | dict[str, np.ndarray],
    out_dir: str | Path,
    *,
    scene_npz: str | Path | None = None,
    extra_orbits: Sequence[str | Path] = (),
    world_up=None,
    mattes: str | Path | np.ndarray | None = None,
    hull: bool = False,
    closed: bool = False,
    hull_slack_mm: float = 3.0,
    max_spacing: float = 9.0,
    max_radius: float | None = 225.0,
    growth_steps: int = 4290,
    crossing: float | None = None,
    elevation: float = 0.0,
    directional: bool = False,
    view_ratio: float = 1.0,
    epochs: int = 10,
    sh_epochs: int = 0,
    bg_value: float = 0.8,
    bg_rgb: tuple[float, float, float] | None = None,
    error_budget: int = 40_000,
    holdout: Sequence[int] | None = None,
    holdout_every: int = 12,
    focal: float = 2200.0,
    fixed_focals: Sequence[float] | None = None,
    pixels_per_unit: float | None = None,
    seed_radius: float | None = None,
    stride: int = 10,
    surface: str | Path | None = None,
    surface_band: float = 0.3,
    device: str = "cuda",
    seed: int = 57,
    save_frames: bool = False,
    export_ply: bool = True,
    metadata: dict[str, Any] | None = None,
    trainer: Callable[..., dict[str, np.ndarray]] | None = None,
    sh_upgrader: Callable[..., dict[str, np.ndarray]] | None = None,
) -> Path:
    """Reconstruct a calibrated multi-view 3DGS cloud and write a validated `splat-bundle`.

    Pass `scene_npz` to reuse pre-solved cameras and seed points, or omit it to run
    `dense_register.register` on the input clips. Set `closed=True` for full bodies or
    closed objects (disables the open-neck visual-hull cut) and `max_radius=None` to
    remove the default 225 mm bust radial bound.

    A measured `surface` of the same capture replaces the splats of the skin
    after growth, and keeps the new ones within `surface_band` of it.
    """
    if metadata is not None and "dense_digest" in metadata:
        raise ValueError("dense_digest is reserved for verified registration evidence")
    if surface is not None and (trainer is not None or sh_upgrader is not None):
        raise ValueError("A measured surface needs the built-in trainer")
    clips = _load_clips(sources, extra_orbits)
    images_u8 = np.concatenate(list(clips.values()), axis=0)
    n_views, height, width, _ = images_u8.shape
    take_labels = np.repeat(
        np.arange(len(clips)), [len(frames) for frames in clips.values()]
    )
    take_names = list(clips)

    if scene_npz is not None:
        if any(v is not None for v in (fixed_focals, pixels_per_unit, seed_radius)):
            raise ValueError(
                "A calibrated scene already provides the lens, scale and seed points"
            )
        scene = _load_scene_npz(Path(scene_npz), n_views)
    else:
        scene = _register(
            clips,
            device=device,
            focal=focal,
            stride=stride,
            up=world_up,
            fixed_focals=fixed_focals,
            pixels_per_unit=pixels_per_unit,
            seed_radius=seed_radius,
        )
        if "dense_digest" in scene:
            dense_evidence.read(scene)
    if "resolution" in scene and not np.array_equal(
        scene["resolution"], [width, height]
    ):
        raise ValueError("Scene resolution does not match the clips")
    up = unit_up(scene.get("world_up", WORLD_UP) if world_up is None else world_up)
    if "take_ids" in scene:
        take_labels = labels(scene["take_ids"], n_views)
        take_names = scene.get("take_names")
    elif metadata and "take_ids" in metadata:
        take_labels = labels(metadata["take_ids"], n_views)
        take_names = None
    if take_names is not None:
        take_names = list(take_names)
    if "val" in scene:
        if holdout is not None and set(holdout) != set(scene["val"]):
            raise ValueError("Cannot override the calibrated scene's held views")
        holdout = scene["val"].tolist()
    W = scene["W"]
    K = scene["K"]
    points_mm = scene["p"]
    colors_u8 = scene["rgb"]
    splits = make_splits(n_views, holdout=holdout, holdout_every=holdout_every)

    if "train" in scene and sorted(scene["train"].tolist()) != splits["train"]:
        raise ValueError("Scene train and validation indices do not partition the capture")
    if not 0 <= elevation <= 1:
        raise ValueError("Expected elevation weight in [0, 1]")
    if growth_steps < 0 or not 0 < view_ratio <= 1 or (crossing is not None and not 0 <= crossing < 1):
        raise ValueError("Invalid growth budget, view ratio or crossing weight")
    if view_ratio < 1 and sh_epochs < 2:
        raise ValueError("Sparse harmonics require a probe epoch and at least one fit epoch")
    matte_arr: np.ndarray | None = None
    if mattes is not None:
        matte_arr = (
            np.asarray(mattes, dtype=np.uint8)
            if isinstance(mattes, np.ndarray)
            else load_mattes(mattes, n_views, (height, width))
        )

    outside = None
    room = None
    if hull:
        if matte_arr is None:
            raise ValueError("Visual-hull carving (`hull=True`) requires `mattes`")
        import torch

        from . import carve as carve_mod
        from .freespace import usable_points

        if growth_steps:
            room = int(usable_points(points_mm, max_spacing=max_spacing, max_radius=max_radius)[1].sum())
        train_ids = splits["train"]
        if matte_arr.ndim == 3:
            coverage = torch.as_tensor(matte_arr[train_ids], device=device)
        else:
            plate = np.array(bg_rgb if bg_rgb is not None else (bg_value,) * 3, dtype=np.float32)
            coverage = carve_mod.matte_coverage(matte_arr, images_u8, train_ids, plate, device=device)
        solid = carve_mod.carve(
            coverage,
            W[train_ids],
            K[train_ids],
            take_labels[train_ids],
            cut=not closed,
        )
        points_mm, colors_u8 = carve_mod.seed(
            solid,
            points_mm,
            colors_u8,
            [images_u8[i] for i in train_ids],
            coverage,
            W[train_ids],
            K[train_ids],
        )
        def outside(pts):
            return solid.distance(pts) > hull_slack_mm

    options, hold = {}, None
    if surface is not None:
        from .surface import Surface
        from .surface_hold import SurfaceHold

        hold = SurfaceHold(Surface.load(surface), band=surface_band, device=device)
        if matte_arr is not None and matte_arr.ndim == 4 and matte_arr.shape[-1] == 3:
            hold.witness(
                W, K, matte_arr, bg_rgb if bg_rgb is not None else (bg_value,) * 3,
                ids=splits["train"],
            )
        options["hold"] = hold
    if trainer is None:
        from .freespace import train_freespace_3dgs

        trainer = train_freespace_3dgs
        options.update(
            growth_steps=growth_steps,
            crossing=crossing,
            directional=directional,
            takes=take_labels,
            room=room,
            elevation=elevation,
            up=up,
        )
    cloud = trainer(
        W,
        K,
        images_u8,
        points_mm,
        colors_u8,
        holdout=tuple(splits["val"]),
        epochs=epochs,
        bg_value=bg_value,
        device=device,
        seed=seed,
        error_budget=error_budget,
        outside=outside,
        max_spacing=max_spacing,
        max_radius=max_radius,
        **options,
    )

    if sh_epochs > 0:
        sh_options = {}
        if sh_upgrader is None:
            from .freespace import upgrade_freespace_sh3
            from .losses import Refinement

            sh_upgrader = upgrade_freespace_sh3
            sh_options.update(
                takes=take_labels,
                crossing=crossing,
                elevation=elevation,
                up=up,
                refinement=Refinement(view_ratio=view_ratio),
            )
            if hold is not None:
                hold.forget()
                sh_options["hold"] = hold
        target_u8 = matte_arr if (matte_arr is not None and matte_arr.ndim == 4) else images_u8
        cloud = sh_upgrader(
            cloud,
            W,
            K,
            target_u8,
            bg_rgb=bg_rgb if bg_rgb is not None else (bg_value,) * 3,
            holdout=tuple(splits["val"]),
            epochs=sh_epochs,
            original_u8=images_u8 if target_u8 is not images_u8 else None,
            device=device,
            seed=seed,
            **sh_options,
        )

    out = Path(out_dir)
    frame_paths = _write_png_sequence(images_u8, out / "frames") if save_frames else None
    matte_paths = (
        _write_png_sequence(matte_arr, out / "mattes")
        if (save_frames and matte_arr is not None)
        else None
    )

    meta = {
        "capture_mode": "provided_scene" if scene_npz is not None else "dense_register",
        "closed_subject": bool(closed),
        "hull_carved": bool(hull),
        "max_radius_mm": max_radius,
        "growth_steps": options.get("growth_steps"),
        "crossing": crossing,
        "directional": directional,
        "view_ratio": view_ratio,
        "surface_band": surface_band if hold is not None else None,
    }
    for key in ("pixels_per_unit", "seed_radius", "focal_locked", "dense_digest"):
        if key in scene:
            meta[key] = np.asarray(scene[key]).item()
    if metadata:
        meta.update(metadata)

    bundle_path = write_bundle(
        out,
        W=W,
        K=K,
        resolution=(width, height),
        splats=cloud,
        points_mm=points_mm,
        colors_u8=colors_u8,
        frame_paths=frame_paths,
        matte_paths=matte_paths,
        splits=splits,
        metadata=meta,
        take_ids=take_labels,
        take_names=take_names,
        world_up=up,
        elevation_weight=elevation,
        export_ply=export_ply,
    )
    issues = validate_bundle(bundle_path)
    if issues:
        raise RuntimeError(f"Reconstructed bundle failed validation: {'; '.join(issues)}")
    return bundle_path
