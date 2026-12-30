"""Standard `splat-bundle` interchange format produced by `gaussian-capture`.

A `splat-bundle` directory is the clean, subject-agnostic handoff artifact
consumed by downstream domain repositories (`gaussian-head`, `gaussian-hair`,
and future `gaussian-body`):

    <bundle>/
      manifest.json        # schema `gaussian-capture.bundle/1`, units, axes, metadata, optional stills
      cameras.npz          # W (N,4,4), K (N,3,3), resolution (2,), optional frame_ids / splits
      splat.npz            # free-space cloud: x, q, s, o, c, optional H (SH rest)
      splat.ply            # standard 3DGRUT-compatible binary 3DGS PLY (optional/auto)
      points.npz           # optional sparse/dense/carved seed points (points_mm, colors_u8)
      frames/              # optional calibrated frames / mattes referenced by manifest
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .export import cloud_to_gltf_attributes, write_ply
from .orbits import WORLD_UP, check_orbits, elevations, labels, orbit_metadata, unit_up
from .stills import CalibratedStill, check_stills, parse_stills

BUNDLE_SCHEMA = "gaussian-capture.bundle/1"
DEFAULT_UNITS = "millimeters"
DEFAULT_AXES = "opencv_xright_ydown_zforward"
REQUIRED_SPLAT_KEYS = ("x", "q", "s", "o", "c")


@dataclass(frozen=True)
class SplatBundle:
    """In-memory handle to a validated `gaussian-capture` splat bundle."""

    root: Path
    manifest: dict[str, Any]
    W: np.ndarray
    K: np.ndarray
    resolution: tuple[int, int]
    splats: dict[str, np.ndarray]
    points_mm: np.ndarray | None = None
    colors_u8: np.ndarray | None = None
    frame_paths: tuple[Path, ...] = ()
    matte_paths: tuple[Path, ...] = ()
    splits: dict[str, list[int]] = field(default_factory=dict)
    stills: tuple[CalibratedStill, ...] = ()

    @property
    def num_views(self) -> int:
        return len(self.W)

    @property
    def take_ids(self) -> np.ndarray:
        """Per-camera trajectory labels, defaulting to one path for legacy data."""
        return labels(self.manifest.get("metadata", {}).get("take_ids"), self.num_views)

    @property
    def world_up(self) -> np.ndarray:
        return unit_up(self.manifest.get("metadata", {}).get("world_up", WORLD_UP))

    @property
    def elevation_deg(self) -> np.ndarray:
        return elevations(self.W, self.world_up)

    @property
    def num_splats(self) -> int:
        return len(self.splats["x"])

    @property
    def sh_degree(self) -> int:
        if "H" not in self.splats or self.splats["H"] is None:
            return 0
        total = int(self.splats["H"].shape[1]) + 1
        return round(np.sqrt(total)) - 1

    @property
    def ply_path(self) -> Path | None:
        rel = self.manifest.get("files", {}).get("splat_ply")
        if not rel:
            return None
        p = self.root / rel
        return p if p.exists() else None


def is_bundle(path: str | Path) -> bool:
    """Return True if `path` is a directory containing a `gaussian-capture.bundle/1` manifest."""
    p = Path(path)
    manifest = p / "manifest.json" if p.is_dir() else p
    if not manifest.is_file():
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("schema") == BUNDLE_SCHEMA


def write_bundle(
    out_dir: str | Path,
    *,
    W: np.ndarray,
    K: np.ndarray,
    resolution: tuple[int, int],
    splats: dict[str, np.ndarray],
    points_mm: np.ndarray | None = None,
    colors_u8: np.ndarray | None = None,
    frame_paths: list[str | Path] | None = None,
    matte_paths: list[str | Path] | None = None,
    stills: tuple[CalibratedStill, ...] | list[CalibratedStill] = (),
    splits: dict[str, list[int]] | None = None,
    units: str = DEFAULT_UNITS,
    axes: str = DEFAULT_AXES,
    metadata: dict[str, Any] | None = None,
    take_ids=None,
    take_names=None,
    world_up=None,
    elevation_weight: float | None = None,
    export_ply: bool = True,
) -> Path:
    """Write a validated `splat-bundle` directory to `out_dir`."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    W_arr = np.asarray(W, dtype=np.float32)
    K_arr = np.asarray(K, dtype=np.float32)
    if W_arr.ndim != 3 or W_arr.shape[1:] != (4, 4):
        raise ValueError(f"Expected W shape (N, 4, 4), got {W_arr.shape}")
    if K_arr.ndim != 3 or K_arr.shape[1:] != (3, 3) or len(K_arr) != len(W_arr):
        raise ValueError(f"Expected K shape ({len(W_arr)}, 3, 3), got {K_arr.shape}")
    res = (int(resolution[0]), int(resolution[1]))
    meta = dict(metadata or {})
    if any(v is not None for v in (take_ids, take_names, world_up, elevation_weight)):
        if (
            take_ids is not None
            and "take_ids" in meta
            and not np.array_equal(take_ids, meta["take_ids"])
        ):
            raise ValueError("Conflicting take IDs")
        meta.update(
            orbit_metadata(
                W_arr,
                take_ids if take_ids is not None else meta.get("take_ids"),
                names=take_names,
                up=world_up if world_up is not None else meta.get("world_up", WORLD_UP),
                elevation=elevation_weight
                if elevation_weight is not None
                else meta.get("elevation_weight", 0.0),
            )
        )
    check_orbits(W_arr, meta)
    stills = tuple(stills)
    check_stills(stills)

    missing = [k for k in REQUIRED_SPLAT_KEYS if k not in splats]
    if missing:
        raise ValueError(f"Missing required splat arrays: {', '.join(missing)}")

    splat_arrays = {
        k: np.asarray(v, dtype=np.float32)
        for k, v in splats.items()
        if v is not None
    }
    n_splats = len(splat_arrays["x"])
    for k, arr in splat_arrays.items():
        if len(arr) != n_splats:
            raise ValueError(f"Splat array '{k}' has length {len(arr)}, expected {n_splats}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Splat array '{k}' contains non-finite values")

    np.savez(
        root / "cameras.npz",
        W=W_arr,
        K=K_arr,
        resolution=np.asarray(res, dtype=np.int32),
    )
    np.savez(root / "splat.npz", **splat_arrays)

    files: dict[str, str] = {
        "cameras": "cameras.npz",
        "splat_npz": "splat.npz",
    }

    if export_ply and n_splats > 0:
        scale_m = 0.001 if units == "millimeters" else 1.0
        attrs = cloud_to_gltf_attributes(splat_arrays, scale_to_meters=scale_m, flip_axes=True)
        write_ply(root / "splat.ply", attrs)
        files["splat_ply"] = "splat.ply"

    if points_mm is not None:
        pts = np.asarray(points_mm, dtype=np.float32)
        cols = (
            np.asarray(colors_u8, dtype=np.uint8)
            if colors_u8 is not None
            else np.full((len(pts), 3), 128, dtype=np.uint8)
        )
        np.savez(root / "points.npz", points_mm=pts, colors_u8=cols)
        files["points"] = "points.npz"

    def _relativize(items: list[str | Path] | None) -> list[str]:
        if not items:
            return []
        out_list: list[str] = []
        for item in items:
            p = Path(item)
            try:
                out_list.append(p.resolve().relative_to(root.resolve()).as_posix())
            except (OSError, RuntimeError, ValueError):
                out_list.append(p.as_posix())
        return out_list

    sh_deg = 0
    if "H" in splat_arrays:
        sh_deg = round(np.sqrt(splat_arrays["H"].shape[1] + 1)) - 1

    manifest = {
        "schema": BUNDLE_SCHEMA,
        "units": units,
        "axes": axes,
        "num_views": len(W_arr),
        "resolution": list(res),
        "num_splats": n_splats,
        "sh_degree": sh_deg,
        "files": files,
        "frames": _relativize(frame_paths),
        "mattes": _relativize(matte_paths),
        "splits": dict(splits or {}),
        "metadata": meta,
    }
    if stills:
        manifest["stills"] = [view.record(root) for view in stills]
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return root


def validate_bundle(path: str | Path) -> list[str]:
    """Return a list of schema/integrity violations (empty list means valid)."""
    root = Path(path)
    if root.is_file() and root.name == "manifest.json":
        root = root.parent
    issues: list[str] = []
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return ["missing manifest.json"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"invalid manifest.json: {exc}"]
    if not isinstance(manifest, dict):
        return ["invalid manifest.json object"]
    if manifest.get("schema") != BUNDLE_SCHEMA:
        issues.append(f"unsupported schema: {manifest.get('schema')!r}")
    if "stills" in manifest:
        try:
            parse_stills(manifest["stills"], root)
        except (OSError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
            issues.append(f"invalid calibrated stills: {exc}")
    files = manifest.get("files", {})
    for key in ("cameras", "splat_npz"):
        rel = files.get(key)
        if not rel or not (root / rel).is_file():
            issues.append(f"missing required file entry '{key}'")
    if issues:
        return issues
    with np.load(root / files["cameras"]) as cam:
        W, K, res = cam["W"], cam["K"], cam["resolution"]
        if W.ndim != 3 or W.shape[1:] != (4, 4):
            issues.append(f"bad W shape: {W.shape}")
        if K.ndim != 3 or K.shape[1:] != (3, 3) or len(K) != len(W):
            issues.append(f"bad K shape: {K.shape}")
        if len(W) != manifest.get("num_views"):
            issues.append("num_views mismatch between manifest and cameras.npz")
        if list(res.tolist()) != list(manifest.get("resolution", [])):
            issues.append("resolution mismatch between manifest and cameras.npz")
        if not (np.isfinite(W).all() and np.isfinite(K).all()):
            issues.append("non-finite camera matrices")
        try:
            check_orbits(W, manifest.get("metadata", {}))
        except (ValueError, TypeError, OverflowError) as exc:
            issues.append(f"invalid orbit metadata: {exc}")
    with np.load(root / files["splat_npz"]) as sp:
        for req in REQUIRED_SPLAT_KEYS:
            if req not in sp:
                issues.append(f"missing splat array '{req}'")
        if not issues:
            n = len(sp["x"])
            if n != manifest.get("num_splats"):
                issues.append("num_splats mismatch between manifest and splat.npz")
            for k in sp.files:
                arr = sp[k]
                if len(arr) != n:
                    issues.append(f"splat array '{k}' length mismatch")
                if not np.isfinite(arr).all():
                    issues.append(f"splat array '{k}' contains non-finite values")
    ply_rel = files.get("splat_ply")
    if ply_rel and not (root / ply_rel).is_file():
        issues.append(f"declared splat_ply missing: {ply_rel}")
    return issues


def read_bundle(path: str | Path) -> SplatBundle:
    """Load and validate a `splat-bundle` directory."""
    root = Path(path)
    if root.is_file() and root.name == "manifest.json":
        root = root.parent
    issues = validate_bundle(root)
    if issues:
        raise ValueError(f"Invalid splat-bundle at {root}: {'; '.join(issues)}")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    with np.load(root / files["cameras"]) as cam:
        W = cam["W"].copy()
        K = cam["K"].copy()
        res = (int(cam["resolution"][0]), int(cam["resolution"][1]))
    with np.load(root / files["splat_npz"]) as sp:
        splats = {k: sp[k].copy() for k in sp.files}
    points_mm = colors_u8 = None
    if "points" in files and (root / files["points"]).is_file():
        with np.load(root / files["points"]) as pts:
            points_mm = pts["points_mm"].copy()
            colors_u8 = pts["colors_u8"].copy()

    def _resolve(rels: list[str]) -> tuple[Path, ...]:
        out: list[Path] = []
        for r in rels:
            p = Path(r)
            out.append(p if p.is_absolute() else (root / p))
        return tuple(out)

    return SplatBundle(
        root=root,
        manifest=manifest,
        W=W,
        K=K,
        resolution=res,
        splats=splats,
        points_mm=points_mm,
        colors_u8=colors_u8,
        frame_paths=_resolve(manifest.get("frames", [])),
        matte_paths=_resolve(manifest.get("mattes", [])),
        splits={k: list(v) for k, v in manifest.get("splits", {}).items()},
        stills=parse_stills(manifest.get("stills", []), root, check=False),
    )
