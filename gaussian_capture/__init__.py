"""gaussian-capture: subject-agnostic calibrated multiview 3DGS capture and reconstruction.

Uses PEP 562 lazy imports so lightweight consumers (e.g. Blender or mesh fitters
reading a `splat-bundle` or exporting PLY/GLB) do not require PyTorch at import time.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "BUNDLE_SCHEMA": ".bundle",
    "SplatBundle": ".bundle",
    "is_bundle": ".bundle",
    "read_bundle": ".bundle",
    "validate_bundle": ".bundle",
    "write_bundle": ".bundle",
    "CalibratedStill": ".stills",
    "read_stills": ".stills",
    "align_bundle": ".calibrate",
    "refine_drift": ".alignment",
    "register_still": ".alignment",
    "clean_fringe": ".fringe",
    "resolve_detail": ".detail",
    "render_observation": "._observations",
    "C0": ".export",
    "FLIP": ".export",
    "MIRROR": ".export",
    "SPLATS": ".export",
    "cloud_to_gltf_attributes": ".export",
    "covariance": ".export",
    "flip_rotation": ".export",
    "frames": ".export",
    "mesh_frames": ".export",
    "read_ply": ".export",
    "read_splat_glb": ".export",
    "triangle_frames": ".export",
    "write_ply": ".export",
    "write_splat_glb": ".export",
    "PhotographicBacking": ".backing",
    "plate_color": ".backing",
    "ErrorGuide": ".error_volume",
    "ErrorVolume": ".error_volume",
    "error_surface": ".error_evidence",
    "project_error": ".error_evidence",
    "read_error_evidence": ".error_evidence",
    "relocate_splats": ".error_volume",
    "subject_mask": ".error_volume",
    "snap_to_triangles": ".freespace",
    "train_freespace_3dgs": ".freespace",
    "upgrade_freespace_sh3": ".freespace",
    "usable_points": ".freespace",
    "det_3x3_closed": ".geometry",
    "inv_3x3_closed": ".geometry",
    "polar_decompose_3x3": ".geometry",
    "quat_to_rotmat": ".geometry",
    "rodrigues": ".geometry",
    "rotmat_to_quat": ".geometry",
    "so3_log": ".geometry",
    "T": ".raster",
    "ensure_gsplat": ".raster",
    "project": ".raster",
    "TriangleRays": ".rays",
    "Coverage": ".coverage",
    "audit_cameras": ".coverage",
    "audit_bundle": ".coverage",
    "audit_path": ".coverage",
    "angular_weights": ".sampling",
    "bundle_weights": ".sampling",
    "elevations": ".orbits",
    "orbit_metadata": ".orbits",
    "load_frames": ".reconstruct",
    "load_mattes": ".reconstruct",
    "make_splits": ".reconstruct",
    "reconstruct_bundle": ".reconstruct",
    "register_orbits": ".reconstruct",
}

__all__ = list(_EXPORTS)
__all__.sort()


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val
