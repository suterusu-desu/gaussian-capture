# SPDX-License-Identifier: MIT
"""Recalibrate a completed capture into a separate, compatible bundle."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from ._observations import Observer
from .alignment import refine_drift, register_still
from .bundle import read_bundle, validate_bundle, write_bundle
from .detail import resolve_detail
from .fringe import clean_fringe as filter_fringe
from .orbits import orbit_metadata, training_indices
from .stills import CalibratedStill, check_stills, parse_stills


class _Frames:
    """Access only requested training rows of a path-backed capture."""

    def __init__(self, bundle):
        if len(bundle.frame_paths) != bundle.num_views:
            raise ValueError("Supply original RGB frames in bundle order with --images")
        self.paths = bundle.frame_paths
        self.shape = (bundle.num_views, *bundle.resolution[::-1], 3)
        self.dtype = np.uint8

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            if im.size != self.shape[1:3][::-1]:
                raise ValueError(f"Frame {index} size differs from calibration")
            return np.asarray(im.convert("RGB"))


def _stack(value):
    if isinstance(value, (str, Path)):
        return np.load(value, mmap_mode="r", allow_pickle=False)
    return value


def _requests(stills, fixed):
    mode = "fixed" if fixed else "camera"
    if isinstance(stills, (str, Path)):
        path = Path(stills)
        records = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(records, dict):
            records = records.get("stills")
        if not isinstance(records, list) or not all(
            isinstance(r, dict) for r in records
        ):
            raise ValueError("Expected an array of still records")
        options = [
            (r.pop("registration", mode), r.pop("region", None)) for r in records
        ]
        views = parse_stills(records, path.parent, check=False)
    else:
        views = tuple(stills)
        if not all(isinstance(view, CalibratedStill) for view in views):
            raise TypeError("Expected calibrated stills or a JSON path")
        options = [(mode, None)] * len(views)
    if not views:
        raise ValueError("Empty still list")
    for view, (method, region) in zip(views, options, strict=True):
        if (
            method not in ("camera", "sensor", "fixed")
            or (fixed and method != "fixed")
            or (method == "fixed" and region is not None)
        ):
            raise ValueError(f"Conflicting registration for still {view.id!r}")
        yield view, method, region


def align_bundle(
    source,
    out,
    *,
    images=None,
    drift=False,
    reference=None,
    focus=None,
    stills=None,
    fixed_stills=False,
    max_side=1792,
    detail_views=None,
    detail_variance=0.15,
    detail_background=0.8,
    clean_fringe=False,
    antialiased=False,
    mattes=None,
    background=None,
    device="cpu",
    export_ply=True,
    progress=None,
):
    """Write a sibling bundle retaining camera order, units and split indices.

    Supply full-resolution originals and initial pinholes as calibrated stills
    or a JSON path. Either primary frame paths or an ordered RGB stack provide
    cross-take and fringe evidence. Only named stills supply optional detail
    measurements. A combined fringe pass sees the adjusted geometry.
    """
    dest = Path(out)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError("Choose a new output directory for the aligned bundle")
    if not (drift or clean_fringe or stills is not None or detail_views is not None):
        raise ValueError(
            "Select drift correction, still registration, detail or fringe cleanup"
        )
    if detail_views is not None and antialiased:
        raise ValueError("Detail correction is for classic capture fields only")
    if not drift and (reference is not None or focus is not None):
        raise ValueError("Reference or focus requires drift correction")
    if not clean_fringe and (mattes is not None or background is not None):
        raise ValueError("Foreground masks and plate RGB require fringe cleanup")
    if fixed_stills and stills is None:
        raise ValueError("Provide stills to attach without refinement")

    b = read_bundle(source)
    train = training_indices(b.num_views, b.splits)
    reserved = set(range(b.num_views)) - set(train.tolist())
    if b.frame_paths and len(b.frame_paths) != b.num_views:
        raise ValueError("Expected a frame path for each camera")
    held_paths = (
        {b.frame_paths[i].resolve() for i in reserved} if b.frame_paths else set()
    )
    requests = list(_requests(stills, fixed_stills)) if stills is not None else []
    ids = {v.id for v in b.stills}
    for view, _, _ in requests:
        if view.id in ids or view.image in held_paths:
            raise ValueError(f"Duplicate or reserved still {view.id!r}")
        ids.add(view.id)
    check_stills([view for view, _, _ in requests])
    if drift or clean_fringe:
        frames = _Frames(b) if images is None else _stack(images)
    need_observer = (
        drift or clean_fringe or any(mode != "fixed" for _, mode, _ in requests)
    )
    observe = (
        Observer(b, device=device, antialiased=antialiased) if need_observer else None
    )
    metadata = dict(b.manifest.get("metadata", {}))
    if drift:
        if progress:
            progress("Aligning overlapping training takes")
        if reference is not None:
            by_name = {str(i): i for i in b.take_ids.tolist()}
            if str(reference) not in by_name:
                raise ValueError("Unknown reference take ID")
            reference = by_name[str(reference)]
        W = refine_drift(b, frames, reference=reference, focus=focus, observer=observe)
        names = [t["name"] for t in metadata["takes"]] if "takes" in metadata else None
        metadata.update(
            orbit_metadata(
                W,
                b.take_ids,
                names=names,
                up=b.world_up,
                elevation=metadata.get("elevation_weight", 0.0),
            )
        )
        b = replace(b, W=W)

    views = list(b.stills)
    for view, mode, region in requests:
        if progress:
            progress(f"{mode} · {view.id}")
        if mode != "fixed":
            view = register_still(
                b, view, mode=mode, region=region, max_side=max_side, observer=observe
            )
        views.append(view)
    splats = b.splats
    if detail_views is not None:
        b = replace(b, stills=tuple(views))
        splats = resolve_detail(
            b,
            detail_views,
            eps2d=detail_variance,
            background=detail_background,
            progress=progress,
        )
        if clean_fringe:
            b = replace(b, splats=splats)
            observe = Observer(b, device=device, eps=detail_variance)
    if clean_fringe:
        if progress:
            progress(
                f"Measuring visible contributions over {len(train)} training views"
            )
        splats = filter_fringe(
            b, frames, mattes=_stack(mattes), background=background, observer=observe
        )
        if progress:
            progress(
                f"Retired {b.num_splats - len(splats['x'])} of {b.num_splats} primitives"
            )

    result = write_bundle(
        dest,
        W=b.W,
        K=b.K,
        resolution=b.resolution,
        splats=splats,
        units=b.manifest["units"],
        axes=b.manifest["axes"],
        splits=b.splits,
        metadata=metadata,
        points_mm=b.points_mm,
        colors_u8=b.colors_u8,
        frame_paths=[p.resolve() for p in b.frame_paths],
        matte_paths=[p.resolve() for p in b.matte_paths],
        stills=views,
        export_ply=export_ply,
    )
    issues = validate_bundle(result)
    if issues:
        raise RuntimeError(", ".join(issues))
    return result
