# SPDX-License-Identifier: MIT
"""Invert a measured, separately tracked single-emitter recording."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .olat import Gates, Options, Surface, Tracking, frames, solve_clips


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="gaussian-capture olat",
        description="Direct single-light calibration against a triangle proxy.",
    )
    parser.add_argument(
        "--surface", type=Path, required=True, help="Calibrated proxy NPZ"
    )
    parser.add_argument(
        "--olat-clip",
        type=Path,
        action="append",
        required=True,
        help="Video or NPZ with uint8 srgb or float linear",
    )
    parser.add_argument(
        "--tracking",
        type=Path,
        action="append",
        required=True,
        help="NPZ with K, W, masks, markers, tracks",
    )
    parser.add_argument("--out", type=Path, required=True, help="Result NPZ")
    parser.add_argument(
        "--distance", type=float, help="Initial radius of light path in scene units"
    )
    parser.add_argument(
        "--radius", type=float, default=0.0, help="Physical radius of emitter"
    )
    parser.add_argument(
        "--median-albedo",
        type=float,
        default=0.25,
        help="Median linear reflectance for global scale if no prior is supplied",
    )
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--landmark-px", type=float, default=2.0)
    parser.add_argument("--contour-px", type=float, default=4.0)
    parser.add_argument("--min-iou", type=float, default=0.94)
    parser.add_argument("--no-bulb", action="store_true")
    parser.add_argument(
        "--reserve-every",
        type=int,
        help="Withhold and replay every Nth exposure from zero, in addition to held_frames",
    )
    parser.add_argument(
        "--backend", choices=("auto", "embree", "numpy"), default="auto"
    )
    args = parser.parse_args(argv)
    if len(args.tracking) != len(args.olat_clip):
        parser.error("give one --tracking file per --olat-clip, in the same order")
    if args.out.exists() or args.out.suffix.lower() != ".npz":
        parser.error("choose a new .npz output file")
    if len({p.resolve() for p in args.olat_clip}) != len(args.olat_clip):
        parser.error("do not count the same clip twice")
    surface = Surface.load(args.surface)
    options = Options(
        distance=args.distance,
        radius=args.radius,
        median_albedo=args.median_albedo,
        iterations=args.iterations,
    )
    gates = Gates(
        landmark_px=args.landmark_px, contour_px=args.contour_px, iou=args.min_iou
    )
    if args.reserve_every is not None and args.reserve_every < 2:
        parser.error("--reserve-every must be at least 2")

    def tracking(path):
        tr = Tracking.load(path)
        if args.reserve_every is None:
            return tr
        tr = tr.validate()
        held = np.arange(len(tr.masks)) % args.reserve_every == 0
        if tr.held_frames is not None:
            held |= tr.held_frames
        return replace(tr, held_frames=held)

    pairs = (
        (frames(path), tracking(data))
        for path, data in zip(args.olat_clip, args.tracking, strict=True)
    )
    result = solve_clips(
        surface,
        pairs,
        gates=gates,
        options=options,
        detect=not args.no_bulb,
        backend=args.backend,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.out)
    print(json.dumps(result.summary(), indent=2))


if __name__ == "__main__":
    main()
