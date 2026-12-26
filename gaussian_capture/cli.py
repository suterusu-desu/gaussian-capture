"""Command-line interface for gaussian-capture."""

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

from .bundle import read_bundle, validate_bundle
from .export import cloud_to_gltf_attributes, write_ply, write_splat_glb


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(
        prog="gaussian-capture",
        description="Subject-agnostic calibrated multiview 3DGS capture and splat-bundle tools.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate a splat-bundle directory")
    p_val.add_argument("bundle", type=Path)

    p_info = sub.add_parser("info", help="Print JSON summary of a splat-bundle")
    p_info.add_argument("bundle", type=Path)

    p_exp = sub.add_parser(
        "export", help="Export a splat-bundle to PLY and/or KHR_gaussian_splatting GLB"
    )
    p_exp.add_argument("bundle", type=Path)
    p_exp.add_argument("--ply", type=Path, default=None)
    p_exp.add_argument("--glb", type=Path, default=None)

    p_vis = sub.add_parser(
        "observe", help="Measure visibility and source RGB over the training views"
    )
    p_vis.add_argument("bundle", type=Path)
    p_vis.add_argument(
        "images", type=Path, help="Calibrated RGB uint8 .npy frame stack"
    )
    p_vis.add_argument("out", type=Path, help="New per-primitive observation .npz")
    p_vis.add_argument("--device", default="cuda")
    p_vis.add_argument(
        "--lines",
        action="store_true",
        help="Recover unoriented 3D tangents from image gradients",
    )
    p_vis.add_argument(
        "--eps", type=float, default=0.15, help="Rasterizer screen variance"
    )

    p_pol = sub.add_parser(
        "refine", help="Refine a bundle against native targets at fixed calibration"
    )
    p_pol.add_argument("bundle", type=Path)
    p_pol.add_argument("targets", type=Path, help="RGB uint8 .npy, in view order")
    p_pol.add_argument("--out", type=Path, required=True)
    p_pol.add_argument(
        "--bg-rgb",
        type=float,
        nargs=3,
        required=True,
        help="Target RGB background in [0,1]",
    )
    p_pol.add_argument(
        "--photos",
        type=Path,
        help="Aligned original photographic .npy stack for a paired pass",
    )
    p_pol.add_argument(
        "--strength", type=float, default=1.0, help="Photo and transmission weight"
    )
    p_pol.add_argument(
        "--transmission",
        action="store_true",
        help="Constrain repeated optical-depth errors with paired photographs",
    )
    p_pol.add_argument("--epochs", type=int, default=12)
    p_pol.add_argument(
        "--extra",
        type=int,
        default=0,
        help="Extra primitive capacity to divide long axes",
    )
    p_pol.add_argument(
        "--error-budget",
        type=int,
        default=0,
        help="Tomographic error budget, before a paired pass",
    )
    p_pol.add_argument("--crossing", type=float, default=0.0)
    p_pol.add_argument("--view-ratio", type=float, default=1.0)
    p_pol.add_argument("--seed", type=int, default=101)
    p_pol.add_argument("--device", default="cuda")
    p_pol.add_argument("--no-ply", action="store_true")

    p_rec = sub.add_parser(
        "reconstruct",
        help="Reconstruct calibrated multi-view clips or image folders into a splat-bundle",
    )
    p_rec.add_argument(
        "sources",
        nargs="+",
        type=Path,
        help="One or more video files, image directories, or RGB uint8 .npy frame stacks",
    )
    p_rec.add_argument(
        "--out", type=Path, required=True, help="Output splat-bundle directory"
    )
    p_rec.add_argument(
        "--scene",
        type=Path,
        default=None,
        help="Optional pre-solved scene.npz (W, K, p/xyz, rgb)",
    )
    p_rec.add_argument(
        "--mattes",
        type=Path,
        default=None,
        help="Optional per-view mattes (.npy or image directory)",
    )
    p_rec.add_argument(
        "--hull",
        action="store_true",
        help="Carve a visual hull from --mattes to seed and bound splats",
    )
    p_rec.add_argument(
        "--closed",
        action="store_true",
        help="Treat subject as closed (skip bust neck-cut logic and default to unbounded point radius)",
    )
    p_rec.add_argument(
        "--max-radius",
        type=float,
        default=None,
        help="Maximum seed point radius in mm (defaults to 225 mm, or unbounded when --closed; pass 0 for unbounded)",
    )
    p_rec.add_argument(
        "--max-spacing",
        type=float,
        default=9.0,
        help="Maximum neighbor spacing for seed points in mm",
    )
    p_rec.add_argument(
        "--growth-steps",
        type=int,
        default=4290,
        help="Adaptive growth steps before fusion (0 skips)",
    )
    p_rec.add_argument(
        "--crossing",
        type=float,
        help="Angular balance and extra fraction on overlapping takes [0, 1)",
    )
    p_rec.add_argument(
        "--directional",
        action="store_true",
        help="Resolve residual split directions from multiple takes",
    )
    p_rec.add_argument(
        "--view-ratio",
        type=float,
        default=1.0,
        help="Fraction eligible for SH after a gradient probe",
    )
    p_rec.add_argument(
        "--holdout", nargs="+", type=int, help="Explicit zero-based validation indices"
    )
    p_rec.add_argument(
        "--bg-rgb",
        nargs=3,
        type=float,
        help="Second RGB plate in [0,1] for matted targets",
    )
    p_rec.add_argument(
        "--epochs", type=int, default=10, help="Free-space 3DGS optimization epochs"
    )
    p_rec.add_argument(
        "--sh-epochs",
        type=int,
        default=0,
        help="Optional degree-3 SH upgrade epochs (0 to skip)",
    )
    p_rec.add_argument(
        "--bg", type=float, default=0.8, help="Background reflectance in [0, 1]"
    )
    p_rec.add_argument(
        "--error-budget",
        type=int,
        default=40_000,
        help="EViL error-volume budget (0 to disable)",
    )
    p_rec.add_argument(
        "--holdout-every",
        type=int,
        default=12,
        help="Reserve every N-th view for validation",
    )
    p_rec.add_argument(
        "--focal",
        type=float,
        default=2200.0,
        help="Initial focal guess in pixels for dense registration",
    )
    p_rec.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    p_rec.add_argument(
        "--save-frames",
        action="store_true",
        help="Save calibrated PNG frames (and mattes) into the bundle",
    )
    p_rec.add_argument(
        "--no-ply",
        action="store_true",
        help="Skip writing splat.ply alongside splat.npz",
    )

    args = parser.parse_args(argv)
    if args.cmd == "refine":
        from .refine import refine_bundle

        out = refine_bundle(
            args.bundle,
            args.targets,
            args.out,
            background=args.bg_rgb,
            photos=args.photos,
            strength=args.strength,
            transmission=args.transmission,
            epochs=args.epochs,
            extra=args.extra,
            error_budget=args.error_budget,
            crossing=args.crossing,
            view_ratio=args.view_ratio,
            seed=args.seed,
            device=args.device,
            export_ply=not args.no_ply,
        )
        print(f"Wrote refined splat-bundle: {out}")
        return 0
    if args.cmd == "observe":
        from .visibility import measure

        count = measure(
            args.bundle,
            args.images,
            args.out,
            device=args.device,
            eps=args.eps,
            lines=args.lines,
        )
        print(f"Observed {count} splats in training images")
        return 0
    if args.cmd == "validate":
        issues = validate_bundle(args.bundle)
        if issues:
            for item in issues:
                print(f"ERROR: {item}", file=sys.stderr)
            return 1
        print(f"OK: valid splat-bundle at {args.bundle}")
        return 0
    if args.cmd == "info":
        b = read_bundle(args.bundle)
        print(
            json.dumps(
                {
                    "schema": b.manifest["schema"],
                    "num_views": b.num_views,
                    "resolution": list(b.resolution),
                    "num_splats": b.num_splats,
                    "sh_degree": b.sh_degree,
                    "units": b.manifest.get("units"),
                    "axes": b.manifest.get("axes"),
                    "has_points": b.points_mm is not None,
                    "has_ply": b.ply_path is not None,
                },
                indent=2,
            )
        )
        return 0
    if args.cmd == "export":
        b = read_bundle(args.bundle)
        scale_m = 0.001 if b.manifest.get("units") == "millimeters" else 1.0
        attrs = cloud_to_gltf_attributes(
            b.splats, scale_to_meters=scale_m, flip_axes=True
        )
        if args.ply is not None:
            write_ply(args.ply, attrs)
            print(f"Wrote PLY: {args.ply}")
        if args.glb is not None:
            write_splat_glb(
                args.glb, attrs, extras={"source_schema": b.manifest["schema"]}
            )
            print(f"Wrote GLB: {args.glb}")
        if args.ply is None and args.glb is None:
            parser.error("Specify --ply and/or --glb")
        return 0
    if args.cmd == "reconstruct":
        from .reconstruct import reconstruct_bundle

        if args.max_radius is None:
            max_radius = None if args.closed else 225.0
        elif args.max_radius <= 0:
            max_radius = None
        else:
            max_radius = args.max_radius

        out = reconstruct_bundle(
            args.sources,
            args.out,
            scene_npz=args.scene,
            mattes=args.mattes,
            hull=args.hull,
            closed=args.closed,
            max_spacing=args.max_spacing,
            max_radius=max_radius,
            growth_steps=args.growth_steps,
            crossing=args.crossing,
            directional=args.directional,
            view_ratio=args.view_ratio,
            holdout=args.holdout,
            bg_rgb=tuple(args.bg_rgb) if args.bg_rgb is not None else None,
            epochs=args.epochs,
            sh_epochs=args.sh_epochs,
            bg_value=args.bg,
            error_budget=args.error_budget,
            holdout_every=args.holdout_every,
            focal=args.focal,
            device=args.device,
            save_frames=args.save_frames,
            export_ply=not args.no_ply,
        )
        print(f"Wrote splat-bundle: {out}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
