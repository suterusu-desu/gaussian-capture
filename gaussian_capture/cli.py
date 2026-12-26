"""Command-line interface for gaussian-capture."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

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

    p_exp = sub.add_parser("export", help="Export a splat-bundle to PLY and/or KHR_gaussian_splatting GLB")
    p_exp.add_argument("bundle", type=Path)
    p_exp.add_argument("--ply", type=Path, default=None)
    p_exp.add_argument("--glb", type=Path, default=None)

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
    p_rec.add_argument("--out", type=Path, required=True, help="Output splat-bundle directory")
    p_rec.add_argument("--scene", type=Path, default=None, help="Optional pre-solved scene.npz (W, K, p/xyz, rgb)")
    p_rec.add_argument("--mattes", type=Path, default=None, help="Optional per-view mattes (.npy or image directory)")
    p_rec.add_argument("--hull", action="store_true", help="Carve a visual hull from --mattes to seed and bound splats")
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
    p_rec.add_argument("--max-spacing", type=float, default=9.0, help="Maximum neighbor spacing for seed points in mm")
    p_rec.add_argument("--epochs", type=int, default=10, help="Free-space 3DGS optimization epochs")
    p_rec.add_argument("--sh-epochs", type=int, default=0, help="Optional degree-3 SH upgrade epochs (0 to skip)")
    p_rec.add_argument("--bg", type=float, default=0.8, help="Background reflectance in [0, 1]")
    p_rec.add_argument("--error-budget", type=int, default=40_000, help="EViL error-volume budget (0 to disable)")
    p_rec.add_argument("--holdout-every", type=int, default=12, help="Reserve every N-th view for validation")
    p_rec.add_argument("--focal", type=float, default=2200.0, help="Initial focal guess in pixels for dense registration")
    p_rec.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    p_rec.add_argument("--save-frames", action="store_true", help="Save calibrated PNG frames (and mattes) into the bundle")
    p_rec.add_argument("--no-ply", action="store_true", help="Skip writing splat.ply alongside splat.npz")

    args = parser.parse_args(argv)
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
        attrs = cloud_to_gltf_attributes(b.splats, scale_to_meters=scale_m, flip_axes=True)
        if args.ply is not None:
            write_ply(args.ply, attrs)
            print(f"Wrote PLY: {args.ply}")
        if args.glb is not None:
            write_splat_glb(args.glb, attrs, extras={"source_schema": b.manifest["schema"]})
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
