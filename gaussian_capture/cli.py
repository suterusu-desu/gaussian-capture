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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
