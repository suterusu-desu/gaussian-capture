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
    sub.add_parser("olat", help="Calibrate and invert a moving-light observation")
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] == "olat":
        from .relight.olat_cli import main as olat_main

        return olat_main(arguments[1:])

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

    p_turn = sub.add_parser(
        "views", help="Render a bundle from new cameras, with a stills manifest"
    )
    p_turn.add_argument("bundle", type=Path)
    p_turn.add_argument("out", type=Path, help="New folder for the pictures")
    p_turn.add_argument(
        "--yaw", type=float, nargs="+", default=[-40.0, -20.0, 0.0, 20.0, 40.0]
    )
    p_turn.add_argument("--pitch", type=float, nargs="+", default=[0.0])
    p_turn.add_argument(
        "--reference", type=int, default=0, help="Capture camera at zero yaw and pitch"
    )
    p_turn.add_argument(
        "--target", type=float, nargs=3, help="Point to turn around, in capture units"
    )
    p_turn.add_argument("--width", type=float, help="Span of a picture, capture units")
    p_turn.add_argument("--size", type=int, default=1536)
    p_turn.add_argument("--tags", nargs="*", default=[])
    p_turn.add_argument("--device", default="cuda")

    p_balance = sub.add_parser("balance", help="Refit opaque outline and still color at fixed geometry")
    p_balance.add_argument("bundle", type=Path)
    p_balance.add_argument("targets", type=Path, help="Composited RGB .npy stack")
    p_balance.add_argument("--photos", type=Path, required=True, help="Original RGB .npy stack")
    p_balance.add_argument("--background", nargs=3, type=float, required=True)
    p_balance.add_argument("--color-still", help="Registered still ID for broad angular color")
    p_balance.add_argument("--steps", type=int, default=360, help="Angular training steps with a still")
    p_balance.add_argument("--out", type=Path, required=True)
    p_balance.add_argument("--no-ply", action="store_true")
    p_balance.add_argument("--device", default="cuda")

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
    p_pol.add_argument(
        "--save-error-evidence",
        action="store_true",
        help="Retain the error field and relocation evidence from --error-budget",
    )
    p_pol.add_argument("--crossing", type=float)
    p_pol.add_argument("--elevation-weight", type=float)
    p_pol.add_argument("--view-ratio", type=float, default=1.0)
    p_pol.add_argument("--seed", type=int, default=101)
    p_pol.add_argument("--device", default="cuda")
    p_pol.add_argument("--no-ply", action="store_true")
    p_pol.add_argument(
        "--surface", type=Path, help="Keep splats on this measured surface"
    )
    p_pol.add_argument("--surface-band", type=float, default=0.3)
    p_pol.add_argument(
        "--opaque-edges", action="store_true",
        help="Refit unstable silhouette colours from opaque interiors of paired photos",
    )

    p_reg = sub.add_parser(
        "register", help="Calibrate one or more paths and save a scene"
    )
    p_reg.add_argument("sources", nargs="+", type=Path)
    p_reg.add_argument("--out", required=True, type=Path)
    p_reg.add_argument("--focal", type=float, default=2200.0)
    p_reg.add_argument("--device", default="cuda")

    p_surf = sub.add_parser(
        "surface", help="Measure the surface of a calibrated capture from its frames"
    )
    p_surf.add_argument("capture", type=Path, help="Bundle or registered scene.npz")
    p_surf.add_argument(
        "images",
        nargs="*",
        type=Path,
        help="Frames in camera order. Optional for a bundle with saved frames",
    )
    p_surf.add_argument("--out", required=True, type=Path)
    p_surf.add_argument("--voxel", type=float, default=0.8, help="In capture units")
    p_surf.add_argument("--stride", type=int, default=3, help="Pixel spacing")
    p_surf.add_argument(
        "--from-splats", action="store_true",
        help="Fuse visible splat depths instead of matching photographs",
    )
    p_surf.add_argument("--max-views", type=int, help="Training cameras for splat depth fusion")
    p_surf.add_argument("--device", default="cuda")

    p_set = sub.add_parser(
        "settle", help="Correct slow drift of registered cameras by the outlines of the subject"
    )
    p_set.add_argument("scene", type=Path, help="Registered scene.npz")
    p_set.add_argument("images", nargs="+", type=Path, help="Frames in camera order")
    p_set.add_argument("--out", required=True, type=Path)
    p_set.add_argument("--rounds", type=int, default=3)
    p_set.add_argument("--views", type=int, default=256, help="Frames that make the model")
    p_set.add_argument(
        "--outline", type=float, default=0.1, help="Weight of the outlines against the matches"
    )
    p_set.add_argument("--device", default="cuda")

    p_move = sub.add_parser(
        "move", help="Bring a bundle into the frame of another capture of the same subject"
    )
    p_move.add_argument("bundle", type=Path)
    p_move.add_argument("--surface", required=True, type=Path, help="Measured surface of the bundle")
    p_move.add_argument("--onto", required=True, type=Path, help="Measured surface of the other capture")
    p_move.add_argument("--out", required=True, type=Path)
    p_move.add_argument("--surface-out", type=Path, help="Write the moved surface here")

    p_place = sub.add_parser(
        "place", help="Find the cameras of single stills on a trained field"
    )
    p_place.add_argument("bundle", type=Path)
    p_place.add_argument("stills", type=Path, help="JSON list of stills with rough cameras")
    p_place.add_argument("--out", required=True, type=Path)
    p_place.add_argument("--background", nargs=3, type=float, required=True)
    p_place.add_argument("--device", default="cuda")

    p_cut = sub.add_parser(
        "cutout", help="Put a solid subject from a pale studio onto another backdrop"
    )
    p_cut.add_argument("sources", nargs="+", type=Path, help="Frames in camera order")
    p_cut.add_argument("--background", nargs=3, type=float, required=True)
    p_cut.add_argument("--out", required=True, type=Path, help="New .npy for `refine`")
    p_cut.add_argument("--photos", type=Path, help="Also write the plain frames, joined")

    p_close = sub.add_parser(
        "closeup", help="Add the fine detail of a few large stills to a trained field"
    )
    p_close.add_argument("bundle", type=Path)
    p_close.add_argument("targets", type=Path, help="RGB uint8 .npy the field was trained on")
    p_close.add_argument("--photos", type=Path, help="Original studio RGB .npy for measured interior opacity")
    p_close.add_argument("stills", type=Path, help="JSON list of stills with rough cameras")
    p_close.add_argument("--out", required=True, type=Path)
    p_close.add_argument("--background", nargs=3, type=float, required=True)
    p_close.add_argument("--surface", type=Path, help="Keep splats on this measured surface")
    p_close.add_argument("--surface-band", type=float, default=0.3)
    p_close.add_argument("--unit", type=float, default=1.0, help="Capture units per mm")
    p_close.add_argument(
        "--coarse", type=float, default=2.0, help="Detail below this size, in mm, is from the stills"
    )
    p_close.add_argument("--detail", type=float, default=0.25, help="Splat distance in mm")
    p_close.add_argument("--budget", type=int, default=1_800_000, help="Most splats in all")
    p_close.add_argument("--steps", type=int, default=12000)
    p_close.add_argument(
        "--color-still", action="append", default=[], metavar="ID",
        help="Also fit broad colour from this registered still (repeatable)",
    )
    p_close.add_argument("--preview", type=Path, help="Folder for the prepared pictures")
    p_close.add_argument("--device", default="cuda")

    p_align = sub.add_parser(
        "align", help="Refine crossing camera paths and register independent stills"
    )
    p_align.add_argument("bundle", type=Path)
    p_align.add_argument("--out", type=Path, required=True)
    p_align.add_argument(
        "--images", type=Path, help="Original RGB uint8 .npy in camera order"
    )
    p_align.add_argument(
        "--drift", action="store_true", help="Fit one rigid correction per moving take"
    )
    p_align.add_argument("--reference", help="Anchor take ID, defaults to first")
    p_align.add_argument(
        "--focus",
        type=float,
        nargs=6,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
        help="Give extra weight to a stable region in bundle units",
    )
    p_align.add_argument(
        "--stills", type=Path, help="JSON array of still pinholes with original images"
    )
    p_align.add_argument(
        "--fixed-stills",
        action="store_true",
        help="Attach already calibrated exposures",
    )
    p_align.add_argument(
        "--max-side",
        type=int,
        default=1792,
        help="Longest side of final matching level",
    )
    p_align.add_argument(
        "--clean-fringe",
        action="store_true",
        help="Cull confirmed pale exterior contaminants",
    )
    p_align.add_argument(
        "--detail-view",
        action="append",
        help="Correct under-resolved streaks against this still ID (repeatable, CPU)",
    )
    p_align.add_argument(
        "--detail-variance",
        type=float,
        default=0.15,
        help="Classic rasterizer variance of the original fit, in squared pixels",
    )
    p_align.add_argument(
        "--detail-background",
        type=float,
        nargs=3,
        metavar=("R", "G", "B"),
        default=0.8,
        help="Studio background RGB of the detail images in [0,1]",
    )
    p_align.add_argument(
        "--mattes", type=Path, help="Optional foreground uint8 N x H x W .npy"
    )
    p_align.add_argument(
        "--plate", type=float, nargs=3, help="Known pale studio plate RGB [0,1]"
    )
    p_align.add_argument("--device", default="cpu")
    p_align.add_argument(
        "--antialiased",
        action="store_true",
        help="Apply projected opacity compensation",
    )
    p_align.add_argument("--no-ply", action="store_true")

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
        "--surface",
        type=Path,
        default=None,
        help="Output of `surface` for this scene. Splats start and stay on it",
    )
    p_rec.add_argument(
        "--surface-band",
        type=float,
        default=0.3,
        help="How far a splat may leave that surface, in mm",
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

    for command in (p_reg, p_rec):
        command.add_argument(
            "--extra-orbits",
            action="extend",
            nargs="+",
            type=Path,
            default=[],
            help="Additional orbit or sweep sources, appended in order",
        )
        command.add_argument(
            "--world-up",
            type=float,
            nargs=3,
            help="World vertical in calibrated coordinates",
        )
        command.add_argument(
            "--stride", type=int, default=10, help="Dense pixel-grid spacing"
        )
        command.add_argument(
            "--pixels-per-unit",
            type=float,
            help="Reference path image scale in pixels per scene unit at the subject center",
        )
        command.add_argument(
            "--seed-radius",
            type=float,
            help="Bound dense seed distance to the subject center in scene units (zero disables)",
        )
        command.add_argument(
            "--fixed-focals",
            type=float,
            nargs="+",
            metavar="PX",
            help="Lock one known focal length in pixels per path, in source order",
        )
    p_rec.add_argument(
        "--elevation-weight",
        type=float,
        default=0.0,
        help="Extra weight on underrepresented elevations [0, 1]",
    )

    p_audit = sub.add_parser(
        "audit", help="Check calibrated angular coverage and occlusion"
    )
    p_audit.add_argument("source", type=Path, help="Bundle directory or scene .npz")
    p_audit.add_argument(
        "--surface",
        type=Path,
        help="Registered surface .npz (vertices, triangles, optional region masks)",
    )
    p_audit.add_argument("--resolution", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    p_audit.add_argument("--out", type=Path, required=True, help="New coverage .npz")
    p_audit.add_argument("--json", type=Path, help="Also write a JSON summary")
    p_audit.add_argument("--split", choices=("train", "all"), default="train")
    p_audit.add_argument("--world-up", type=float, nargs=3)
    p_audit.add_argument(
        "--max-incidence",
        type=float,
        default=80.0,
        help="Surface incidence limit in degrees",
    )
    p_audit.add_argument(
        "--min-parallax",
        type=float,
        default=10.0,
        help="Minimum useful acute angle in degrees",
    )
    p_audit.add_argument(
        "--min-elevation",
        type=float,
        default=12.0,
        help="Minimum elevation span in degrees",
    )
    p_audit.add_argument(
        "--min-azimuth",
        type=float,
        default=30.0,
        help="Minimum azimuth span in each tilted band",
    )
    p_audit.add_argument(
        "--max-samples",
        type=int,
        default=8192,
        help="Maximum sampled centers without a surface",
    )
    p_audit.add_argument(
        "--backend", choices=("auto", "numpy", "embree"), default="auto"
    )
    args = parser.parse_args(arguments)
    if args.cmd == "align":
        from .calibrate import align_bundle

        out = align_bundle(
            args.bundle,
            args.out,
            images=args.images,
            drift=args.drift,
            reference=args.reference,
            focus=args.focus,
            stills=args.stills,
            fixed_stills=args.fixed_stills,
            max_side=args.max_side,
            detail_views=args.detail_view,
            detail_variance=args.detail_variance,
            detail_background=args.detail_background,
            clean_fringe=args.clean_fringe,
            antialiased=args.antialiased,
            mattes=args.mattes,
            background=args.plate,
            device=args.device,
            export_ply=not args.no_ply,
            progress=lambda line: print(line, flush=True),
        )
        print(f"Wrote aligned splat-bundle: {out}")
        return 0
    if args.cmd == "audit":
        from .coverage import audit_path

        if args.out.suffix.lower() != ".npz" or args.out.exists():
            parser.error("Choose a new .npz output path")
        if args.json is not None and (
            args.json.suffix.lower() != ".json" or args.json.exists()
        ):
            parser.error("Choose a new .json summary path")
        result = audit_path(
            args.source,
            args.surface,
            resolution=args.resolution,
            split=args.split,
            up=args.world_up,
            max_incidence=args.max_incidence,
            min_parallax=args.min_parallax,
            min_elevation=args.min_elevation,
            min_azimuth=args.min_azimuth,
            backend=args.backend,
            max_samples=args.max_samples,
        )
        summary = json.dumps(result.summary, indent=2, allow_nan=False)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
        result.save(args.out)
        if args.json is not None:
            with args.json.open("x", encoding="utf8") as stream:
                stream.write(summary + "\n")
        print(summary)
        return 0
    if args.cmd == "register":
        import numpy as np

        from .reconstruct import register_orbits

        if args.out.suffix.lower() != ".npz" or args.out.exists():
            parser.error("Use a new .npz path for the calibrated scene")
        scene = register_orbits(
            args.sources,
            extra_orbits=args.extra_orbits,
            world_up=args.world_up,
            pixels_per_unit=args.pixels_per_unit,
            seed_radius=args.seed_radius,
            fixed_focals=args.fixed_focals,
            focal=args.focal,
            stride=args.stride,
            device=args.device,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as stream:
            np.savez_compressed(stream, **scene)
        print(
            f"Registered {len(scene['W'])} cameras from {len(scene['take_names'])} takes"
        )
        return 0
    if args.cmd == "settle":
        from .settle import settle_scene

        if args.out.suffix.lower() != ".npz" or args.out.exists():
            parser.error("Use a new .npz path for the settled cameras")
        settle_scene(
            args.scene,
            args.images,
            args.out,
            rounds=args.rounds,
            views=args.views,
            outline=args.outline,
            device=args.device,
            say=lambda *text: print("settle", *text, flush=True),
        )
        return 0
    if args.cmd == "surface":
        import numpy as np

        from .reconstruct import _load_clips
        from .surface import measure_capture

        if args.out.suffix.lower() != ".npz" or args.out.exists():
            parser.error("Use a new .npz path for the measured surface")
        if args.from_splats:
            from .splat_surface import write_surface

            if args.images:
                parser.error("--from-splats uses a bundle without extra images")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            surface = write_surface(
                args.capture, args.out, voxel=args.voxel, device=args.device,
                maximum=128 if args.max_views is None else args.max_views,
            )
            print(f"{len(surface)} points from the visible volume")
            return 0
        if args.max_views is not None:
            parser.error("--max-views needs --from-splats")
        images = None
        if args.images:
            images = np.concatenate(list(_load_clips(args.images, ()).values()))
        result = measure_capture(
            args.capture,
            images,
            voxel=args.voxel,
            stride=args.stride,
            device=args.device,
            say=lambda *text: print("surface", *text, flush=True),
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.save(args.out)
        return 0
    if args.cmd == "cutout":
        import numpy as np

        from .cutout import cut_out
        from .reconstruct import _load_clips

        if any(p is not None and p.exists() for p in (args.out, args.photos)):
            parser.error("Use new .npy paths for the frames")
        frames = np.concatenate(list(_load_clips(args.sources, ()).values()))
        np.save(args.out, cut_out(frames, args.background))
        if args.photos is not None:
            np.save(args.photos, frames)
        return 0
    if args.cmd == "place":
        from .placing import place_stills

        place_stills(
            args.bundle, args.stills, args.out, background=args.background, device=args.device,
            say=lambda *text: print("place", *text, flush=True),
        )  # fmt: skip
        return 0
    if args.cmd == "move":
        from .moving import move_capture

        report = move_capture(
            args.bundle, args.surface, args.onto, args.out, surface_out=args.surface_out
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.cmd == "closeup":
        from .closeup import etch_bundle

        options = {k: v for k, v in vars(args).items() if k != "cmd"}
        paths = [options.pop(k) for k in ("bundle", "targets", "stills", "out")]
        etch_bundle(
            *paths,
            say=lambda *text: print("closeup", *text, flush=True),
            **options,
        )
        return 0
    if args.cmd == "views":
        from .turntable import render_views

        options = {k: v for k, v in vars(args).items() if k != "cmd"}
        print("Wrote", render_views(options.pop("bundle"), options.pop("out"), **options))
        return 0
    if args.cmd == "balance":
        from .opaque import balance

        out = balance(
            args.bundle, args.targets, args.photos, args.background, args.out,
            still=args.color_still, steps=args.steps, device=args.device, export_ply=not args.no_ply,
        )
        print("Wrote", out)
        return 0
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
            opaque_edges=args.opaque_edges,
            epochs=args.epochs,
            extra=args.extra,
            error_budget=args.error_budget,
            save_error_evidence=args.save_error_evidence,
            crossing=args.crossing,
            elevation=args.elevation_weight,
            view_ratio=args.view_ratio,
            seed=args.seed,
            device=args.device,
            surface=args.surface,
            surface_band=args.surface_band,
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
                    "num_stills": len(b.stills),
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
            extra_orbits=args.extra_orbits,
            world_up=args.world_up,
            elevation=args.elevation_weight,
            stride=args.stride,
            mattes=args.mattes,
            hull=args.hull,
            closed=args.closed,
            max_spacing=args.max_spacing,
            max_radius=max_radius,
            growth_steps=args.growth_steps,
            surface=args.surface,
            surface_band=args.surface_band,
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
            pixels_per_unit=args.pixels_per_unit,
            seed_radius=args.seed_radius,
            fixed_focals=args.fixed_focals,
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
