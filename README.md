# gaussian-capture

Calibrated multi-view 3D Gaussian Splatting capture, camera registration, visual-hull carving, EViL splat reconstruction, and `splat-bundle` export.

`gaussian-capture` is the subject-agnostic capture layer at the root of the modular character stack — zero GNM, zero Blender, and zero anatomical assumptions:

```text
gaussian-capture    ──►  splat-bundle (cameras + frames + 3DGS cloud)
                                │
                                ▼
gaussian-gnm-fit    ──►  shaped GNM v4 mesh + unbroken rig + lookdev (.head, planned .body)
                         ├──► gaussian-head-actor  (constrained, relightable 3DGS head actor)
                         └──► gaussian-hair-groom  (head-agnostic 3DGS-to-strands hair groom)
```

Companion repositories: [gaussian-gnm-fit](https://github.com/suterusu-desu/gaussian-gnm-fit) · [gaussian-head-actor](https://github.com/suterusu-desu/gaussian-head-actor) · [gaussian-hair-groom](https://github.com/suterusu-desu/gaussian-hair-groom). If you want an end-to-end animatable head, start with [gaussian-gnm-fit](https://github.com/suterusu-desu/gaussian-gnm-fit) (GNM mesh + lookdev) or [gaussian-head-actor](https://github.com/suterusu-desu/gaussian-head-actor) (volumetric 3DGS head), both of which call this library for capture and splat reconstruction.

## Install

Requires Git, [uv](https://docs.astral.sh/uv/), and Python 3.12 or newer.

```sh
git clone https://github.com/suterusu-desu/gaussian-capture
cd gaussian-capture
uv venv --python 3.12
```

Activate the environment (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` elsewhere), then install:

```sh
uv pip install -e ".[dev]"
```

Training splats requires an NVIDIA GPU, a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/), and `gsplat` (`uv pip install -e ".[cuda]"`). If `gsplat` fails to compile on Windows with MSVC, see [docs/WINDOWS_GSPLAT.md](docs/WINDOWS_GSPLAT.md).

## Input and Coordinate Conventions

The library consumes multi-view turntable clips or calibrated image sets of a motionless subject against a plain pale background, with small inter-frame camera steps and the full subject kept in frame.

- **How we validated it:** our own builds generated turnaround views of an invented character with an image model, then turned those views into 720 × 720 multi-view turntable clips (level orbit + crown-to-chin sweep) with a video model. Real filmed footage has not yet been tested end-to-end.
- **Units & defaults:** millimeters, with `+X` right, `+Y` down, and `+Z` forward. Defaults target bust-scale captures (`cut=True` in `carve` for open neck cuts and `max_radius=225.0` in `train_freespace_3dgs`); pass `cut=False` and `max_radius=None` (or a larger radius) for full bodies or arbitrary closed objects.

## Modules

| Module | Purpose |
| --- | --- |
| [`dense_register`](gaussian_capture/dense_register.py), [`dense_bundle`](gaussian_capture/dense_bundle.py), [`sfm`](gaussian_capture/sfm.py) | Solves camera poses and depth via GPU dense patch matching / bundle adjustment or COLMAP |
| [`carve`](gaussian_capture/carve.py) | Multi-view visual-hull voxel carving from silhouettes (`cut=True` for busts, `cut=False` for closed objects) |
| [`freespace`](gaussian_capture/freespace.py) | Free-space 3DGS optimization with optional degree-3 spherical harmonics and normal-axis alignment |
| [`error_volume`](gaussian_capture/error_volume.py) | Online tomographic error volume that relocates idle splats to high-error 3D regions at a fixed budget |
| [`backing`](gaussian_capture/backing.py) | Recovers foreground coverage from paired backdrop plates |
| [`relight`](gaussian_capture/relight/light.py) | Subject-agnostic linear lighting and Gaussian shading core |
| [`reconstruct`](gaussian_capture/reconstruct.py) | Standalone end-to-end capture pipeline (clips/folders → dense registration → optional carving → 3DGS → `splat-bundle`) |
| [`bundle`](gaussian_capture/bundle.py), [`export`](gaussian_capture/export.py) | Validated `gaussian-capture.bundle/1` directories plus 3DGRUT-compatible PLY and `KHR_gaussian_splatting` GLB export |

## Bundles and CLI

A `splat-bundle` is a self-contained handoff folder (`manifest.json`, `cameras.npz`, `splats.npz`) that downstream consumers like `gaussian-gnm-fit`, `gaussian-head-actor`, and `gaussian-hair-groom` read directly:

```sh
gaussian-capture reconstruct orbit.mp4 vertical.mp4 --out path/to/bundle --save-frames
gaussian-capture reconstruct body_orbit.mp4 --out path/to/body-bundle --closed --save-frames
gaussian-capture validate path/to/bundle
gaussian-capture info path/to/bundle
gaussian-capture export path/to/bundle --ply object.ply --glb object.glb
```

See the header of [`bundle.py`](gaussian_capture/bundle.py) for the exact schema.

## Tests

```sh
python -m pytest -q
```

All tests run on CPU without requiring CUDA or external downloads.

## Credits

Splat optimization uses [gsplat](https://github.com/nerfstudio-project/gsplat) and follows [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079). `error_volume` is an independent implementation of [EViL](https://arxiv.org/abs/2612.39566).

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
