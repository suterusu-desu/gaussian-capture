# gaussian-capture

Calibrated multi-view 3D Gaussian Splatting capture, camera registration, visual-hull carving, EViL splat reconstruction, and `splat-bundle` export.

Use [multiple orbits and coverage diagnostics](docs/ORBITS.md) for bright captures. Use [single-lamp photometric calibration](docs/OLAT.md) for separate moving-light sweeps against a known surface.

`gaussian-capture` is the subject-agnostic capture layer at the root of the modular character stack — zero GNM, zero Blender, and zero anatomical assumptions:

```text
gaussian-capture    ──►  splat-bundle (cameras + frames + 3DGS cloud)
                                │
                                ▼
gaussian-gnm-fit    ──►  shaped GNM v4 mesh + unbroken rig + lookdev (.head and .body)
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

A `splat-bundle` is a self-contained handoff folder (`manifest.json`, `cameras.npz`, `splat.npz`) that downstream consumers like `gaussian-gnm-fit`, `gaussian-head-actor`, and `gaussian-hair-groom` read directly:

```sh
gaussian-capture reconstruct orbit.mp4 vertical.mp4 --out path/to/bundle --save-frames
gaussian-capture reconstruct body_orbit.mp4 --out path/to/body-bundle --closed --save-frames
gaussian-capture validate path/to/bundle
gaussian-capture info path/to/bundle
gaussian-capture export path/to/bundle --ply object.ply --glb object.glb
```

See the header of [`bundle.py`](gaussian_capture/bundle.py) for the exact schema.

Use [`gaussian-capture align`](docs/ALIGNMENT.md) to correct drift between
paths, register original photographs or remove pale backing trapped in
fine strands. Its optional [detail pass](docs/ALIGNMENT.md#streaks-at-higher-magnification)
uses those images to test thin streaks before changing the 3D field.

To fit a mesh, [measure the surface](docs/SURFACE.md) with `gaussian-capture
surface` instead of reading depth from the splats.

## Reconstructing fine detail

Use full-resolution, synchronized stacks. The commands below use three aligned
inputs in calibration order.

* `photos.npy` contains the original RGB uint8 images on a gray backing.
* `targets.npy` contains that same subject composited on a contrasting
  background. Supply its actual RGB triplet in [0, 1]. An alpha-only stack
  can seed carving, but cannot supervise the second RGB plate.
* `scene.npz` contains world-to-camera `W`, pixel intrinsics `K`, seed
  points `p` in millimetres and uint8 `rgb`. Optionally include a length-N
  `take_ids` vector and fixed, disjoint `train`, `val` index vectors.
  If you need a strict holdout, register using training images separately
  and provide the calibrated scene. Automatic registration uses all inputs.

```sh
gaussian-capture reconstruct photos.npy --scene scene.npz --mattes targets.npy --hull --bg 0.8 --bg-rgb 0.1 0.1 0.1 --growth-steps 4200 --directional --crossing 0.15 --sh-epochs 10 --view-ratio 0.2 --out coarse
gaussian-capture refine coarse targets.npy --bg-rgb 0.1 0.1 0.1 --extra 30000 --error-budget 40000 --save-error-evidence --crossing 0.15 --view-ratio 0.2 --out detail
gaussian-capture refine detail targets.npy --bg-rgb 0.1 0.1 0.1 --photos photos.npy --out fine
gaussian-capture validate fine
gaussian-capture observe fine photos.npy observations.npz --lines
```

Reconstruction first grows a sparse initialization by splitting visible
high-gradient supports. Set `--growth-steps 0` to disable it. With multiple
takes, `--crossing` balances angular coverage and gives extra weight to
intersections. `--directional` uses cross-take error votes to choose a split
axis. Sparse SH selection uses a gradient probe and requires at least two SH
epochs. A downstream material solver should still separate specular reflectance.

Each optional refinement writes a new volume and keeps calibration and
held indices fixed. `--extra` is an upper bound on additional primitives.
The error budget moves underused capacity into residual detail after two
uniform epochs. Run this before a paired pass. The paired pass checks
unsupported material against exterior rays and measures transmission on
both plates. A misregistered matte can damage detail, so inspect motion
against both backings before choosing a stage.

To inspect where capacity went, `--save-error-evidence` retains the field
at the end of the two uniform epochs in `detail/error-evidence.npz`.
The switch requires a positive error budget. Keep the allocating bundle.
A later stage can inherit its geometry while changing its image errors.

```python
from gaussian_capture import error_surface, read_bundle, read_error_evidence, project_error

b = read_bundle("detail")
e = read_error_evidence("detail", source="coarse", targets="targets.npy")
i = b.splits["val"][0]  # use a reserved camera when available
camera = b.W[i], b.K[i], b.resolution[::-1]
free = project_error(e, *camera)
weighted = project_error(e, *camera, surface=error_surface(e, *camera))
print(len(e["sources"]), "relocations")
```

The `error_surface` function composites the pre-relocation splats at the
chosen resolution. Install `align` to accelerate it. You can instead supply
`surface=(mean_z, variance_z, transmittance)` from another renderer using
the same camera, pixel grid and bundle units. The CPU replay
integrates the saved ellipsoids without fitting. Compare both projections
with measured error in a reserved view. The field cannot distinguish a
missing surface from an extra one or resolve depth without parallax.

The reader checks the archive digest, refinement settings and output.
The optional input paths also verify geometry, radiance, calibration,
training split and training pixels. `centers`, `rotations`, `scales` and
`opacity` describe splat rows just before relocation. `score`, `weight`,
`seen` (projected footprint count), `impact`, `gradient` and per-take
`votes` accumulated while the model was changing. `sources`,
`destinations` and `axes` record actual moves, possibly none. The
saved field predates later epochs and is not a final quality score.

If dense stacks remain opaque at shallow angles, repeat the paired pass
on its output with `--transmission`. This compares the ray's optical
depth against a local upper bound, then corrects the affected primitives
together before refitting. It needs multiple independent views where a
feature is in silhouette. Check the underside and fine foreground strands
for lost coverage. Use only paired plates with matching geometry.

`observe` uses compositing weights to estimate colour, variance, visible
mass, view count and optional unoriented tangents for each primitive. Low
confidence can indicate weak texture or insufficient angular coverage.
Recompute observations after calibration or primitive edits. The geometry
fingerprint includes the training indices. For attribution on an individual
ray, see [contributions.py](gaussian_capture/contributions.py). For an
optional screen-space prefilter of unresolved edge-on sheets, see
[footprint.py](gaussian_capture/footprint.py). Use the filtered covariance
only for that draw. Never serialize it as world geometry.

### Signed feature images on CPU

For a multi-view fit, accumulate visible coverage and signed changes in one
pass. Use the same posed geometry, filter and opacity for the change and
its control. `eligible` is a length-N Boolean mask and `delta` has shape
N×S×3 for S nonzero strengths. Set attributes to zero on ineligible
primitives so they still attenuate the layers behind them.

```python
import numpy as np
from gaussian_capture.contributions import PinholeTrace

local = K.copy()
local[:2, 2] -= [left, top]
trace = PinholeTrace(x, q, s, opacity, W, local, eps2d=variance)
attrs = np.column_stack((eligible, delta.reshape(len(x), -1)))
attrs[~eligible] = 0
image = trace.composite_image(attrs, width, height)
# Reuse the identical visibility for many objectives or an image residual.
mask = image[..., 0] > 0
B = trace.pixel_operator(mask)
selected = B @ attrs  # rows follow image[mask], including empty pixels
opacity = B.sum(axis=1).A1
# B.T @ residual returns each primitive's share of a selected-pixel gradient.
coverage = image[..., 0]
change = image[..., 1:].reshape(height, width, -1, 3)
```

Use the same crop intrinsics for any subsequent projection. Each channel
is a sum of transmittance × alpha × attribute, so the signed change already
includes coverage. No background, colour clamp or opacity division is applied.
Check individual rays with `trace.pixel(x, y).composite(attrs)`. Install the
`align` extra to compile the shared CPU scan for large images.

## Casting shadows

[Scene](gaussian_capture/relight/occlusion.py) combines opaque triangles
with a separate transmittance volume of partially covering primitives.
Give both the same bounding sphere, a set of receiver positions and
unit normals, and a premultiplied splat rasterizer for the volume.
`Scene.rays(lamp, xyz, normals, draw)` returns incident rays for
`relight.shading.shade`. Rebuild the scene after deformation. For a
distant source use angular radius in radians, and for a local source
use a physical radius in the same units as distance. The finite lamp
must lie outside the sphere.

`Scene.cast` returns the visible fraction, the fraction transmitted
by the volume alone, and the occluded depth moment. These quantities
are independent of lamp power and can be reused for a change of colour
or intensity. The solid test filters visibility using the local tangent
plane. Tune `lift` and `bias` in world units and check narrow contacts
at grazing angles. Large values detach shadows. The default deep map
interpolates cumulative transmittance linearly.

For filaments much narrower than a light pixel, construct
`Medium(x, q, s, o, pixel_variance=eps)`. Use the same added covariance
(in square pixels) as the classic Gaussian rasterizer. The filter preserves
the projected integral of each footprint, interpolates optical depth
along individual rays, then averages transmitted power between rays.
Pass zero if the rasterizer already conserves these footprints. Keep the
same settings during inversion and playback. This option leaves camera
coverage and opaque blocker tests unchanged. Compare several values of
`slices` to resolve nearby layers.

## Reconstructing opaque surface detail

When dense, overlapping Gaussians represent one surface, the nearest
centres can sit several samples uphill from the ray intersection.
Front-to-back integration of *colours* then moves a mark as the camera
turns, even if the underlying geometry stays still.

Use `gaussian_capture.surface_sampling` for appearance fitting or
rendering at fixed geometry. Label each continuous surface with a
positive integer and keep ordinary volume samples at zero. Use different
labels on opposite sides of a fold or seam. Reuse labels on disjoint
regions that cannot overlap in projection. Memory per draw grows with
the number of distinct labels. Do not assign one label per primitive.

```python
import torch
from gaussian_capture.raster import project
from gaussian_capture.surface_sampling import Charts, sample_surface
from gaussian_capture.aperture_sampling import Aperture

charts = Charts.from_labels(labels)
size = (width, height)
plan = sample_surface(
    centers, rotations, scales, opacity, normals, charts, W, K, size,
    thickness=tangent_tolerance, ratio=0.52, radius=3,
)

def draw(values, intrinsics=K):
    front, alpha, extra, _ = project(
        centers, rotations, scales, opacity, values[:, :3], W,
        intrinsics, values.new_zeros(3), size, extra=values[:, 3:],
    )
    return torch.cat((front, extra), -1), alpha[..., 0]

# linear_rgb is (N, 3). Supply values at ALL contributors.
color, alpha = plan.integrate(linear_rgb, draw)
photo = color + (1 - alpha[..., None]) * background_linear

# Optional four-ray quadrature for a curved chart with thin folds.
# Pick a known site in that chart. Compact IDs follow sorted labels.
filter_ = Aperture(plan, int(charts.index[site]))
color, alpha = filter_.integrate(
    linear_rgb, draw, centers, normals, scales, W, K,
)
```

- Use outward, unit geometric normals. Choose `thickness` in scene units,
  smaller than the separation of adjacent layers. It bounds distance from
  the local tangent plane. Increase the pixel radius if rendering at much
  higher magnification. The scale ratio changes only the projected
  primitive footprint and keeps sensor variance intact.
- A plan is valid for one pose, camera, shape and opacity. Recompute it
  whenever any of those change. Gradients propagate through the supplied
  radiance. Use the regular rasterizer when solving geometry.
- For sparse shading, call `plan.required(visible_indices)` or
  `filter_.required(visible_indices)`. A point with *zero* ordinary
  visibility can matter to the reconstruction. Shade the returned
  indices and scatter their values into a full-length tensor.
- Chart masses come from the normal volume integral. Only the dominant
  chart's conditional radiance is replaced. All other layers, additional
  feature channels, and the centre alpha retain their original weights.
  The optional aperture pass integrates the selected chart at four
  offset rays where all five rays agree on its coverage. It costs four
  additional raster passes and can soften small occlusion transitions.
- Supply consistently oriented outward normals. The aperture estimates
  depth spread from front and grazing receivers so a faint exit-surface
  tail cannot activate the filter across a flat area. Coverage and normal
  coherence still use all observations.
- Use the same sampling model in fitting and playback. Inspect moving
  views, including grazing angles. Old colours may already compensate for
  the previous directional offset.

### A reciprocal diffuse lobe

For a broad directional response, `relight.shading.projected_bias`
bounds a world-space three-vector per sample using the material's
diffuse albedo. Pass the result as `bias=` to `relight.shading.shade`.
Transport material vectors with the surface before shading. On a
Lambert substrate the modulation is the product of
`g(w) = 1 + bias · (w - 2 normal / 3)` on the incident and outgoing
directions. Its cosine-weighted hemispherical mean per direction is
one. This property concerns the modulation alone. A layered scattering
model still needs a separate energy audit. The option never emits
radiance, adjusts opacity, or changes the specular or strand lobes.

## Tests

```sh
python -m pytest -q
```

All tests run on CPU without requiring CUDA or external downloads.

## Credits

Splat optimization uses [gsplat](https://github.com/nerfstudio-project/gsplat) and follows [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079). `error_volume` is an independent implementation of [EViL](https://arxiv.org/abs/2612.39566).

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
