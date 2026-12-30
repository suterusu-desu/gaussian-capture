# Align a completed capture

Use a calibrated volume, the original ordered photographs and a new output
directory. The CPU path uses OpenCV for correspondences and an accelerated
front-to-back Gaussian scan. An installation with the optional CUDA backend
can also use `--device cuda` for projection and compositing.

```sh
uv pip install -e ".[align]"
gaussian-capture align baseline --images photos.npy --drift --stills views.json --clean-fringe --out aligned
gaussian-capture validate aligned
```

The operations can run independently. For example, attach known
pinholes with `gaussian-capture align baseline --stills views.json --fixed-stills --out with-photos`.
An attachment needs only the base installation.

## Crossing camera paths

`--images` is the original RGB uint8 array in primary camera order with
shape `(N, height, width, 3)`. Omit it when the bundle already references all
primary frames. The solver reads only training images. An unsplit capture
uses all cameras. Recorded splits must include a disjoint `train` set.

The first take anchors the world. Choose another with `--reference ID`.
Each moving take needs calibrated training views within 24 degrees of the
anchor path. The method assumes a small, nearly rigid alignment error
between paths. It cannot correct a varying focal length or nonrigid motion
throughout a take.

The solver unprojects image corners at visible Gaussian depth, predicts
them in overlapping cameras and verifies forward and reverse optical flow
on the photographs. A depth check discards hidden material. Robust
reprojection fits one rigid transform per moving path. Optionally pass
`--focus XMIN YMIN ZMIN XMAX YMAX ZMAX` in bundle coordinates to give a
stable, textured volume more influence. Other visible material still votes.

The output preserves camera indices, primary intrinsics, reserved cameras,
seed points and the world frame. It updates measured elevations. To refit
the free-space field at the new poses, run `refine` on the resulting bundle.
Recompute any visibility measurements after a camera or primitive edit.

## High-resolution photographs

Supply a JSON array with one object per image, or a manifest containing a
`stills` array. Give each an approximate pinhole in the bundle world. The
following example describes a rectangular detail exposure.

```json
[
  {
    "id": "detail-01",
    "image": "images/detail-01.png",
    "resolution": [4096, 3072],
    "W": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1500], [0, 0, 0, 1]],
    "K": [[9200, 0, 2048], [0, 9200, 1536], [0, 0, 1]],
    "tags": ["macro", "front"],
    "weight": 1.0,
    "registration": "sensor",
    "region": [350, 400, 3600, 2700]
  }
]
```

- `id` must be unique. `image` and the optional `matte` are absolute paths
  or relative to the input file. A matte is a matching full-size grayscale
  image with white foreground. Keep the original files accessible when
  moving a bundle. References inside the bundle are relative to its root.
- `resolution` is width then height. `W` is a rigid world-to-camera transform
  using the same units as the primary cameras. Camera X points right, Y
  down and Z forward. `K` is a positive, skew-free pixel calibration on the
  undistorted original. Pixel centres are at `(column + 0.5, row + 0.5)`.
- `tags` is an optional list of descriptive strings. Positive `weight`
  defaults to 1 and is carried through for downstream use.
- `registration` and `region` are input controls. The default `camera` mode
  fits pose and a common scale on both focal lengths. `sensor` retains the
  optical centre in 3D, refining roll, pixel principal point and zoom.
  `fixed` preserves a trusted W and K. Limit matching to shared content with
  `region` in original pixels, ordered left, top, right, bottom.
- The solver tracks visible points between a rendered pyramid and each
  photo. `--max-side` controls the longest edge of the last matching level
  (1792 by default). No image is warped or saved at reduced resolution.
  Textureless, heavily changed or distant initial views can fail to
  register. Inspect original-scale projections before using fine detail.
  Supply better seeds or restrict the region where shared content is sparse.

The optional `stills` array extends `gaussian-capture.bundle/1` without
changing primary camera count, resolution, take IDs or split membership.
It contains the calibrated records, with the two input controls removed.
Only supply independent training photographs. No additional exposure
enters the orbit solve. The optional detail step changes the volume before
the primary photographs are measured for fringe removal.

```python
from gaussian_capture import read_bundle, render_observation

capture = read_bundle("aligned")
for exposure in capture.stills:
    print(exposure.id, exposure.image, exposure.resolution, exposure.tags)
    shot = render_observation(
        capture, exposure.W, exposure.K, exposure.resolution,
        background=(0.8, 0.8, 0.8), eps2d=0.18, antialiased=False,
    )
    print(shot.rgb.shape, shot.alpha.shape, shot.depth.shape)
```

`shot.rgb` is unclipped float RGB over the requested backing. Alpha and
expected camera-axis depth are separate planes. Depth uses the bundle's
units and is zero on empty pixels. Match the source render settings.
`antialiased=True` or `align --antialiased` applies the determinant ratio
compensation for the filtered projection. The default mode is classic.
The CPU path integrates each projected ellipse to the local alpha cutoff.
CUDA uses stock `gsplat` with `RGB+ED`. Tile culling, frustum clamping and
depth ties can produce small differences between backends.

## Streaks at higher magnification

A classic splat rasterizer adds variance in screen pixels. A thin sheet
can rely on that variance for most of its apparent width at training
resolution. Magnification exposes the actual small physical width. This
can produce bright or dark straight streaks even in an opaque interior
where no line of sight reaches the backdrop.

Select registered photographs of the **same static content**. Exclude
changed surfaces, pose or lighting and reserve some angles for inspection.
Use a matte to restrict image support. The method excludes a 20-pixel
margin inside the matte to keep invalid texture out of the comparison.
Supply the background of these photographs and the variance in square
pixels used by the primary fit.
The free-space trainer uses `0.15`.

```sh
gaussian-capture align with-photos --detail-view detail-01 --detail-view detail-02 --detail-variance 0.15 --detail-background 0.8 0.8 0.8 --out corrected
```

Or call `resolve_detail(bundle, ["detail-01", "detail-02"], eps2d=0.15)`
to get new splat arrays. The tiled CPU pass needs the `align` extra. Use
classic fields only. The `--device` option for registration and fringe
removal does not change this pass.

The method estimates the finest training pitch at each centre from the
pinhole projection and the primary training cameras. Only stills providing
more than twice that sampling rate on both axes can contribute. It measures
signed local contrast at original pixel scale, allowing two pixels for
misregistration, then traces discrepancies through the depth-ordered
composite. Only supported interiors vote for expansion. A second exposure
resolving the same thin feature or showing a strand with open sides can
veto a change. Photographic weights scale the evidence relative to the
larger of one and the highest selected weight.

Only unresolved principal axes of visibly contradicted elongated sites may
widen, up to the low-pass width in world units. Opacity compensates for the
change in effective 3D volume at training bandwidth. Positions, orientations,
colour, spherical harmonics, point count and order stay fixed. The output
is a single field in the usual NPZ and PLY formats. Previous per-point
fringe measurements expire when geometry changes. To obtain fresh ones,
start from the unfiltered volume and combine `--detail-view` with
`--clean-fringe --images photos.npy` in the same call.

Inspect the result at original scale and under magnification in unseen
angles. The compensation is approximate under occlusion. Mismatched
photographs can soften legitimate fine detail. This correction cannot add
missing texture, resolve missing geometry or recover new fibres. Avoid
repeated passes on the same volume.

## Pale backing on fine detail

Use `--clean-fringe` only with a neutral pale plate and the original RGB
frames. The estimator samples the margin of each training image. Supply
`--plate R G B` in [0, 1] for a known constant background. Independent
`--mattes masks.npy` can replace border-connected plate detection. Use
uint8 `(N, height, width)` with 255 for opaque foreground.

The filter measures each anisotropic Gaussian through all nearer layers.
A candidate must repeatedly emit pale light at visible angles, appear on
the exterior, and cross darker observed detail where lower opacity would
reduce photometric error. The decision uses the derivative through the
whole ordered stack. An opaque object, a hidden point, or a pale strand
supported by the images should survive. Inspect multiple angles against
both bright and dark backgrounds before adopting the filtered volume.

Surviving fields retain their original order and values. The NPZ also
contains `source_index` (pre-filter row), `fringe_views` (training exposures
with visible support) and `fringe_fraction` (visibility-weighted estimated
exterior fraction, zero without support). These measurements are tied to
this calibration and volume. Start from the original field to rerun the
filter. Standard PLY export includes just the surviving Gaussian attributes.
