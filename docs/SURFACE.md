# Measure a surface

A splat field is trained to look right. Smooth skin can become a translucent
layer several millimetres deep, so its depth is a poor ruler for fitting a
mesh. `surface` goes back to the calibrated photographs behind the field.

```sh
gaussian-capture surface bundle --out surface.npz
gaussian-capture surface scene.npz photos.npy --out surface.npz --voxel 0.8
```

A bundle needs its frames (`--save-frames`), or name them after it. Only its
training views are used. `scene.npz` needs `W`, `K` and seed points `p`. The
step needs a GPU and takes one to two minutes for a few hundred frames.

## Measure the volume itself

For a dense opaque subject, measure what the splats present to a renderer.
This is a separate source of geometry. Record any prior surface used to
train the splats when comparing the two.

```sh
gaussian-capture surface bundle --from-splats --max-views 128 --out depth.npz
```

This mode needs a calibrated splat bundle. It samples training IDs in order
and reads no photographs. Each ray accumulates a depth histogram using the
same footprint, ordering and transmittance as a color render. Interpolate
depth within the dominant layer around half opacity. Reject thin coverage,
mixed layers and depth jumps before fusing in world space. A small amount of
light from the far side would bias an ordinary expected depth. The colors
are composited DC. As in the photographic path, zero support means a
one-sided silhouette bound. Do not treat those rows as measured skin.

The archive also includes `geometry` (the visibility fingerprint of the
cameras, training indices and splat geometry) and `views_used`. Measure
again after moving, changing or refining the bundle. Check the result on
views kept out of training. This method cannot recover unsupported anatomy
or separate transparent layers.

## Opaque capture controls

For a subject with paired original and composited frames, `refine
--opaque-edges --photos originals.npy` estimates the directional color of
exposed splats from their opaque interior observations, then optimizes
coverage with the paired mattes. Use a measured background and matching
frame order. Choose the transmission mode separately for strands.

During `closeup`, `--color-still ID` also transfers registered color inside
the reliable mask of that still. Repeat for other calibrated IDs only where
the video lacks reliable color. The default keeps the broad video color.
Inspect the preview targets and render the output from multiple angles.

For an opaque subject you can also pass `--photos originals.npy` to
`closeup`. Supply the original studio RGB stack in the order of the
composites. Only training rows are sampled. Where both backdrops indicate
solid foreground in a 5 × 5 neighbourhood, the measured opacity can raise
the inherited coverage used to change backgrounds. A direct opacity loss
reinforces it. Mixed edges, unreliable pairs and disputed surface rays
retain the previous behaviour. Without photos the reference remains the
incoming field. Check exterior spill separately. Interior supervision
alone can increase it.

If the detail pass reintroduced directional glare along the outline, run
the following color-only pass on the resulting calibrated bundle.

```sh
gaussian-capture balance detailed matte.npy --photos originals.npy --background 0.1 0.1 0.1 --color-still overhead --out balanced
```

Replace the background with the actual RGB used for compositing.
Positions, axes, scales and opacity stay fixed. An unsupported exposed
lobe loses directional color while retaining its constant term. Omit
`--color-still` for outline conditioning alone. With a registered neutral
still ID, the second step fits broad directional color inside the opaque
overlap, constrained by the original training orbit. This step needs
degree-three SH. It does not extend the texture ownership mask or move
geometry to match a still. Check intermediate angles and keep a separate
comparison against the original field.

### Repairing a measured gap after refinement

The experimental `infill` functions operate on an existing static field.
Use a registered surface, a densely sampled region of opaque material and
outward normals. Keep the source triangle and barycentric coordinates of
each sample. Supply first-hit visibility in training camera order, with
shape `(len(ids), len(points))`. Intersect calibrated rays with the whole
surface so occluders outside the sampled region still count.

The example below uses a degree-three field. Spacing and distances are in
the same units as the calibrated points. The footprint settings illustrate
one overlapping layer and need review against the actual image scale.

```python
from gaussian_capture import infill, infill_refine

evidence = infill.observations(
    bundle, composites, photos, background, ids, points, normals, visible, device="cuda"
)
sites, distance, layer = infill.solve(evidence, spacing=spacing, spill=0.045)
layer[2][:, :2] *= 1.55
layer[2][:, 2] *= 1.20
layer[3] = 1 - (1 - layer[3]).pow(1 / 1.55)
delta = infill_refine.condition(
    bundle, layer, allowed, composites, photos, background, ids[::2]
)
```

The optical depth solve uses the identity
`alpha_total = alpha_source + (1 - alpha_source) * alpha_layer`.
This holds for coverage under interleaving. Colour depends on depth order.
The second solve uses the sorted compositor and its gradients to measure
what each primitive contributes. It fits low-order angular colour on the
new rows. The `allowed` boolean vector limits which old rows may lose
opacity. Each must also show measurable exterior contributions.
Use an all-false vector to freeze every old row.

Append `delta[k]` to the corresponding original arrays for `xqsocH` in
order. Replace opacity at `delta["changed"]` with `delta["attenuated"]`
after verifying the original values. Write to a new bundle. Retain the
source digest, site indices, distances, visibility, moments, training
order and both opacity arrays. Recompute geometry-dependent measurements
before using the child as a new fit source. Compare both backdrops, held
silhouettes and full-size details. Inconsistent cuts can remain ragged
even when the interior transmittance improves.

Splat depth archives also carry `outline_lines` in training camera order.
These are image-space supporting lines of the largest connected foreground
at half opacity. The negative half-plane contains the subject. A zero row
means the frame clips that observation. These tangencies describe convex
extrema and cannot recover concavities.

## How the photographic measurement works

1. Every third pixel is followed into eight nearby photographs. It gets the depth on
   which they agree.
2. All depths are averaged in a distance volume. Pixels next to a depth jump
   are left out, because they would thicken a jaw or a nose.
3. The outlines are compared with that average. Views whose outline does not
   fit are left out and listed. Generated footage often changes the subject at the
   ends of a path. Many excluded views in a row point to such a stretch.
4. The other outlines give exact points where they touch the subject, and
   correct the average near them.

## The archive

One row per point, in the units and frame of the capture.

| Key | Contents |
| --- | --- |
| `schema` | `gaussian-capture.surface/1` |
| `position`, `normal` | N × 3 points and outward unit normals |
| `color` | N × 3 mean RGB in [0, 1] |
| `views` | Summed weight of the views behind the point |
| `spread` | Standard deviation of their distances to it |

**Points with zero `views` were not measured.** No photograph shows the
surface there well enough, for instance in the dark under a jaw. The outlines
only say that the subject ends on or inside these points. Use them as a limit,
never as a target. Hollows that no outline can show, such as an eye socket or
an ear, lie far inside them.

## Check it

- Project the points into a few photographs and compare the edges.
- Measure two captures of the same subject and compare them. Two walks around
  a face should agree within about half a millimetre.
- The frames must show one rigid pose. Blinks and speech spoil the average.
- Shiny or untextured areas stay thin. More light from the front helps more
  than a finer `--voxel`.

## Settle the cameras first

Registration follows skin from frame to frame. On bare or generated skin the
links can drift, so some frames end up turned by a degree or two. The surface
then comes out too flat there, and its outlines disagree with it.

```sh
gaussian-capture settle scene.npz level.npy high.npy --out settled.npz
```

Each round measures the surface and then solves the matches between frames
together with the outlines of that surface. The matches hold the lens and the
motion from frame to frame. The outlines take out the slow drift. The printed
distance of the outlines should fall and then stay.

A higher `--outline` follows the outlines more closely. If the subject is not
quite rigid, that costs detail, because frames then agree less about its skin.
The surface stage prints the share of pixels that were measured. If that falls
by more than a few hundredths against the scene before, use a lower value.

A bust or a collar may end in another place in every frame of a generated
video. Such parts are left out of the outlines, and the rest still counts.

## Train a field on it

A field can start from the measured points and stay on them:

```sh
gaussian-capture reconstruct photos.npy --scene scene.npz --surface surface.npz --sh-epochs 11 --out held
gaussian-capture refine held photos.npy --bg-rgb 0.8 0.8 0.8 --surface surface.npz --out fine
```

After growth, the splats on or under the measured skin are replaced by thin
opaque sheets. They may slide, turn and grow, but leave the surface by at most
`--surface-band` (0.3 mm). The depth of such a field can be measured, and it
does not turn into fog when it is bent by a rig. The rest of the field trains
freely. Remove hair from the archive first, because strands are no surface.

For a bare head, or anything else with sharp edges, `cutout` makes the dark
targets that `refine` compares with the original frames:

```sh
gaussian-capture cutout level.npy high.npy --background 0.15 0.16 0.18 --out dark.npy --photos photos.npy
```

A generated head is not the same in every frame. Its bust may end elsewhere or
its crown sit lower. The surface is what most frames agree on. Where a frame of
a flat backdrop shows none of it, that part of the frame is left out. Otherwise
the skin there would turn transparent or take the color of the backdrop.

An opaque sheet cannot fake a highlight with depth. Use `--sh-epochs`, or skin
looks flat.

## Add the detail of large stills

One pixel of a 720p orbit covers about half a millimeter of a head. `closeup`
takes everything finer than `--coarse` millimeters from a few larger stills:

```sh
gaussian-capture closeup fine dark.npy stills.json --background 0.15 0.16 0.18 --surface surface.npz --preview check --out detailed
```

`stills.json` lists them as in [ALIGNMENT.md](ALIGNMENT.md), with cameras that
are right within a few degrees and centimeters. The lens stays as given, so take
it from the photograph. Each still is placed as a whole, then a smooth flow
takes out what is left. The still may come from another moment or generator.
Shape and larger colors stay as the video has them.

Every place takes its detail from the still that sees it best, and splats there
are split until they are `--detail` millimeters apart. A higher `weight` in the
list lets a still win more of its surroundings. Give the front view more, so no
seam runs through an eye. Few stills with little overlap work better than many.
Leave out stills that show hair where the field has none.

Look at the pictures in `--preview` first. They show what the field is asked to
look like, and which part each still has. A printed flow of more than a few
millimeters means a still did not fit.

A still that shows something else, such as closed eyes, must not add its detail.
It can still get an accurate camera from the parts that agree:

```sh
gaussian-capture place detailed blink.json --background 0.15 0.16 0.18 --out placed
```

The new bundle holds the stills of the old one and those of the list. Expect the
printed outlines to overlap by more than 95 %.

## Join two captures of one person

Two videos share neither a frame nor a scale. `move` brings one of them, with
its splats, cameras and stills, into the frame of the other:

```sh
gaussian-capture move bare --surface bare.npz --onto haired-skin.npz --out moved --surface-out moved.npz
```

It lays the measured surfaces on each other where both show the same, so a face
is enough if the skull is under hair in one of them. Take the hair out of that
surface first. The report gives the share of points that `matched` and how far
they still miss. Every start should reach about the same share.

## Look at it

`views` renders a field from new cameras and writes the pictures with a stills
manifest. Yaw and pitch are degrees from one capture camera.

```sh
gaussian-capture views held pictures --yaw -40 0 40 --pitch 0 12 --size 1536
```
