# Measure a surface from the photographs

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

## What it does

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
