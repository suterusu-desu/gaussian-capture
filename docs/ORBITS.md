# Multi-path calibration and coverage

Use one clip per continuous path. A level turn, an upper or lower ring, a vertical arc and an oblique sweep can have different frame counts, start angles, speeds and focal lengths. Keep one rigid subject, one lens per clip, consistent image dimensions, a pale neutral margin and enough shared texture for neighboring views. A featureless surface or a stationary sequence cannot establish camera motion. Keep the camera upright and lock the intrinsics. An intermediate sweep that intersects several paths helps registration.

The examples use CPU calibration. Image directories are sorted by filename. Video input needs OpenCV from the [sfm] extra. The [audit] extra provides optional Embree acceleration. Install both with

~~~sh
python -m pip install -e ".[sfm,audit]"
~~~

## Solve and inspect before fitting

~~~sh
gaussian-capture register turn.mp4 arc.mp4 --extra-orbits low.mp4 high.mp4 \
  --device cpu --focal 1500 --out scene.npz
gaussian-capture audit scene.npz --surface registered.npz \
  --out coverage.npz --json coverage.json
~~~

### Inspect registration against a surface

New dense scenes keep the subject rays before seed filtering. Reconstruction
validates them and records their `dense_digest` in bundle metadata. Keep the
original scene alongside the bundle. This fingerprint links the ray table
and registration arrays to the bundle but does not prove that the cameras
or depths are correct. Older scenes without rays remain usable.

For fixed, already calibrated cameras, use `surface.measure` with an ordered
subset of training `ids`. The optional `on_depth(ids, views, grid, sigma,
error, count, energy)` callback exposes the finest solved grid before fusion.
Keep the full calibration in the scene and select seeds from the measured
grid. Pass `source_ids=ids` to `dense_evidence.record` with the subset poses
and subset-local seed indices. This records original camera numbers even
when only part of the training set was measured. Recompute after moving
the cameras. The surface witness in reconstruction uses training views only.

The audit command groups rays by original camera index in `summary.registration`.
With a surface it casts each observed source ray to the first opaque hit.
Positive signed depth means the surface lies farther away than the registration.
Misses stay separate. `beyond_3sigma` counts log-depth discrepancies exceeding
three noise-scaled deviations among `compared` rays with ≥3 observations, mean
reprojection error below 2.4 px and positive uncertainty. This is a diagnostic.
Camera and surface uncertainty are outside this estimate. The audit respects
the selected source rows, but registration may already have used other views.

~~~python
import numpy as np
from gaussian_capture.dense_evidence import read, compare_depth

with np.load("scene.npz", allow_pickle=False) as scene:
    rays = read(scene)
    if rays is not None:
        seed_rays = rays[scene["seed_ray"]]  # same order as scene["p"]
        camera = rays[rays["source"] == 0]
        print(camera[["pixel", "depth", "relative_sigma", "noise_sigma",
                      "error_px", "observations"]])
        # Supply camera Z at these exact continuous (x, y) pixels.
        # delta, compared, outside = compare_depth(camera, candidate_z)
~~~

Depth uses scene units along the optical axis. `relative_sigma` is the local
curvature estimate from [DMap](https://arxiv.org/abs/2612.35478) Eq. 3.
`noise_sigma` uses Appendix B with β fixed to one, shrinking each ray's
robust residual variance toward the scene estimate. No exponent is fitted.
Zero observations means unknown even when the stored mean error is zero.
Keep the source scene. Older plain scenes and recalibrated `settle` outputs
have no such measurements. Splat bundles do not recreate the original rays.

Use RGB uint8 frame stacks shaped (N, H, W, 3), image directories, or video files. Positional paths come first, followed by each --extra-orbits list in order. This determines the row order of cameras, photographs, mattes and any explicit split indices, even if the solver connects paths in another order. The same flag works on reconstruct.

The solver tracks each path in time, samples the range of measured optical directions and aligns clips by correlating interior texture. It can retry with coarse image structure. It checks a 3D similarity across several frames, then jointly adjusts the linked cameras and depths. Candidate cross-path neighbors can reach 40° at closest approach. Include overlapping geometry and intermediate views for greater separations. A disconnected registration raises an error. A successful fit does not certify shape, lens accuracy or absence of subject motion.

--focal is an initial focal length in pixels. Each free lens has a weak prior centered on the guess with a standard deviation of 0.25 in log pixels. Short paths and nearly orthographic views can still trade focal length against camera distance. With measured lenses, use --fixed-focals followed by one value per path. Scale those values by the image resize factor. The dense camera assumes square pixels and a centered principal point. --stride controls the grid spacing in pixels. Very coarse grids or tiny subjects can leave fewer than 100 well-constrained pixels per frame.

The first camera faces +Z. By default +X is right and +Y is down, so world up is (0, −1, 0). A positive camera elevation means looking down from above. Supply --world-up X Y Z in calibrated coordinates for another vertical. A tilted initial camera does not establish gravity on its own.

Monocular registration determines scale only up to a similarity. --pixels-per-unit sets the nominal projected scale at the subject center in the first path, using that path’s median center distance and focal length. Use pixels per millimeter for millimeter bundles. For example, a measured 400 mm reference spanning 800 pixels at the center implies 2 pixels/mm. The default 2.23 preserves the legacy nominal scale. --seed-radius bounds seed distance from the reconstructed center, default 249 scene units. Zero removes that bound. The later --max-radius filter during fitting is independent.

~~~sh
gaussian-capture register ring.npy --extra-orbits sweep.npy tilted.npy \
  --device cpu --fixed-focals 1200 1180 1200 \
  --pixels-per-unit 0.5 --seed-radius 0 --out large.npz
~~~

A new scene includes W, K, p (also xyz), rgb, resolution, names, take_ids, take_names, world_up, elevation in degrees, pixels_per_unit, seed_radius and focal_locked. W is world to camera. K is in pixels. New registration writes all calibrated poses. For an existing calibrated scene, preserve its row order and any train and val arrays. A scene must match all supplied views and dimensions. Re-register when adding a path to a previous calibration.

## Fit and balance the views

~~~sh
gaussian-capture reconstruct turn.mp4 arc.mp4 --extra-orbits low.mp4 high.mp4 \
  --scene scene.npz --crossing 0.15 --elevation-weight 0.2 --out field
gaussian-capture audit field --surface registered.npz --out training.npz
~~~

Fitting uses the regular training backend. The registration-only lens, scale and seed overrides are incompatible with a supplied calibration. Choose --closed or --max-radius 0 as appropriate for large objects. Use --holdout with explicit zero-based indices to reserve views in a new capture.

The optional path fields live in manifest metadata under the existing gaussian-capture.bundle/1 schema. take_ids has one integer or string label per view, including sparse or interleaved IDs. takes is a list in first-occurrence order, giving each ID, name, count and measured elevation range. world_up, elevation_deg, elevation_weight and crossing record the frame and sampling configuration. A legacy bundle with no path labels reads as a single path. Names describe the paths. The measured elevations come from camera orientation.

~~~python
from gaussian_capture import read_bundle, bundle_weights

capture = read_bundle("field")
ids = capture.splits["train"]
probabilities = bundle_weights(capture, ids, crossing=0.15, elevation=0.2)
~~~

Probabilities follow the supplied training subset, including any reordering. Reserved cameras contribute neither observations nor density estimates. The base distribution allocates equal mass per path, discounting dwell by within-path angular density. Elevation weight in [0, 1] blends in inverse density along the elevation axis. Crossing in [0, 1) then reserves mass for overlap. Each overlapping path pair gets one vote, shared by its nearby views. Widely separated endpoints receive none. A meridian can have much more vertical diversity than a full ring. Inspect the resulting per-path masses before choosing a high elevation weight.

Leaving both controls unspecified preserves ordinary epoch permutations during initial fitting. --crossing 0 enables the base angular balance without adding overlap mass. Refinement and bundle_weights use angular balance and inherit the manifest controls unless explicitly overridden.

## Audit surface coverage

A surface archive must be in the same units and world frame as the cameras. Supply vertices (V, 3) and integer triangles (F, 3) with outward winding. Optional region_names is a unique Unicode vector, and region_masks is a Boolean matrix (R, F). Regions can overlap. The name all is reserved. The audit casts rays to triangle centroids, checks the calibrated image bounds, incidence and occlusion, and weights regional statistics by area. Both sides of a triangle block rays. Translucency and unmodeled occluders require separate checks.

Without a surface, the CLI compares projected depths at the same pixel for seed or splat centers. This point-center proxy samples up to --max-samples centers and reports counts. It cannot infer surface normals, finite footprints or transmission. Prefer a registered mesh for conclusions about occlusion. The NumPy ray tree works without extra dependencies. Use --backend embree for large triangle sets.

The default --split train uses the stored training split, or all cameras for an unsplit calibration. --split all is an explicit geometry-only check including reserved poses. No photographs are decoded by the audit. For older scene archives without resolution, supply --resolution WIDTH HEIGHT.

The coverage archive stores samples, their source indices, area, region masks, per-camera labels, optical elevations, camera_ids and a Boolean visibility matrix in sample-by-camera order. It embeds the same summary printed by the CLI. Per-sample measurements include

- observations, eligible before occlusion, distinct visible take_count and best_incidence_deg.
- angular_span_deg for the widest pair of viewing directions and parallax_deg for the largest acute angle between their triangulation lines. An opposite pair has 180° span and zero triangulation angle.
- Minimum, maximum and span of actual per-sample elevations. elevation_gap_deg includes gaps to the ends of the incidence-limited elevation interval. Those endpoints may be unreachable under self-occlusion.
- low_views at or below −15° and high_views at or above +15°. The corresponding azimuth spans measure the smallest circular arc covering each band. One vertical sweep can have a wide elevation span yet almost no off-axis support.

The default limits are 80° maximum incidence, 10° minimum useful parallax, 12° minimum elevation span and 30° minimum azimuth span in each tilted band. Change them with --max-incidence, --min-parallax, --min-elevation and --min-azimuth. Fractions in the summary range from zero to one. Unseen patches count as weak support. Undefined angles in the arrays, such as best incidence on unseen patches, are NaN.


## Independent checks for a new orbit

Use `gaussian_capture.drift` to test a new trajectory against a fixed, known-scale surface. Keep the reference geometry, pixel-centre convention and units the same throughout. These checks consume independent pixel observations from a detector, annotation or tracker. Predictions copied from the fitted model cannot establish agreement. Set unavailable measurements to a **pair** of NaNs. Keep a permanent set of landmark columns out of the camera solve and reserve complete rows before any fitting or tracking between frames. Avoid using appearance changes, moving highlights or disputed folds as camera anchors.

```python
import numpy as np
from gaussian_capture.drift import (
    fit_lens, fit_pose, loop_closure, projection_errors,
    ring_support, silhouette_errors, triangulate_tracks,
)

# marks_mm is (P,3), pixels is (V,P,2), K0 is a fixed 3-by-3 calibration.
# fit_marks and check_marks are disjoint boolean masks over landmark columns.
# training contains distinct integer frame IDs in this clip.
lens = fit_lens(marks_mm[fit_marks], pixels[:, fit_marks], K0, training)
K = np.array(K0, dtype=float)
K[[0, 1], [0, 1]] *= lens["scale"]
poses = {
    i: fit_pose(marks_mm[fit_marks], pixels[i, fit_marks], K)
    for i in training
}
# Fill the reserved poses from a separate calibration or motion prediction.
# W below is the resulting (V,4,4) array in temporal order.
errors = projection_errors(W, K, marks_mm[check_marks], pixels[:, check_marks])
closing_px = loop_closure(W, K, marks_mm[check_marks], pixels[:, check_marks])
geometry = triangulate_tracks(W[training], K, pixels[training][:, check_marks])
outline = silhouette_errors(measured_mask, rendered_mask, comparable_region)
coverage = ring_support(W, accepted_frames)
```

The PnP and lens fits require OpenCV and at least six non-collinear measurements in each supplied fit row. The lens profile needs at least four fit rows. It preserves principal point and pixel aspect ratio, permits a single common focal scale and fits the two chronological halves independently. `half_disagreement` is the difference divided by their mean. `calibration_error` is fractional change from the input focal. A free lens may compensate for camera range on a shallow surface. Inspect `bound_hit`, `identifiable` and `sensitivity_px` before using the fitted calibration. The last value measures the smaller RMS projection change for a ±5% lens perturbation after freely re-solving each pose. The noise comparison treats each camera as one block. It cannot detect correlated errors across cameras or provide an independent scale check. Prefer an independently calibrated lens where possible.

Projection and closure errors are Euclidean pixel lengths, with NaN for missing observations and infinity for an observed point behind the camera. The closure residual removes the predicted last-to-first step. Check azimuth travel and maximum gap too. `ring_support` takes a boolean success mask, reports signed unwrapped travel in acquisition order, and measures circular coverage as 360° minus the largest gap. Silhouette comparisons take binary masks, measure the worse of the two directed contour percentiles, and only include comparable regions. The support mask cannot introduce a new contour.

Triangulation uses all supplied sightings of each point independently of the reference geometry. It requires positive depth, a minimum angle between viewing lines and a maximum reprojection error at **every** sighting. The defaults are 12° and 2 px. Inspect `valid`, `observations`, `parallax_deg` and `max_error_px` before comparing `points` to the reference. Failed tracks have NaN coordinates. Project a reconstructed displacement onto its reference normal to measure signed shape drift. A static camera with changing lighting typically provides no such parallax.
