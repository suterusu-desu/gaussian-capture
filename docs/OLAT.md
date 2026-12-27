# Estimate a moving lamp on a calibrated object

Use this path when one approximately white emitter moves around a still object. It can solve for the light without seeing the bulb. Start with a calibrated triangle proxy in the coordinates of a bright [multiview reconstruction](ORBITS.md). Register each dark clip directly against that proxy. Keep it out of the bright reconstruction.

## Acquire useful evidence

* Record one continuous sweep per viewpoint. Lock the camera, lens, white balance and processing. Keep the whole object inside the frame. Include side, top and lower light directions and repeat a direction at the end.
* Use a dark room and one small emitter. A moving cast shadow and a moving highlight should agree in direction. Avoid a visible room fill, adaptive tone mapping and sustained clipping. A lamp that stays close to the optical axis cannot recover a general normal field. Light moving only in one great circle can also be rank deficient.
* Prefer known intrinsics, uniform scene units and an independently measured scale. A weak-perspective view can have excellent outline agreement with a badly wrong subject distance. Supply an initial distance only if it makes physical sense.
* Measure the silhouette and at least six well-spread rigid marker positions per frame from the images. Review the tracks and masks while the illumination moves. An unlit area is still part of the object. A mask derived by thresholding the brightest area, or by simply projecting the proxy, cannot test shape drift.

## Prepare inputs

Install the optional video decoder and accelerated ray tracing backend with `python -m pip install -e ".[sfm,audit]"`. The NumPy backend is useful for small tests. Use numeric NPZ files without object arrays. Clips can be conventional 8-bit sRGB video or NPZ with one of `srgb` (uint8) and `linear` (floating point), both in RGB order with shape (T,H,W,3). Work at the resolution used for tracks.

| Proxy array | Shape | Convention |
|---|---|---|
| vertices | V × 3 | Cartesian positions in one consistent unit |
| triangles | F × 3 | Zero-based integer indices, outward winding |
| indices | S | Optional unique vertex IDs in measurement order |
| normals | V × 3 | Optional world normals, computed from winding if absent |
| center | 3 | Optional origin of the light path in world coordinates |
| albedo | V × 3 | Optional independent prior in linear RGB, range 0 to 1 |

All triangles participate in visibility, including those without samples. Exclude unreliable points with `indices`. Do not remove triangles that cast real shadows.

| Tracking array | Shape | Convention |
|---|---|---|
| K | 3 × 3 | CV intrinsics, (0,0) at the first pixel center |
| W | 4 × 4 | Rigid world-to-camera transform, positive Z forward |
| markers | L × 3 | World positions of rigid fiducials |
| tracks | T × L × 2 | Observed pixel XY, two NaNs for each missing point |
| masks | T × H × W | Observed foreground in [0,1] |
| support | T × H × W | Optional binary area with valid measurements |
| held_frames | T | Optional boolean vector reserving complete exposures |

Both camera arrays also accept a leading T dimension. A tracking sidecar must match the full decoded clip length and frame order. A bulk exporter using a half-pixel origin must convert both principal points and observations. Leave out invalid observations. Never fill them with a projection. Keep landmarks with independent visibility in all regions where you expect to measure drift.

## Run and reserve a test

~~~sh
gaussian-capture olat --surface proxy.npz \
  --olat-clip key-a.mp4 --tracking key-a.npz \
  --olat-clip key-b.mp4 --tracking key-b.npz \
  --radius 15 --reserve-every 10 --out light.npz
~~~

The example assumes a 15-unit physical emitter radius. The default is a point source. If supplied, `--distance` is the initial center-to-emitter distance in the same units. Pairs are matched in order. Each clip has independent pose checks and temporal smoothing ends at its boundary. The solver estimates one material per sampled vertex across all fitting exposures. Use `--no-bulb` when bright backgrounds or reflections create false bulb candidates.

By default the coarse registration checks the 90th percentile marker residual (2 px), symmetric 95th percentile silhouette gap (4 px), silhouette IoU (0.94) and motion relative to the initial camera (3° and 0.08 scene radii). Set pixel thresholds in actual tracking pixels. Registration fails if fewer than 65% of a clip's frames pass. This minimum prevents a numerical solve on very poor data. Review the whole clip separately and enforce stricter admission for production. The pose test alone cannot certify focal length, single-source lighting or temporal identity.

`--reserve-every N` withholds every Nth exposure starting at frame zero in **each** clip, in addition to any sidecar flags. These frames supply no intensities, cues or reprojection constraints to the fit. For each withheld exposure the solver fits a new lamp using one subset of visible sites. It scores linear RGB on the complementary subset with the surface and materials frozen. A failed replay has an explicit error. This measures generalization to new illumination conditional on lamp calibration. It does not predict an unseen lamp trajectory.

## Read the result

The JSON summary reports separate calibrated, held and rejected exposures. The archive format is `gaussian-capture.olat/1`. Keep acquisition order when displaying `track_*`, `lamp_*` and frame-by-site fields. `clip_starts` gives the first global row for each clip. Mask with `lamp_accepted` before using positions, center irradiances and fit errors. Withheld poses and scores live in the JSON string `validation` when a split was requested. Review masked shadows, silhouettes and highlights on the complete source sequence.

~~~python
import numpy as np
from gaussian_capture.relight.olat import Evidence

e = Evidence.load("light.npz")
usable = e.confidence > 0.1
material = e.material_confidence > 0.1
with np.load("light.npz", allow_pickle=False) as z:
    visible = z["lamp_accepted"][:, None] & z["seen"]
    shadow = z["shadow"] & visible
    print(usable.sum(), material.sum(), shadow.sum())
~~~

* `indices`, `points` and `anchors` preserve the original sample order, rest position and compact reprojection evidence. Verify correspondence before applying the measurements downstream.
* `normals` are oriented unit vectors. `tensor` holds their 3 × 3 outer products. `confidence`, `effective`, `rank` and `residual` describe support for these estimates. Do not infer geometry where lighting directions are degenerate.
* `albedo` is linear RGB. `roughness` is perceptual GGX roughness and `specular` is scalar F0. Trust these only where the separate `material_confidence` is sufficient. Unknown exposure and lamp power cannot establish absolute reflectance without a calibrated reference. The default median-albedo scale is 0.25. Distance is also weak for far lights. Inspect `lamp_distance_information` before interpreting it.
* `transmission` captures fractional visibility under the fitted emitter. `seen` indicates observed samples and `shadow` flags shadowed observations. Missing coverage and low-confidence fields should leave prior geometry and material unchanged.

For a repeatable synthetic smoke test, run `python -m pytest -q tests/test_olat.py tests/test_olat_reflectance.py` in a development install. The tests include independent clips, outliers, exposure changes, withheld frames, altered validation pixels, hard occlusion and weak reflectance evidence.
