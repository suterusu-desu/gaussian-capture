# SPDX-License-Identifier: MIT
"""A magnified classic field with both invented and real fine structure."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gaussian_capture import (
    CalibratedStill,
    SplatBundle,
    align_bundle,
    clean_fringe,
    read_bundle,
    render_observation,
    resolve_detail,
    write_bundle,
)
from gaussian_capture._observations import Observer, _Projection
from gaussian_capture.cli import main
from gaussian_capture.detail import _measure, _pitch


def _scene(root):
    w = np.repeat(np.eye(4)[None], 3, axis=0)
    w[:, 2, 3] = 100
    k = np.tile([[100, 0, 48], [0, 100, 32], [0, 0, 1]], (len(w), 1, 1))
    # The first thin sheet crosses a dark opaque panel. The second dark
    # filament and third bright filament are both supported by the sensor.
    # The last site has no visible rays.
    cloud = {
        "x": np.array(
            [[-12, 0, 0], [0, 0, 0], [12, 0, 0], [-12, 0, 2], [0, 0, -120]], float
        ),
        "q": np.tile([1, 0, 0, 0], (5, 1)),
        "s": np.array(
            [
                [0.036, 3, 1.7],
                [0.04, 2, 0.07],
                [0.036, 3, 1.7],
                [4, 8, 0.7],
                [0.036, 3, 1.7],
            ]
        ),
        "c": np.array([[0.91] * 3, [0.02] * 3, [1.0] * 3, [0.05] * 3, [1.0] * 3]),
        "o": np.array([0.93, 0.92, 0.91, 0.99, 0.98]),
        "H": np.zeros((5, 15, 3)),
        "other": np.arange(5.0),
    }
    b = SplatBundle(
        Path(), {}, w, k, (96, 64), cloud, splits={"train": [0, 1], "held": [2]}
    )
    v = CalibratedStill(
        "micro",
        root / "micro.png",
        (384, 192),
        w[0],
        np.array([[800, 0, 192], [0, 800, 96], [0, 0, 1]]),
    )
    missing = {k: x[1:] for k, x in cloud.items()}
    Image.fromarray(_photo(replace(b, splats=missing), v)).save(v.image)
    return replace(b, stills=(v,))


def _photo(bundle, view):
    rgb = render_observation(
        bundle, view.W, view.K, view.resolution, background=0.8, eps2d=0.15
    ).rgb
    return np.clip(255 * rgb + 0.5, 0, 255).astype("u1")


def test_only_unsupported_thickness_changes_and_effective_mass_is_preserved(tmp_path):
    b = _scene(tmp_path)
    initial = {name: value.copy() for name, value in b.splats.items()}
    cloud = resolve_detail(b, ["micro"])
    for name, values in initial.items():
        np.testing.assert_array_equal(values, b.splats[name])
        if name in ("s", "o"):
            np.testing.assert_array_equal(values[1:], cloud[name][1:])
        else:
            np.testing.assert_array_equal(values, cloud[name])
    assert 0.28 < cloud["s"][0, 0] < 0.43
    np.testing.assert_array_equal(cloud["s"][0, 1:], initial["s"][0, 1:])
    pitch = _pitch(b)

    def density(field):
        return field["o"] * np.sqrt(
            np.prod(field["s"] ** 2 + 0.15 * pitch[:, None] ** 2, axis=1)
        )

    np.testing.assert_allclose(density(initial), density(cloud), atol=1e-8)
    assert 0 < cloud["o"][0] < initial["o"][0]
    # Test the actual composite in the measured image, not just parameter changes.
    v = b.stills[0]
    raw = _photo(b, v)
    resolved = _photo(replace(b, splats=cloud), v)
    assert raw[96, 96, 0] - int(resolved[96, 96, 0]) > 40
    np.testing.assert_array_equal(resolved[:, 160:], raw[:, 160:])


def test_measurements_are_ordered_and_invariant_to_tile_boundaries(tmp_path):
    b = _scene(tmp_path)
    v = b.stills[0]
    image = np.asarray(Image.open(v.image))
    trace = _Projection(*(b.splats[key] for key in "xqso"), v.W, v.K, eps2d=0.15)
    whole = _measure(trace, b.splats, image, None, np.float32(0.8))
    # Every feature crosses the seam at the centre of two or more tiles.
    split = _measure(trace, b.splats, image, None, np.float32(0.8), tile=48)
    np.testing.assert_allclose(split, whole, atol=2e-5, rtol=3e-5)
    assert whole[0, 0] > 0 and whole[0, 2] > 1 and whole[0, 3] > 0
    assert not whole[-1].any()
    assert whole[1, 2] == 0


def test_real_detail_hidden_samples_matte_and_no_magnification(tmp_path):
    b = _scene(tmp_path)
    v = b.stills[0]
    baseline = {key: value.copy() for key, value in b.splats.items()}
    valid = replace(v, id="real", image=tmp_path / "real.png")
    Image.fromarray(_photo(b, v)).save(valid.image)
    both = replace(b, stills=(v, valid))
    for ids in [["real"], ["micro", "real"], ["real", "micro"]]:
        np.testing.assert_array_equal(resolve_detail(both, ids)["s"], baseline["s"])
    mask = tmp_path / "mask.png"
    Image.new("L", v.resolution, 0).save(mask)
    for changed in (replace(v, matte=mask), replace(v, K=b.K[0])):
        test = replace(b, stills=(changed,))
        np.testing.assert_array_equal(
            resolve_detail(test, ["micro"])["s"], baseline["s"]
        )
    # An out-of-view point cannot be established by a detail exposure alone.
    far = replace(v, W=np.diag([1, 1, 1, 1]))
    far_w = far.W.copy()
    far_w[2, 3] = -600
    no_hits = replace(b, stills=(replace(v, W=far_w),))
    np.testing.assert_array_equal(
        resolve_detail(no_hits, ["micro"])["s"], baseline["s"]
    )


def test_primary_pitch_ignores_holdout_and_scales_with_units(tmp_path):
    b = _scene(tmp_path)
    pitch = _pitch(b)
    assert pitch[1] == pytest.approx(1.0)
    assert pitch[-1] == 0
    b.K[2, :2] *= 500
    np.testing.assert_array_equal(_pitch(b), pitch)
    scale = 0.001
    small = {
        key: value * scale if key in ("x", "s") else value
        for key, value in b.splats.items()
    }
    w = b.W.copy()
    w[:, :3, 3] *= scale
    metres = replace(b, W=w, splats=small, stills=(replace(b.stills[0], W=w[0]),))
    np.testing.assert_allclose(_pitch(metres), pitch * scale)
    a, c = resolve_detail(b, ["micro"]), resolve_detail(metres, ["micro"])
    np.testing.assert_allclose(c["s"], a["s"] * scale)
    np.testing.assert_allclose(c["o"], a["o"])


def test_observed_weights_and_stale_visibility(tmp_path):
    b = _scene(tmp_path)
    v = replace(b.stills[0], weight=0.25)
    b.splats.update(
        source_index=np.arange(5.0),
        fringe_views=np.ones(5),
        fringe_fraction=np.zeros(5),
    )
    full = resolve_detail(b, ["micro"])
    partial = resolve_detail(replace(b, stills=(v,)), ["micro"])
    assert b.splats["s"][0, 0] < partial["s"][0, 0] < full["s"][0, 0]
    assert not {"fringe_views", "fringe_fraction"} & full.keys()
    np.testing.assert_array_equal(full["source_index"], b.splats["source_index"])


def test_open_silhouettes_do_not_lose_fine_dark_or_bright_strands(tmp_path):
    b = _scene(tmp_path)
    v = b.stills[0]
    # A changed background and missing fine detail in one still are not
    # reason to erase isolated dark or bright strands in the free volume.
    Image.new("RGB", v.resolution, (204, 204, 204)).save(v.image)
    fibers = {key: a[:3] for key, a in b.splats.items()}
    result = resolve_detail(replace(b, splats=fibers), ["micro"])
    np.testing.assert_array_equal(result["s"], fibers["s"])
    np.testing.assert_array_equal(result["o"], fibers["o"])


def test_hidden_layers_and_registered_masks_are_respected(tmp_path):
    b = _scene(tmp_path)
    v = b.stills[0]
    c = b.splats
    # A pair of opaque layers shields the suspect streak from all native
    # rays. Their combined opacity terminates the ordered scan.
    p = np.array([[0, 0, -5], [0, 0, -4]], float)
    blocked = {k: np.concatenate([a, a[:2]]) for k, a in c.items()}
    blocked["x"][-2:] = p
    blocked["s"][-2:] = [500, 500, 1]
    blocked["o"][-2:] = 1
    blocked["c"][-2:] = 0.4
    result = resolve_detail(replace(b, splats=blocked), ["micro"])
    np.testing.assert_array_equal(result["s"], blocked["s"])
    # Restoring transmission reveals only the unmasked contradictory site.
    mask = tmp_path / "restricted.png"
    Image.fromarray(np.tile(np.arange(384) < 150, (192, 1))).save(mask)
    c["o"] = c["o"][:, None]
    field = resolve_detail(replace(b, stills=(replace(v, matte=mask),)), ["micro"])
    assert field["o"].shape == (b.num_splats, 1)
    assert field["s"][0, 0] > 0.28
    np.testing.assert_array_equal(field["s"][1:], c["s"][1:])


def test_reserved_inputs_and_crops_not_selected_as_evidence(tmp_path):
    b = _scene(tmp_path)
    v = b.stills[0]
    extra = replace(v, id="unused", image=tmp_path / "absent.png")
    mixed = replace(b, stills=(v, extra))
    assert resolve_detail(mixed, ["micro"])["s"][0, 0] > 0.28
    paths = (tmp_path / "a.png", tmp_path / "b.png", v.image)
    with pytest.raises(ValueError, match="reserved"):
        resolve_detail(replace(mixed, frame_paths=paths), ["micro"])
    with pytest.raises(ValueError, match="frame path"):
        resolve_detail(replace(mixed, frame_paths=paths[:1]), ["micro"])


def test_resolve_detail_cli_retains_images_and_lineage(tmp_path):
    b = _scene(tmp_path)
    source = write_bundle(
        tmp_path / "raw",
        W=b.W,
        K=b.K,
        resolution=b.resolution,
        splats=b.splats,
        stills=b.stills,
        splits=b.splits,
        export_ply=False,
    )
    result = tmp_path / "resolved"
    cmd = ["align", str(source), "--out", str(result), "--detail-view", "micro"]
    with pytest.raises(ValueError, match="classic"):
        main(cmd + ["--antialiased"])
    assert main(cmd) == 0
    out = read_bundle(result)
    assert out.ply_path.is_file()
    assert out.stills[0].image == b.stills[0].image
    assert out.splits == b.splits
    assert out.splats["s"][0, 0] > 0.28
    assert read_bundle(source).splats["s"][0, 0] < 0.04


def test_combined_operation_remeasures_fringe_after_covariance_change(tmp_path):
    b = _scene(tmp_path)
    b.W[0, 0, 3], b.W[2, 0, 3] = -2, 2
    b = replace(b, splits={"train": [0, 1, 2]})
    source = write_bundle(
        tmp_path / "raw",
        W=b.W,
        K=b.K,
        resolution=b.resolution,
        splats=b.splats,
        splits=b.splits,
        export_ply=False,
    )
    photos = np.full((3, 64, 96, 3), 202, "u1")
    updated = replace(b, splats=resolve_detail(b, ["micro"]))
    expected = clean_fringe(updated, photos, observer=Observer(updated, eps=0.15))
    dest = align_bundle(
        source,
        tmp_path / "done",
        stills=b.stills,
        fixed_stills=True,
        images=photos,
        clean_fringe=True,
        detail_views=["micro"],
        export_ply=False,
    )
    measured = read_bundle(dest)
    for name in ("fringe_views", "fringe_fraction", "source_index", "s", "o"):
        np.testing.assert_allclose(measured.splats[name], expected[name], atol=1e-6)


@pytest.mark.parametrize("views", [[], ["absent"], ["micro", "micro"], "micro"])
def test_bad_selections_and_filter_settings(tmp_path, views):
    b = _scene(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        resolve_detail(b, views)
    with pytest.raises(ValueError, match="variance"):
        resolve_detail(b, ["micro"], eps2d=0)
    with pytest.raises(ValueError, match="background"):
        resolve_detail(b, ["micro"], background=[0, 0, np.nan])
