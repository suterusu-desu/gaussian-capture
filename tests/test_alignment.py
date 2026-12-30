# SPDX-License-Identifier: MIT
"""Cross-take registration with a textured, curved free-space target."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from gaussian_capture import (
    CalibratedStill,
    SplatBundle,
    align_bundle,
    read_bundle,
    refine_drift,
    register_still,
    write_bundle,
)
from gaussian_capture._observations import Observer
from gaussian_capture.cli import main
from gaussian_capture.tracks import _project


def _image(observer, w, k, size):
    return np.clip(255 * observer(w, k, size).rgb + 0.5, 0, 255).astype("u1")


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(42)
    x, y = np.mgrid[-80:80:4, -60:60:4]
    z = 15 * np.cos(x / 31) + 10 * np.cos(y / 18)
    xyz = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    n = len(xyz)
    cloud = {
        "x": xyz,
        "q": np.tile([1, 0, 0, 0], (n, 1)),
        "s": np.tile([2.7, 2.7, 0.25], (n, 1)),
        "o": np.full(n, 0.96),
        "c": rng.uniform(0.01, 0.87, (n, 3)),
    }
    true = np.repeat(np.eye(4)[None], 6, axis=0)
    true[:, :3, :3] = Rotation.from_euler(
        "yx", [[0, 0], [-4, 0], [4, 0], [0, -5], [0, 5], [0, 11]], degrees=True
    ).as_matrix()
    true[:, 2, 3] = 180
    k = np.tile([[220.0, 0, 96], [0, 201.0, 69], [0, 0, 1]], (6, 1, 1))
    w = true.copy()
    shift = np.eye(4)
    shift[:3, :3] = Rotation.from_rotvec(np.deg2rad([0.3, -0.5, 1.1])).as_matrix()
    shift[:3, 3] = [5, -2, 0.5]
    w[3:] = true[3:] @ shift
    metadata = {"take_ids": ["a"] * 3 + ["b"] * 3}
    bundle = SplatBundle(
        Path(),
        {"metadata": metadata},
        w,
        k,
        (192, 144),
        cloud,
        splits={"train": [0, 1, 2, 3, 4], "val": [5]},
    )
    observe = Observer(bundle)
    frames = np.stack(
        [_image(observe, a, b, bundle.resolution) for a, b in zip(true, k, strict=True)]
    )
    return bundle, true, frames


def _error(x, w, k, true, lens):
    delta = _project(x, w, k)[0] - _project(x, true, lens)[0]
    return np.linalg.norm(delta, axis=1)


def test_six_pixel_crossing_with_outliers_and_forbidden_rows(scene):
    b, true, frames = scene
    original = b.W.copy()

    class TrainingOnly:
        dtype = frames.dtype
        shape = frames.shape

        def __getitem__(self, index):
            assert index in b.splits["train"]
            image = frames[index].copy()
            if index == 3:
                image[30:80, 5:45] = 0
            return image

    fixed = refine_drift(b, TrainingOnly(), focus=[-65, -50, -10, 65, 50, 30])
    np.testing.assert_array_equal(fixed[[0, 1, 2, 5]], original[[0, 1, 2, 5]])
    np.testing.assert_array_equal(b.W, original)
    changes = np.linalg.inv(original[3:5]) @ fixed[3:5]
    np.testing.assert_allclose(changes[0], changes[1], atol=1e-6)
    for i in [3, 4]:
        raw = _error(b.splats["x"], original[i], b.K[i], true[i], b.K[i])
        new = _error(b.splats["x"], fixed[i], b.K[i], true[i], b.K[i])
        assert np.median(raw) > 5.5
        assert np.percentile(new, 90) < 0.4


def test_drift_rejects_missing_support(scene):
    b, _, frames = scene
    with pytest.raises(ValueError, match="cross-take"):
        refine_drift(b, np.zeros_like(frames))
    with pytest.raises(ValueError, match="cross-take"):
        refine_drift(b, frames, max_angle=1)
    with pytest.raises(ValueError, match="reserved"):
        refine_drift(replace(b, splits={"train": [0, 1], "held": [1]}), frames)
    with pytest.raises(ValueError, match="reference"):
        refine_drift(b, frames, reference="missing")


def test_independent_camera_respects_mask_and_native_pixel_scale(scene, tmp_path):
    b, true, _ = scene
    size = (384, 288)
    lens = np.diag([2, 2, 1]) @ b.K[3]
    frame = _image(Observer(b), true[3], lens, size)
    frame[:50] = 0
    mask = np.full(frame.shape[:2], 255, np.uint8)
    mask[:50] = 0
    path = tmp_path / "image.png"
    matte = tmp_path / "matte.png"
    Image.fromarray(frame).save(path)
    Image.fromarray(mask).save(matte)
    view = CalibratedStill("wide", path, size, b.W[3], lens, matte=matte)
    out = register_still(b, view, region=[15, 2, 379, 284], max_side=192)
    assert out.resolution == size
    assert out.image.read_bytes() == path.read_bytes()
    np.testing.assert_array_equal(view.K, lens)
    error = _error(b.splats["x"], out.W, out.K, true[3], lens)
    assert np.percentile(error, 90) < 0.7
    with pytest.raises(ValueError, match="region"):
        register_still(b, view, region=[0, 0, 400, 400])
    Image.new("L", size, 0).save(matte)
    with pytest.raises(ValueError, match="shared texture"):
        register_still(b, view)


def test_sensor_roll_scale_and_principal_point_keep_camera_center(scene, tmp_path):
    b, true, frames = scene
    photo = tmp_path / "detail.png"
    Image.fromarray(frames[3]).save(photo)
    w = true[3].copy()
    w[:3] = Rotation.from_rotvec([0, 0, 0.015]).as_matrix() @ w[:3]
    k = b.K[3].copy()
    k[:2, 2] += [4, -2.8]
    k[:2, :2] *= 1.018
    view = CalibratedStill("detail", photo, b.resolution, w, k)
    reg = register_still(b, view, mode="sensor")
    np.testing.assert_allclose(
        np.linalg.inv(reg.W)[:3, 3], np.linalg.inv(w)[:3, 3], atol=1e-8
    )
    error = _error(b.splats["x"], reg.W, reg.K, true[3], b.K[3])
    assert np.percentile(error, 90) < 0.25


def test_alignment_cli_preserves_all_typed_rows_and_rebases_paths(scene, tmp_path):
    b, true, frames = scene
    source = tmp_path / "bundle"
    source.mkdir()
    paths = []
    for i, im in enumerate(frames):
        path = source / f"f{i}.png"
        Image.fromarray(im).save(path)
        paths.append(path)
    write_bundle(
        source,
        W=b.W,
        K=b.K,
        resolution=b.resolution,
        splats=b.splats,
        splits=b.splits,
        take_ids=b.take_ids,
        take_names=["outer", "inner"],
        frame_paths=paths,
        points_mm=b.splats["x"][:5],
        export_ply=False,
    )
    # No held photograph may be decoded for correction or attached as supervision.
    paths[-1].write_bytes(b"reserved")
    view = CalibratedStill("calibrated", paths[1], b.resolution, true[1], b.K[1])
    seed = tmp_path / "stills.json"
    seed.write_text(json.dumps([view.record(tmp_path)]), encoding="utf8")
    out = tmp_path / "out"
    assert (
        main(
            [
                "align",
                str(source),
                "--drift",
                "--reference",
                "a",
                "--out",
                str(out),
                "--stills",
                str(seed),
                "--fixed-stills",
            ]
        )
        == 0
    )
    result = read_bundle(out)
    assert len(result.stills) == 1
    np.testing.assert_array_equal(result.stills[0].W, view.W)
    assert result.frame_paths == tuple(paths)
    assert result.ply_path.is_file()
    assert result.splits == b.splits
    np.testing.assert_array_equal(result.K, b.K)
    np.testing.assert_array_equal(result.W[5], b.W[5].astype("f"))
    np.testing.assert_array_equal(result.points_mm, b.splats["x"][:5].astype("f"))
    assert result.manifest["metadata"]["takes"][1]["name"] == "inner"
    assert np.linalg.norm(result.W[3] - true[3]) < 1.0
    with pytest.raises(FileExistsError):
        align_bundle(source, out, drift=True)
    Image.fromarray(frames[5]).save(paths[-1])
    with pytest.raises(ValueError, match="reserved"):
        align_bundle(source, tmp_path / "bad", stills=[replace(view, image=paths[-1])])


def test_json_sensor_and_fixed_inputs_can_share_one_registration(scene, tmp_path):
    b, true, frames = scene
    source = write_bundle(
        tmp_path / "base",
        W=b.W,
        K=b.K,
        resolution=b.resolution,
        splats=b.splats,
        splits=b.splits,
        export_ply=False,
    )
    for i in (0, 3):
        Image.fromarray(frames[i]).save(tmp_path / f"v{i}.png")
    lens = b.K[3].copy()
    lens[:2, 2] += [4, -2]
    image = CalibratedStill("tune", tmp_path / "v3.png", b.resolution, true[3], lens)
    fixed = replace(image, id="trusted", image=tmp_path / "v0.png", W=true[0], K=b.K[0])
    records = [
        {
            **image.record(tmp_path),
            "registration": "sensor",
            "region": [5, 4, 188, 139],
        },
        {**fixed.record(tmp_path), "registration": "fixed"},
    ]
    path = tmp_path / "stills.json"
    path.write_text(json.dumps(records), encoding="utf8")
    out = align_bundle(source, tmp_path / "aligned", stills=path, export_ply=False)
    result = read_bundle(out)
    np.testing.assert_array_equal(result.stills[1].W, true[0])
    np.testing.assert_allclose(result.stills[0].K, b.K[3], atol=0.2)
    assert "region" not in result.manifest["stills"][0]
    with pytest.raises(ValueError, match="Conflicting"):
        align_bundle(source, tmp_path / "other", stills=path, fixed_stills=True)
