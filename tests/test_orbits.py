# SPDX-License-Identifier: MIT
"""Camera conventions, ragged capture paths, sampling, and bundle compatibility."""

import json

import numpy as np
import pytest

from gaussian_capture import (
    BUNDLE_SCHEMA,
    angular_weights,
    bundle_weights,
    elevations,
    orbit_metadata,
    read_bundle,
    reconstruct_bundle,
    validate_bundle,
    write_bundle,
)
from gaussian_capture.cli import main
from gaussian_capture.orbits import labels
from gaussian_capture.sfm import neutral_clips


def _poses(yaw, tilt):
    yaw, tilt = np.deg2rad(np.broadcast_arrays(yaw, tilt))
    out = np.repeat(np.eye(4)[None], len(yaw), axis=0)
    look = np.stack(
        (-np.sin(yaw) * np.cos(tilt), np.sin(tilt), np.cos(yaw) * np.cos(tilt)), 1
    )
    right = np.stack((np.cos(yaw), np.zeros_like(yaw), np.sin(yaw)), 1)
    out[:, :3, :3] = np.stack((right, np.cross(look, right), look), 1)
    out[:, 2, 3] = 10.0
    return out


def _setup():
    W = _poses([0, 15, 0, 30, 15, 30], [0, 0, 30, -25, 30, 0])
    K = np.repeat(
        np.array([[[27.0, 0.0, 16.0], [0.0, 27.0, 16.0], [0.0, 0.0, 1.0]]]), len(W), 0
    )
    points = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    cloud = {
        "x": points,
        "q": np.tile([1, 0, 0, 0], (4, 1)),
        "s": np.ones_like(points),
        "o": np.ones(4) * 0.8,
        "c": np.ones_like(points) * 0.5,
    }
    return W, K, cloud


def test_paths_are_measured_in_the_declared_world_frame():
    W, _, _ = _setup()
    np.testing.assert_allclose(elevations(W), [0, 0, 30, -25, 30, 0], atol=1e-8)
    np.testing.assert_allclose(elevations(W, [0, 4, 0]), -elevations(W))
    ids = [90, 90, -2, 7, -2, 90]
    names = ["turn", "tilted path", "sweep"]
    meta = orbit_metadata(W, ids, names=names, elevation=0.25)
    assert [p["id"] for p in meta["takes"]] == [90, -2, 7]
    assert [p["views"] for p in meta["takes"]] == [3, 2, 1]
    assert [p["name"] for p in meta["takes"]] == names
    assert meta["takes"][1]["elevation_range_deg"] == pytest.approx([30.0, 30.0])
    assert meta["elevation_weight"] == 0.25
    with pytest.raises(ValueError, match="world-up"):
        elevations(W, [0, 0, 0])
    with pytest.raises(ValueError, match="name"):
        orbit_metadata(W, ids, names=["missing"])


@pytest.mark.parametrize(
    "bad", [[1, 2.5], [False, 1], ["x", 2], ["ok", " "], [1], [[0], [2]], [2**70, 4]]
)
def test_take_ids_reject_ambiguous_coercions(bad):
    with pytest.raises(ValueError):
        labels(bad, 2)


def test_equal_mass_per_crossing_pair_with_no_disjoint_endpoint_vote():
    W = _poses([0, 90, 0, 90, 0, 180], 0.0)
    tags = ["ring", "ring", "a", "b", "c", "remote"]
    ids = np.arange(len(W))
    p = angular_weights(W, ids, tags)
    assert p == pytest.approx([0.1, 0.1, 0.2, 0.2, 0.2, 0.2])
    # ring-a, ring-b, ring-c and a-c each receive one vote. The first three
    # pairs divide theirs 1:2 by the base density. The fourth divides equally.
    vote = np.array([2 / 3, 1 / 3, 2 / 3 + 1 / 2, 2 / 3, 2 / 3 + 1 / 2, 0]) / 4
    q = angular_weights(W, ids, tags, crossing=0.5, width=0.04)
    np.testing.assert_allclose(q, 0.5 * p + 0.5 * vote, rtol=1e-10)
    perm = np.array([2, 1, 5, 0, 3, 4])
    np.testing.assert_allclose(
        angular_weights(W, perm, tags, crossing=0.5, width=0.04), q[perm]
    )


def test_elevation_balancing_and_holdout_isolation():
    W = _poses([0, 90, 180, 270, 0, 50], [0, 0, 0, 0, 45, -40])
    train = np.arange(5)
    paths = [80, 80, 80, 80, 80, -4]
    flat = angular_weights(W, train, paths)
    vertical = angular_weights(W, train, paths, elevation=1.0)
    assert flat[-1] == pytest.approx(0.2, abs=1.0e-6)
    assert vertical[-1] == pytest.approx(0.5, abs=1.0e-6)
    W[-1] = np.nan
    np.testing.assert_array_equal(
        angular_weights(W, train, paths, elevation=1.0, crossing=0.3), vertical
    )
    for kwargs in (
        {"crossing": 1.0},
        {"elevation": 1.1},
        {"elevation": -0.1},
        {"width": 0.0},
    ):
        with pytest.raises(ValueError):
            angular_weights(W, train, paths, **kwargs)


def test_legacy_bundles_remain_valid_and_new_metadata_is_checked(tmp_path):
    W, K, cloud = _setup()
    opts = {
        "W": W,
        "K": K,
        "splats": cloud,
        "resolution": (32, 32),
        "export_ply": False,
        "splits": {"train": [0, 2, 3, 4, 5], "val": [1]},
    }
    old = read_bundle(write_bundle(tmp_path / "old", **opts))
    assert old.manifest["schema"] == BUNDLE_SCHEMA == "gaussian-capture.bundle/1"
    assert old.manifest["metadata"] == {}
    np.testing.assert_array_equal(old.take_ids, np.zeros(len(W)))
    np.testing.assert_allclose(old.elevation_deg, elevations(W), atol=1.0e-4)
    ids = ["A", "A", "path long", "z", "path long", "A"]
    path = write_bundle(
        tmp_path / "new",
        **opts,
        take_ids=ids,
        world_up=[0, -3, 0],
        elevation_weight=0.3,
        metadata={"crossing": 0.2},
    )
    assert validate_bundle(path) == []
    b = read_bundle(path)
    np.testing.assert_array_equal(b.take_ids, ids)
    np.testing.assert_allclose(b.world_up, [0, -1, 0])
    train = [3, 4, 2, 0]
    np.testing.assert_allclose(
        bundle_weights(b, train),
        angular_weights(b.W, train, ids, crossing=0.2, elevation=0.3),
    )
    np.testing.assert_allclose(
        bundle_weights(b, train, crossing=0.0, elevation=0.0),
        angular_weights(b.W, train, ids),
    )
    with pytest.raises(ValueError, match="reserved"):
        bundle_weights(b, [1, 3])
    m = path / "manifest.json"
    original = json.loads(m.read_text())
    for key, value in (
        ("elevation_deg", [45.0] * len(W)),
        ("takes", []),
        ("world_up", [1, 0, 0]),
        ("take_ids", [0]),
        ("crossing", 1.0),
        ("elevation_weight", -1.0),
    ):
        tampered = json.loads(json.dumps(original))
        tampered["metadata"][key] = value
        m.write_text(json.dumps(tampered))
        assert any("orbit metadata" in issue for issue in validate_bundle(path))
    with pytest.raises(ValueError, match="Conflicting"):
        write_bundle(
            tmp_path / "clash", **opts, take_ids=ids, metadata={"take_ids": [0] * 6}
        )


def test_reuse_scene_preserves_interleaved_calibration_and_splits(tmp_path):
    W, K, cloud = _setup()
    ids = np.array([10, 10, 40, -4, 40, 10])
    scene = tmp_path / "scene.npz"
    np.savez(
        scene,
        W=W,
        K=K,
        p=cloud["x"],
        rgb=np.zeros((4, 3), np.uint8),
        take_ids=ids,
        train=[0, 1, 3, 4, 5],
        val=[2],
        take_names=["x", "long name", "s"],
        world_up=[0, 1, 0],
    )
    frames = np.zeros((6, 32, 32, 3), dtype=np.uint8)
    out = reconstruct_bundle(
        {"stack": frames},
        tmp_path / "bundle",
        scene_npz=scene,
        trainer=lambda *a, **kw: cloud,
        device="cpu",
        export_ply=False,
        elevation=0.2,
    )
    b = read_bundle(out)
    np.testing.assert_array_equal(b.take_ids, ids)
    assert b.splits["val"] == [2]
    assert b.manifest["metadata"]["takes"][1]["name"] == "long name"
    np.testing.assert_allclose(b.elevation_deg, -elevations(W), atol=1.0e-4)
    with pytest.raises(ValueError, match="held views"):
        reconstruct_bundle(
            {"stack": frames}, tmp_path / "bad", scene_npz=scene, holdout=[1]
        )


def test_cli_forwards_extra_paths_in_order_and_accepts_duplicate_stems(
    tmp_path, monkeypatch
):
    import gaussian_capture.dense_register as dense

    paths = []
    for i, n in enumerate([2, 3, 4, 3]):
        dest = tmp_path / str(i) / "orbit.npy"
        dest.parent.mkdir()
        np.save(dest, np.full((n, 32, 32, 3), i, dtype=np.uint8))
        paths.append(str(dest))

    def register(clips, **opts):
        assert list(clips) == ["orbit", "orbit_2", "orbit_3", "orbit_4"]
        assert [len(x) for x in clips.values()] == [2, 3, 4, 3]
        assert [x[0, 0, 0, 0] for x in clips.values()] == [0, 1, 2, 3]
        assert opts["fixed_focals"] == [20.0, 21.0, 22.0, 23.0]
        assert opts["device"] == "cpu"
        return clips, None

    def tables(clips, grid, names, *, up, pixels_per_unit, seed_radius):
        assert (pixels_per_unit, seed_radius) == (0.5, 0.0)
        assert len({n for take in names for n in take}) == 12
        return {"W": np.tile(np.eye(4), (12, 1, 1)), "take_names": list(clips)}, {}

    monkeypatch.setattr(dense, "register", register)
    monkeypatch.setattr(dense, "tables", tables)
    dst = tmp_path / "output.npz"
    argv = [
        "register",
        paths[0],
        "--extra-orbits",
        *paths[1:3],
        "--extra-orbits",
        paths[3],
        "--out",
        str(dst),
        "--device",
        "cpu",
        "--pixels-per-unit",
        ".5",
        "--seed-radius",
        "0",
        "--fixed-focals",
        "20",
        "21",
        "22",
        "23",
    ]
    assert main(argv) == 0
    assert np.load(dst, allow_pickle=False)["W"].shape == (12, 4, 4)
    with pytest.raises(SystemExit):
        main(argv)


def test_ragged_recovery_from_sparse_columns_and_old_names():
    frames = np.arange(8)
    clips, names = neutral_clips(
        frames, list("abcdefgh"), [19, -3, -3, 7, 7, 19, 19, 19]
    )
    assert [x.tolist() for x in clips.values()] == [[0, 5, 6, 7], [1, 2], [3, 4]]
    assert names == [list("afgh"), list("bc"), list("de")]
    old, paths = neutral_clips(
        frames, ["image", "vase", "x", "y", "v0", "v1", "v2", "v3"]
    )
    assert [len(b) for b in old.values()] == [4, 4]
    assert paths[1][0] == "v0"


def test_combined_stack_with_legacy_metadata_still_tracks_sparse_labels(tmp_path):
    W, K, cloud = _setup()
    scene = tmp_path / "scene.npz"
    np.savez(scene, W=W, K=K, p=cloud["x"], rgb=np.zeros((4, 3), np.uint8))
    frames = np.zeros((6, 32, 32, 3), dtype=np.uint8)
    ids = [3, 3, 3, 70, 25, 25]
    result = reconstruct_bundle(
        {"stack": frames},
        tmp_path / "bundle",
        scene_npz=scene,
        trainer=lambda *a, **kw: cloud,
        device="cpu",
        export_ply=False,
        metadata={"take_ids": ids},
    )
    np.testing.assert_array_equal(read_bundle(result).take_ids, ids)
    with pytest.raises(ValueError, match="already provides"):
        reconstruct_bundle(
            {"s": frames}, tmp_path / "bad", scene_npz=scene, pixels_per_unit=1.0
        )
