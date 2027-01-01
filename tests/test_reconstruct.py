"""CPU unit tests for the standalone capture-to-splat-bundle reconstruction pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from gaussian_capture import (
    load_frames,
    load_mattes,
    make_splits,
    read_bundle,
    reconstruct_bundle,
    validate_bundle,
)
from gaussian_capture.cli import main as cli_main


def _make_scene(n_views: int = 6, size: int = 32):
    W = np.repeat(np.eye(4, dtype=np.float32)[None], n_views, axis=0)
    W[:, 2, 3] = 900.0
    K = np.zeros((n_views, 3, 3), dtype=np.float32)
    K[:, 0, 0] = 600.0
    K[:, 1, 1] = 600.0
    K[:, 0, 2] = size * 0.5
    K[:, 1, 2] = size * 0.5
    K[:, 2, 2] = 1.0
    rng = np.random.default_rng(7)
    p = rng.normal(0.0, 40.0, size=(32, 3)).astype(np.float32)
    rgb = rng.integers(40, 220, size=(32, 3), dtype=np.uint8)
    return W, K, p, rgb


def _stub_trainer(
    W_np, K_np, images_u8, points_mm, colors_u8, **kwargs
) -> dict[str, np.ndarray]:
    n = len(points_mm)
    q = np.zeros((n, 4), dtype=np.float32)
    q[:, 0] = 1.0
    return {
        "x": points_mm.astype(np.float32),
        "q": q,
        "s": np.full((n, 3), 1.5, dtype=np.float32),
        "o": np.full((n,), 0.8, dtype=np.float32),
        "c": (colors_u8.astype(np.float32) / 255.0).clip(0.01, 0.99),
    }


def test_load_frames_from_png_dir_and_npy(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for i in range(4):
        arr = np.full((16, 20, 3), 20 * i, dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{i:03d}.png")

    loaded = load_frames(img_dir)
    assert loaded.shape == (4, 16, 20, 3)
    assert loaded.dtype == np.uint8
    assert int(loaded[2, 0, 0, 0]) == 40

    npy_path = tmp_path / "stack.npy"
    np.save(npy_path, loaded)
    loaded_npy = load_frames(npy_path)
    np.testing.assert_array_equal(loaded_npy, loaded)

    mattes = np.full((4, 16, 20), 255, dtype=np.uint8)
    matte_path = tmp_path / "mattes.npy"
    np.save(matte_path, mattes)
    loaded_m = load_mattes(matte_path, 4, (16, 20))
    assert loaded_m.shape == (4, 16, 20)


def test_make_splits_disjoint_and_fail_closed():
    sp = make_splits(25, holdout_every=12)
    assert sp["val"] == [11, 23]
    assert set(sp["train"]).isdisjoint(sp["val"])
    assert len(sp["train"]) + len(sp["val"]) == 25

    small = make_splits(4, holdout_every=12)
    assert small["val"] == [3]
    assert small["train"] == [0, 1, 2]

    with pytest.raises(ValueError, match="at least 2"):
        make_splits(1)
    with pytest.raises(ValueError, match="out of range"):
        make_splits(4, holdout=[5])


def test_reconstruct_bundle_with_scene_and_saved_frames(tmp_path):
    n_views, size = 6, 24
    frames = np.full((n_views, size, size, 3), 120, dtype=np.uint8)
    frames_npy = tmp_path / "frames.npy"
    np.save(frames_npy, frames)

    W, K, p, rgb = _make_scene(n_views, size)
    scene_npz = tmp_path / "scene.npz"
    np.savez(scene_npz, W=W, K=K, p=p, rgb=rgb)

    captured_kwargs = {}

    def _spy_trainer(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return _stub_trainer(*args, **kwargs)

    out_dir = reconstruct_bundle(
        [frames_npy],
        tmp_path / "bundle",
        scene_npz=scene_npz,
        closed=True,
        max_radius=None,
        save_frames=True,
        device="cpu",
        trainer=_spy_trainer,
    )
    assert validate_bundle(out_dir) == []
    assert captured_kwargs["max_radius"] is None
    b = read_bundle(out_dir)
    assert b.num_views == n_views
    assert b.num_splats == len(p)
    assert b.resolution == (size, size)
    assert len(b.frame_paths) == n_views
    assert all(fp.is_file() for fp in b.frame_paths)
    assert b.manifest["metadata"]["closed_subject"] is True
    assert b.manifest["metadata"]["max_radius_mm"] is None


def test_surface_witness_excludes_reserved_photographs(tmp_path, monkeypatch):
    from gaussian_capture.surface import Surface

    class Spy:
        def __init__(self, *args, **kwargs):
            self.seen = []

        def witness(self, *args, ids=None):
            self.seen.extend(ids)

    monkeypatch.setattr(Surface, "load", lambda path: None)
    monkeypatch.setattr("gaussian_capture.surface_hold.SurfaceHold", Spy)
    W, K, p, rgb = _make_scene()
    np.savez(tmp_path / "scene.npz", W=W, K=K, p=p, rgb=rgb)
    stack = np.zeros((len(W), 32, 32, 3), dtype=np.uint8)
    seen = []

    def spy(*args, **kwargs):
        seen.extend(kwargs["hold"].seen)
        return _stub_trainer(*args, **kwargs)

    monkeypatch.setattr("gaussian_capture.freespace.train_freespace_3dgs", spy)
    reconstruct_bundle(
        {"subject": stack}, tmp_path / "out", scene_npz=tmp_path / "scene.npz",
        mattes=stack, holdout=[2, 5], surface="stub",
        device="cpu", export_ply=False,
    )
    assert seen == [0, 1, 3, 4]


def test_cli_reconstruct_closed_flag_forwards_unbounded_radius(tmp_path, monkeypatch):
    n_views, size = 4, 16
    frames_npy = tmp_path / "frames.npy"
    np.save(frames_npy, np.full((n_views, size, size, 3), 90, dtype=np.uint8))
    W, K, p, rgb = _make_scene(n_views, size)
    scene_npz = tmp_path / "scene.npz"
    np.savez(scene_npz, W=W, K=K, p=p, rgb=rgb)

    seen = {}

    def _fake_train(*args, **kwargs):
        seen.update(kwargs)
        return _stub_trainer(*args, **kwargs)

    import gaussian_capture.freespace as fs

    monkeypatch.setattr(fs, "train_freespace_3dgs", _fake_train)

    out_dir = tmp_path / "cli_bundle"
    rc = cli_main(
        [
            "reconstruct",
            str(frames_npy),
            "--scene",
            str(scene_npz),
            "--out",
            str(out_dir),
            "--closed",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert seen["max_radius"] is None
    assert validate_bundle(out_dir) == []
