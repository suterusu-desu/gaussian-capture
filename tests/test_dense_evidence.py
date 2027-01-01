"""Analytic plane with known source rays, mismatches and a missing observation."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_capture.cli import main
from gaussian_capture.dense_bundle import Grid, reliability
from gaussian_capture.dense_evidence import compare_depth, read, record
from gaussian_capture.dense_register import tables


def plane():
    p = torch.arange(20.5, 80, 5, dtype=torch.float64)
    pixel = torch.cartesian_prod(p, p).repeat(4, 1, 1)
    W = torch.eye(4, dtype=torch.float64).repeat(4, 1, 1)
    W[:, 0, 3] = torch.arange(4) * 0.1
    W[:, 2, 3] = 3
    target = (torch.arange(4)[:, None] + torch.arange(1, 4)) % 4
    match = pixel[:, None].repeat(1, 3, 1, 1)
    match[..., 0] += (W[target, 0, 3] - W[:, None, 0, 3])[..., None] * 100 / 3
    match[..., 1] += 0.05
    match[0, :, 1, 1] += 5
    root = torch.eye(2).repeat(4, 3, len(p) ** 2, 1, 1)
    root[0, :, 0] = 0
    clips = torch.zeros(4, dtype=torch.long)
    grid = Grid(
        W,
        torch.tensor([100.0], dtype=torch.float64).log(),
        clips,
        torch.tensor([50.0, 50.0]),
        pixel,
        torch.ones_like(pixel[..., 0]) / 3,
        target,
        match,
        root,
    )
    views = SimpleNamespace(
        count=[4],
        pixel=pixel,
        valid=torch.ones_like(grid.inverse, dtype=torch.bool),
        frames=np.zeros((4, 100, 100, 3), "u1"),
        names=["orbit"],
        clip=clips,
        size=(100, 100),
    )
    views.valid[2, 4] = False
    scene, _ = tables(
        views,
        grid,
        [["a", "b", "c", "d"]],
        points=101,
        pixels_per_unit=1.0,
        seed_radius=0.0,
    )
    return scene, grid, views.valid


def test_measured_subset_keeps_camera_ids_and_seed_indices():
    scene, grid, valid = plane()
    ids = np.array([0, 2, 5, 7])
    scene["W"] = np.repeat(np.eye(4)[None], 8, axis=0)
    scene["W"][ids] = grid.pose.numpy()
    i, j = valid.nonzero(as_tuple=True)
    scene["p"] = grid.points()[i, j].numpy()
    stats = reliability(grid, with_energy=True)
    args = (scene, valid, grid.pixel, grid.points(), grid.pose, i, j, *stats)
    record(*args, source_ids=ids)
    rows = read(scene)[scene["seed_ray"]]
    np.testing.assert_array_equal(rows["source"], ids[i.numpy()])
    np.testing.assert_allclose(rows["pixel"], grid.pixel[i, j].numpy())
    for wrong in ([0, 1, 5, 7], ids[::-1], [0, 2, 2, 7], [0, 2, 5, 8]):
        with pytest.raises(ValueError, match="ordered source"):
            record(*args, source_ids=wrong)


def test_dense_evidence_before_selection_and_seed_alignment():
    scene, grid, valid = plane()
    rays = read(scene)
    assert len(rays) == int(valid.sum()) > len(scene["p"])
    for key, field in zip(
        ("relative_sigma", "error_px", "observations"), reliability(grid), strict=True
    ):
        np.testing.assert_allclose(rays[key], field[valid].numpy(), rtol=1e-6)
    assert rays["observations"][0] == 0
    assert rays["error_px"][1] > 5
    assert rays["noise_sigma"][1] > rays["noise_sigma"][2]
    rows = rays[scene["seed_ray"]]
    ids = rows["source"]
    assert np.all(rows["error_px"] < 2.4)
    assert np.all(rows["observations"] >= 3)
    X = (
        np.einsum("nij,nj->ni", scene["W"][ids, :3, :3], scene["p"])
        + scene["W"][ids, :3, 3]
    )
    np.testing.assert_allclose(X[:, 2], rows["depth"], atol=1.0e-5)
    uv = np.einsum("nij,nj->ni", scene["K"][ids, :2], X) / X[:, 2, None]
    np.testing.assert_allclose(uv, rows["pixel"], atol=1.0e-5)
    depth = rays["depth"].copy()
    depth[2] = np.inf
    depth[3] *= 1.1
    delta, used, outside = compare_depth(rays, depth)
    assert not used[:3].any()
    assert outside.sum() == 1 and outside[3] and delta[3] > 0
    assert read({"W": scene["W"]}) is None
    with pytest.raises(ValueError, match="Incomplete"):
        read({"dense_rays": rays})
    with pytest.raises(ValueError, match="Invalid dense"):
        read({**scene, "seed_ray": scene["seed_ray"] + len(rays)})
    scene["W"][0, 0, 3] += 1
    with pytest.raises(ValueError, match="no longer matches"):
        read(scene)


def test_settlement_does_not_relabel_old_measurements(tmp_path, monkeypatch):
    from gaussian_capture import settle

    scene, _, _ = plane()
    path = tmp_path / "registered.npz"
    np.savez_compressed(path, **scene)
    frames = {"one": np.zeros((4, 100, 100, 3), dtype="u1")}
    monkeypatch.setattr(settle, "settle", lambda images, W, K, p, takes: (W, K))
    updated = settle.settle_scene(path, frames, tmp_path / "settled.npz")
    with np.load(updated, allow_pickle=False) as data:
        assert read(data) is None
        np.testing.assert_array_equal(data["p"], scene["p"])
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(read(data), scene["dense_rays"])


def test_audit_reads_registered_rays_in_camera_order(tmp_path):
    scene, _, _ = plane()
    scene_path = tmp_path / "scene.npz"
    np.savez_compressed(scene_path, **scene, train=[2, 0], val=[1, 3])
    for offset in (0.0, 10.0):
        mesh = tmp_path / f"mesh-{offset}.npz"
        out = tmp_path / f"coverage-{offset}.npz"
        vertices = np.array(
            [[-200, -200, offset], [0, 200, offset], [200, -200, offset]]
        )
        np.savez(mesh, vertices=vertices, triangles=[[0, 1, 2]])
        assert (
            main(
                [
                    "audit",
                    str(scene_path),
                    "--surface",
                    str(mesh),
                    "--backend",
                    "numpy",
                    "--out",
                    str(out),
                ]
            )
            == 0
        )
        with np.load(out, allow_pickle=False) as result:
            rows = json.loads(str(result["summary"]))["registration"]
        assert [r["source"] for r in rows] == [2, 0]
        assert [r["compared"] for r in rows] == [143, 142]
        for row in rows:
            assert row["beyond_3sigma"] == (row["compared"] if offset else 0)
            assert row["median_signed_depth"] == pytest.approx(offset, abs=1.0e-5)


def test_reconstruction_carries_only_measured_ray_identity(tmp_path):
    from test_reconstruct import _stub_trainer

    from gaussian_capture import read_bundle, reconstruct_bundle

    scene, _, _ = plane()
    frames = tmp_path / "frames.npy"
    np.save(frames, np.full((4, 100, 100, 3), 128, np.uint8))
    path = tmp_path / "scene.npz"

    def run(**kwargs):
        np.savez(path, **scene)
        return reconstruct_bundle(
            [frames], tmp_path / "out", scene_npz=path, closed=True,
            max_radius=None, device="cpu", trainer=_stub_trainer, **kwargs
        )

    with pytest.raises(ValueError, match="reserved"):
        run(metadata={"dense_digest": "fake"})
    saved = scene["dense_rays"].copy()
    scene["dense_rays"]["depth"][1] += 2
    with pytest.raises(ValueError, match="no longer matches"):
        run()
    assert not (tmp_path / "out").exists()
    scene["dense_rays"] = saved
    result = read_bundle(run())
    assert result.manifest["metadata"]["dense_digest"] == str(scene["dense_digest"])
