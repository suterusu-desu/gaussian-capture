"""Tests for splat-bundle interchange, PLY/GLB export, geometry, and relighting core."""

from __future__ import annotations

import json
import numpy as np
import pytest
import torch

from gaussian_capture import (
    BUNDLE_SCHEMA,
    SPLATS,
    cloud_to_gltf_attributes,
    covariance,
    det_3x3_closed,
    inv_3x3_closed,
    is_bundle,
    polar_decompose_3x3,
    quat_to_rotmat,
    read_bundle,
    read_ply,
    read_splat_glb,
    rodrigues,
    rotmat_to_quat,
    so3_log,
    validate_bundle,
    write_bundle,
    write_ply,
    write_splat_glb,
)
from gaussian_capture.cli import main as cli_main
from gaussian_capture.directional import axis_energy, choose_axes, edge_tensor
from gaussian_capture.normal_axis import principal_axis
from gaussian_capture.relight.light import Lamp, Rays, Studio
from gaussian_capture.relight.shading import shade


def _synthetic_cloud(n: int = 24, with_sh: bool = True) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 45.0, size=(n, 3)).astype(np.float32)
    q = rng.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    s = rng.uniform(0.6, 2.5, size=(n, 3)).astype(np.float32)
    o = rng.uniform(0.15, 0.95, size=(n,)).astype(np.float32)
    c = rng.uniform(0.1, 0.9, size=(n, 3)).astype(np.float32)
    out = {"x": x, "q": q, "s": s, "o": o, "c": c}
    if with_sh:
        out["H"] = rng.normal(0.0, 0.05, size=(n, 15, 3)).astype(np.float32)
    return out


def _synthetic_cameras(n_views: int = 4) -> tuple[np.ndarray, np.ndarray]:
    W = np.repeat(np.eye(4, dtype=np.float32)[None], n_views, axis=0)
    W[:, 2, 3] = 900.0
    K = np.zeros((n_views, 3, 3), dtype=np.float32)
    K[:, 0, 0] = 800.0
    K[:, 1, 1] = 800.0
    K[:, 0, 2] = 256.0
    K[:, 1, 2] = 256.0
    K[:, 2, 2] = 1.0
    return W, K


def test_splat_bundle_roundtrip_and_cli(tmp_path, capsys):
    W, K = _synthetic_cameras(4)
    cloud = _synthetic_cloud(32, with_sh=True)
    pts = cloud["x"][:12]
    cols = np.full((12, 3), 180, dtype=np.uint8)

    bdir = write_bundle(
        tmp_path / "subject_bundle",
        W=W,
        K=K,
        resolution=(512, 512),
        splats=cloud,
        points_mm=pts,
        colors_u8=cols,
        splits={"train": [0, 1, 2], "val": [3]},
        metadata={"capture_mode": "dense_ba"},
        export_ply=True,
    )
    assert is_bundle(bdir)
    assert validate_bundle(bdir) == []

    loaded = read_bundle(bdir)
    assert loaded.manifest["schema"] == BUNDLE_SCHEMA
    assert loaded.num_views == 4
    assert loaded.num_splats == 32
    assert loaded.sh_degree == 3
    assert loaded.resolution == (512, 512)
    assert loaded.ply_path is not None and loaded.ply_path.is_file()
    assert loaded.splits == {"train": [0, 1, 2], "val": [3]}
    np.testing.assert_allclose(loaded.W, W)
    np.testing.assert_allclose(loaded.K, K)
    np.testing.assert_allclose(loaded.splats["x"], cloud["x"])
    np.testing.assert_allclose(loaded.splats["H"], cloud["H"])
    np.testing.assert_allclose(loaded.points_mm, pts)

    # CLI validate, info, export
    assert cli_main(["validate", str(bdir)]) == 0
    assert cli_main(["info", str(bdir)]) == 0
    info = json.loads(capsys.readouterr().out.splitlines()[-10:][-1] if False else capsys.readouterr().out.split("OK:")[-1].split("\n", 1)[-1])
    assert info["num_splats"] == 32
    assert info["sh_degree"] == 3

    out_ply = tmp_path / "cli_out.ply"
    out_glb = tmp_path / "cli_out.glb"
    assert cli_main(["export", str(bdir), "--ply", str(out_ply), "--glb", str(out_glb)]) == 0
    assert out_ply.is_file()
    assert out_glb.is_file()


def test_bundle_validation_fails_closed(tmp_path):
    assert not is_bundle(tmp_path / "missing")
    assert validate_bundle(tmp_path / "missing") != []

    W, K = _synthetic_cameras(2)
    cloud = _synthetic_cloud(8, with_sh=False)
    cloud["x"][0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        write_bundle(tmp_path / "bad", W=W, K=K, resolution=(64, 64), splats=cloud)


def test_ply_and_glb_roundtrip(tmp_path):
    cloud = _synthetic_cloud(20, with_sh=True)
    attrs = cloud_to_gltf_attributes(cloud, scale_to_meters=0.001, flip_axes=True)

    ply_path = write_ply(tmp_path / "cloud.ply", attrs)
    back_ply = read_ply(ply_path)
    np.testing.assert_allclose(back_ply["POSITION"], attrs["POSITION"], atol=1e-6)
    np.testing.assert_allclose(back_ply[f"{SPLATS}:SCALE"], attrs[f"{SPLATS}:SCALE"], rtol=1e-5)
    np.testing.assert_allclose(back_ply[f"{SPLATS}:OPACITY"], attrs[f"{SPLATS}:OPACITY"], atol=1e-5)
    np.testing.assert_allclose(
        back_ply[f"{SPLATS}:SH_DEGREE_3_COEF_6"],
        attrs[f"{SPLATS}:SH_DEGREE_3_COEF_6"],
        atol=1e-6,
    )

    glb_path = write_splat_glb(tmp_path / "cloud.glb", attrs, extras={"tag": "unit"})
    back_glb, extras = read_splat_glb(glb_path)
    assert extras["tag"] == "unit"
    np.testing.assert_allclose(back_glb["POSITION"], attrs["POSITION"], atol=1e-6)
    np.testing.assert_allclose(back_glb[f"{SPLATS}:ROTATION"], attrs[f"{SPLATS}:ROTATION"], atol=1e-6)
    cov = covariance(back_glb[f"{SPLATS}:ROTATION"], back_glb[f"{SPLATS}:SCALE"])
    assert cov.shape == (20, 3, 3)


def test_so3_geometry_roundtrip():
    torch.manual_seed(7)
    w = torch.randn(16, 3) * 0.7
    R = rodrigues(w)
    np.testing.assert_allclose(so3_log(R).numpy(), w.numpy(), atol=1e-5)
    q = rotmat_to_quat(R)
    R2 = quat_to_rotmat(q)
    np.testing.assert_allclose(R2.numpy(), R.numpy(), atol=1e-5)
    eye = R @ inv_3x3_closed(R)
    np.testing.assert_allclose(eye.numpy(), np.broadcast_to(np.eye(3), (16, 3, 3)), atol=1e-5)
    np.testing.assert_allclose(det_3x3_closed(R).numpy(), np.ones(16), atol=1e-5)
    U, P = polar_decompose_3x3(R * 1.5)
    np.testing.assert_allclose(U.numpy(), R.numpy(), atol=1e-5)
    np.testing.assert_allclose(P.numpy(), np.broadcast_to(np.eye(3) * 1.5, (16, 3, 3)), atol=1e-5)


def test_directional_and_normal_axis_and_relight_superposition():
    target = torch.zeros(16, 16, 3)
    target[:, 8:, :] = 1.0
    rendered = torch.full((16, 16, 3), 0.5)
    et = edge_tensor(target, rendered)
    assert et.shape == (16, 16, 3)
    assert float(et[..., 0].sum()) > float(et[..., 2].sum())

    n_true = torch.tensor([[0.0, 0.0, 1.0]])
    proj = n_true[:, :, None] * n_true[:, None, :]
    axis = principal_axis(proj)
    assert axis.shape == (1, 3)
    assert abs(abs(float(axis[0, 2])) - 1.0) < 1e-5

    # Linear light superposition on generic shading kernel
    from types import SimpleNamespace

    class _Mat(SimpleNamespace):
        def __getitem__(self, idx):
            return _Mat(**{k: v[idx] for k, v in vars(self).items()})

    mat = _Mat(
        albedo=torch.tensor([[0.5, 0.4, 0.35]], dtype=torch.float32),
        roughness=torch.tensor([0.4], dtype=torch.float32),
        specular=torch.tensor([0.04], dtype=torch.float32),
        coat=torch.tensor([0.1], dtype=torch.float32),
        coat_roughness=torch.tensor([0.15], dtype=torch.float32),
        scatter=torch.tensor([[0.15, 0.06, 0.04]], dtype=torch.float32),
        hair=torch.tensor([False]),
    )
    n = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
    ax = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    v = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)

    def _rays(toward, power):
        k = toward.shape[1]
        return Rays(
            toward=toward,
            power=power,
            spread=torch.zeros(k),
            shade=torch.ones(1, k),
            veil=torch.ones(1, k),
            depth=torch.zeros(1, k),
        )

    t1 = torch.tensor([[[0.3, 0.4, 0.866]]], dtype=torch.float32)
    t1 = t1 / t1.norm(dim=-1, keepdim=True)
    p1 = torch.tensor([[[1.0, 0.8, 0.6]]], dtype=torch.float32)
    t2 = torch.tensor([[[-0.4, 0.2, 0.894]]], dtype=torch.float32)
    t2 = t2 / t2.norm(dim=-1, keepdim=True)
    p2 = torch.tensor([[[0.5, 0.7, 1.0]]], dtype=torch.float32)

    r1 = shade(mat, n, ax, v, _rays(t1, p1))
    r2 = shade(mat, n, ax, v, _rays(t2, p2))
    r12 = shade(mat, n, ax, v, _rays(torch.cat([t1, t2], dim=1), torch.cat([p1, p2], dim=1)))
    r0 = shade(mat, n, ax, v, _rays(t1, torch.zeros_like(p1)))
    np.testing.assert_allclose(r12.numpy(), (r1 + r2).numpy(), atol=1e-6)
    np.testing.assert_allclose(r0.numpy(), np.zeros_like(r0.numpy()), atol=1e-7)

    studio = Studio.even("head", clips=2, cells=16)
    assert len(studio.grid) == 16
    pts_lamp, spread = Lamp((0.0, 0.0, 1.0), (1.0, 1.0, 1.0), samples=4).points(torch.zeros(3))
    assert pts_lamp.shape == (4, 3) and spread.shape == (4,)
