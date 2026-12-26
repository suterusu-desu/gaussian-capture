from __future__ import annotations

import numpy as np
import pytest
import torch

from gaussian_capture.bundle import read_bundle, write_bundle
from gaussian_capture.cli import main
from gaussian_capture.line_field import line_constraints, line_solution
from gaussian_capture.refine import (
    bisect,
    footprint_support,
    limit_scale,
    pixel_scale,
    refine_cloud,
)
from gaussian_capture.relight.filament import filament
from gaussian_capture.sampling import angular_weights, draw_epoch
from gaussian_capture.visibility import fingerprint, moments


def cloud(tmp_path):
    w = np.repeat(np.eye(4)[None], 4, axis=0)
    w[:, 2, 3] = 100
    k = np.repeat(np.diag([200.0, 200.0, 1.0])[None], 4, axis=0)
    k[:, :2, 2] = 8.0
    x = np.zeros((6, 3))
    x[:, 0] = np.linspace(-1.0, 1.0, 6)
    bundle = write_bundle(
        tmp_path / "input",
        W=w,
        K=k,
        resolution=(16, 16),
        splats={
            "x": x,
            "q": np.tile([1.0, 0.0, 0.0, 0.0], (6, 1)),
            "s": np.full_like(x, 0.5),
            "o": np.full(6, 0.6),
            "c": np.full_like(x, 0.3),
            "H": np.full((6, 15, 3), 0.05),
        },
        splits={"train": [0, 1, 2], "val": [3]},
        metadata={"take_ids": [0, 0, 1, 1]},
        export_ply=False,
    )
    return read_bundle(bundle)


def test_held_out_isolation(tmp_path):
    b = cloud(tmp_path)

    def sample():
        return angular_weights(b.W, [0, 1, 2], [0, 0, 1, 1], crossing=0.5)

    expected = sample()
    np.testing.assert_allclose(expected, [0.25, 0.25, 0.50])
    b.W[-1] = 0
    assert pixel_scale(b) == (0.5, 100.0)
    assert np.array_equal(sample(), expected)
    take = draw_epoch([0, 1, 2], np.random.default_rng(12), [0, 0, 1])
    assert np.array_equal(take, [2] * 3)
    b.splits["val"].append(1)
    with pytest.raises(ValueError, match="overlap"):
        pixel_scale(b)


def test_split_preserves_integrated_mass_centre_and_variance():
    scale = torch.tensor([[3.0, 1.0, 0.5]])
    field = [
        torch.zeros(1, 3),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        scale,
        torch.tensor([0.6]),
    ]
    x, q, s, o = bisect(field, torch.tensor([0]), torch.tensor([0]))
    torch.testing.assert_close(x.mean(0), field[0][0])
    torch.testing.assert_close((x.square() + s.square()).mean(0), scale[0].square())
    torch.testing.assert_close((o * s.prod(1)).sum(), scale.prod() * 0.6)
    torch.testing.assert_close(q, field[1].expand(2, 4))
    assert x[0, 0] < 0 < x[1, 0]


def test_footprint_contradiction_preserves_supported_filaments():
    axes = torch.tensor([[0.95, 0.02, 0.02], [0.95, 0.02, 0.60], [0.95, 0.02, 0.60]])
    gate, risk = footprint_support(
        axes, 0.3, torch.tensor([0.0, 0.0, 0.4]), torch.tensor([0.0, 0.0, 0.6])
    )
    torch.testing.assert_close(gate, torch.tensor([1.0, 1.0, 0.0]))
    limited = limit_scale(axes.log(), 0.3, risk).exp()
    torch.testing.assert_close(limited[0, 0], axes[0, 0])
    assert limited[2, 2] < limited[1, 2]
    assert limited[2, 1] > limited[1, 1]


def test_tangent_needs_two_constraints():
    line = torch.linspace(0.0, 1.0, 17)[None, :, None].expand(17, 17, 3)
    k = torch.tensor([[80.0, 0.0, 8.5], [0.0, 80.0, 8.5], [0.0, 0.0, 1.0]])
    r = torch.eye(4)
    a = line_constraints(line, r, k)[8, 8]
    b = line_constraints(line, r[[2, 1, 0, 3]], k)[8, 8]
    t, w = line_solution(torch.stack([a, a + b]), torch.tensor([1.0, 3.0]))
    assert w[0] < 1e-5 < w[1]
    torch.testing.assert_close(
        t[1].abs(), torch.tensor([0.0, 1.0, 0.0]), atol=1.0e-5, rtol=0.0
    )


def test_moments_exact_transpose(tmp_path):
    b = cloud(tmp_path)
    imgs = np.zeros((4, 16, 16, 3), np.uint8)
    imgs[0] = 255
    imgs[-1] = 255

    def raster(x, q, s, o, probe, *args, **kwargs):
        return (
            (0.7 * probe[0] + 0.15 * probe[2])[None, None, None].expand(1, 16, 16, -1),
        )

    data = moments(b, imgs, device="cpu", rasterize=raster, lines=True)
    np.testing.assert_allclose(data["rgb"][[0, 2]], 1 / 3, rtol=1.0e-5)
    np.testing.assert_allclose(data["variance"][[0, 2]], 2 / 9, rtol=1.0e-5)
    np.testing.assert_allclose(
        data["mass"], np.array([0.7, 0.0, 0.15, 0.0, 0.0, 0.0]) * 768, rtol=1.0e-5
    )
    assert data["geometry"] == fingerprint(b)
    assert data["views"].tolist() == [3, 0, 3, 0, 0, 0]
    b.splats["x"][0, 1] += 0.01
    assert data["geometry"] != fingerprint(b)


def test_cli_refine_cpu(tmp_path, monkeypatch):
    b = cloud(tmp_path)
    imgs = np.full((4, 16, 16, 3), 64, np.uint8)
    imgs[-1] = 255

    def raster(field, *args, res, **kwargs):
        return field[4].mean(0)[None, None].expand(res[1], res[0], -1) + field[5].mean()

    monkeypatch.setattr("gaussian_capture.refine._draw_freespace", raster)
    f = tmp_path / "rgb.npy"
    np.save(f, imgs)
    dest = tmp_path / "fine"
    assert (
        main(
            [
                "refine",
                str(b.root),
                str(f),
                "--out",
                str(dest),
                "--device",
                "cpu",
                "--epochs",
                "1",
                "--no-ply",
                "--view-ratio",
                "0.5",
                "--bg-rgb",
                "0",
                "0",
                "0",
            ]
        )
        == 0
    )
    refined = read_bundle(dest)
    assert refined.splits == b.splits
    assert (refined.splats["c"] < b.splats["c"]).all()
    assert np.count_nonzero(refined.splats["H"].any((1, 2))) == 3
    assert refined.manifest["metadata"]["refinements"][0]["geometry"] == fingerprint(b)
    with pytest.raises(ValueError, match="three"):
        refine_cloud(
            b, imgs, background=(0, 0, 0), epochs=2, error_budget=100, device="cpu"
        )


def test_filament_reciprocity_sign_and_finite_gradient():
    sin_i = torch.tensor([0.042, 0.89, -0.1], requires_grad=True)
    sin_o = torch.tensor([0.127, -0.1, 0.7])
    args = [torch.tensor(x) for x in [0.2, 0.17, 0.04, 0.15]]
    a = filament(sin_i, sin_o, *args)
    b = filament(sin_o, sin_i, *args)
    c = filament(-sin_i, -sin_o, *args)
    for r, s, t in zip(a, b, c, strict=True):
        assert (r >= 0).all()
        torch.testing.assert_close(
            r / (1 - sin_i.square()).sqrt(), s / (1 - sin_o.square()).sqrt()
        )
        torch.testing.assert_close(r, t)
    sum(a).sum().backward()
    assert torch.isfinite(sin_i.grad).all()


def test_gradient_growth_prunes_and_transfers_optimizer_state():
    from gaussian_capture.growth import _grow
    from gaussian_capture.losses import make_optimizer

    n = 10
    x = torch.zeros(n, 3)
    x[0, 1] = 0.5
    params = [
        x,
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, 4).clone(),
        torch.full((n, 3), -7.0),
        torch.zeros(n),
        torch.ones(n, 3),
    ]
    opt = make_optimizer([(p, 0.0001) for p in params])
    sum(p.sum() for p in params).backward()
    opt.step()
    scores = torch.stack([torch.arange(n), torch.ones(n)], 1)
    _grow(params, opt, scores, 12, lambda x: x[:, 1] > 100)
    assert len(params[0]) == 12
    assert (params[0][:, 1] < 0.1).all()
    for param, group in zip(params, opt.param_groups, strict=True):
        assert group["params"][0] is param
        moment = opt.state[param]["exp_avg"]
        assert (moment[:-3] != 0).all()
        assert (moment[-3:] == 0).all()


def test_subpixel_tracks_exclude_reserved_images():
    from gaussian_capture.tracks import calibrated_tracks

    rng = np.random.default_rng(112)
    rgb = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    frames = np.stack([np.roll(rgb, i, axis=1) for i in range(4)])
    w = np.repeat(np.eye(4)[None], 4, axis=0)
    w[:, 0, 3] = np.arange(4.0)
    w[:, 2, 3] = 100.0
    k = np.repeat(np.diag([100.0, 100.0, 1.0])[None], 4, axis=0)
    k[:, :2, 2] = 32.0
    x, y = np.mgrid[-29:29:2, -29:29:2]
    xyz = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    q = calibrated_tracks(frames, w, k, xyz, [0, 1, 2], neighbors=2)
    assert set(q["obs_view"]) == {0, 1, 2}
    uv = q["obs_xy"].copy()
    uv[:, 0] -= q["obs_view"]
    expected = q["points_3d"][q["obs_point"], :2] + 32.0
    assert np.median(np.linalg.norm(uv - expected, axis=1)) < 0.1
