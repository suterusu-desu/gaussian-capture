# SPDX-License-Identifier: MIT
"""Only visibly contradictory, repeated backing deposits may be retired."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gaussian_capture import (
    SplatBundle,
    clean_fringe,
    read_bundle,
    read_ply,
    render_observation,
    write_bundle,
)
from gaussian_capture._observations import Observer
from gaussian_capture.cli import main
from gaussian_capture.contributions import PinholeTrace


def _scene():
    yaw = np.asarray([-43, -38, -31, -2, 2, 31, 38, 43, 0])
    w = np.repeat(np.eye(4)[None], len(yaw), axis=0)
    w[:, :3, :3] = Rotation.from_euler("y", yaw[:, None], degrees=True).as_matrix()
    w[:, 2, 3] = 100
    k = np.tile([[100, 0, 48], [0, 100, 32], [0, 0, 1]], (len(yaw), 1, 1))
    splats = {
        # Site 0 is a ghost. Site 3 is a real pale fibre over a second panel
        # at the same depth, with identical colour and virtually equal exposure.
        "x": np.array(
            [[0, 0, -30], [0, 0, 0], [0, 14, -30], [0, -14, -30], [0, -14, 0]], float
        ),
        "q": np.tile([1, 0, 0, 0], (5, 1)),
        "s": np.array(
            [[0.6, 3, 0.2], [4, 5, 0.5], [0.6, 2, 0.2], [0.6, 2, 0.2], [4, 5, 0.5]]
        ),
        "c": np.array(
            [
                [0.8, 0.8, 0.8],
                [0.06, 0.045, 0.02],
                [0.05, 0.03, 0.02],
                [0.8, 0.8, 0.8],
                [0.07, 0.06, 0.05],
            ]
        ),
        "o": np.array([0.4, 0.97, 0.5, 0.4, 0.95]),
        "H": np.zeros((5, 15, 3)),
        "extra": np.arange(15).reshape(5, 3),
    }
    return SplatBundle(
        Path(), {}, w, k, (96, 64), splats, splits={"train": list(range(8)), "val": [8]}
    )


def _photographs(b, offset):
    view = Observer(
        replace(b, splats={name: v[offset:] for name, v in b.splats.items()})
    )
    return np.stack(
        [
            np.clip(255 * view(a, c, b.resolution).rgb + 0.5, 0, 255).astype("u1")
            for a, c in zip(b.W, b.K, strict=True)
        ]
    )


def test_fringe_removal_checks_occluded_residuals_and_keeps_true_bright_detail():
    b = _scene()
    frames = _photographs(b, 1)
    frames[8] = 0
    cloud = clean_fringe(b, frames)
    np.testing.assert_array_equal(cloud["source_index"], [1, 2, 3, 4])
    np.testing.assert_array_equal(cloud["fringe_views"], 8)
    assert cloud["fringe_fraction"][2] > 0.65
    for name, x in b.splats.items():
        np.testing.assert_array_equal(cloud[name], x[1:])
    # Inserting a real strand in the observations protects the same geometry.
    intact = clean_fringe(b, _photographs(b, 0))
    assert len(intact["x"]) == 5
    protected = clean_fringe(b, frames, mattes=np.full(frames.shape[:3], 255, "u1"))
    assert len(protected["x"]) == 5


def test_fringe_needs_evidence_at_separated_angles_and_consistent_shapes():
    b = _scene()
    frames = _photographs(b, 1)
    single = replace(b, W=np.repeat(b.W[0:1], b.num_views, axis=0))
    assert len(clean_fringe(single, frames)["x"]) == 5
    with pytest.raises(ValueError, match="three training"):
        clean_fringe(replace(b, splits={"train": [1, 2]}), frames)
    with pytest.raises(ValueError, match="mattes"):
        clean_fringe(b, frames, mattes=frames)
    with pytest.raises(ValueError, match="plate"):
        clean_fringe(b, frames, background=[1, 0, 0])
    with pytest.raises(ValueError, match="original volume"):
        clean_fringe(
            replace(b, splats={**b.splats, "source_index": np.arange(5)}), frames
        )


def test_cleaned_cli_npz_and_ply_describe_same_volume(tmp_path):
    b = _scene()
    raw = write_bundle(
        tmp_path / "raw",
        W=b.W,
        K=b.K,
        resolution=b.resolution,
        splats=b.splats,
        splits=b.splits,
        export_ply=False,
    )
    p = tmp_path / "photo.npy"
    np.save(p, _photographs(b, 1))
    out = tmp_path / "result"
    assert (
        main(
            ["align", str(raw), "--images", str(p), "--clean-fringe", "--out", str(out)]
        )
        == 0
    )
    clean = read_bundle(out)
    assert clean.num_splats == 4
    assert read_bundle(raw).num_splats == 5
    assert clean.sh_degree == 3
    xyz = read_ply(clean.ply_path)["POSITION"]
    np.testing.assert_allclose(
        xyz, clean.splats["x"] * [0.001, -0.001, -0.001], atol=1e-8
    )


def test_cpu_observation_matches_independent_pixel_trace_and_log_opacity_gradient():
    b = _scene()
    c = b.splats
    c["H"][:] = np.random.default_rng(42).normal(0, 0.035, c["H"].shape)
    c["q"] = np.random.default_rng(71).normal(size=(b.num_splats, 4))
    w, k = b.W[3], b.K[3]
    rng = np.random.default_rng(8)
    sample = rng.normal(size=(64, 96, 3)).astype("f")
    target = rng.random((64, 96, 3)).astype("f")
    shot = Observer(b)(w, k, b.resolution, probes=sample, target=target)
    trace = PinholeTrace(*(c[key] for key in "xqso"), w, k, eps2d=0.18)
    for x, y in [(48, 32), (50, 34), (42, 26), (0, 0), (47, 18)]:
        pixel = trace.pixel(x, y)
        np.testing.assert_allclose(shot.alpha[y, x], pixel.opacity, atol=2e-6)
        np.testing.assert_allclose(
            shot.rgb[y, x], pixel.composite_sh(c["c"], c["H"], 0.8), atol=2e-6
        )
        if pixel.opacity:
            depths = c["x"] @ w[2, :3] + w[2, 3]
            np.testing.assert_allclose(
                shot.depth[y, x], pixel.composite(depths) / pixel.opacity, rtol=2e-5
            )
    np.testing.assert_allclose(
        shot.votes.sum(0), (sample * shot.alpha[..., None]).sum((0, 1)), atol=2e-5
    )

    # Vary log opacity far from clipping and compare only where the active
    # set is identical. Single-splat colour is affine in its own opacity.
    def check(delta):
        opa = c["o"].copy()
        opa[0] *= np.exp(delta)
        alt = replace(b, splats={**c, "o": opa})
        return Observer(alt)(w, k, b.resolution).rgb.astype(float)

    lo, hi = check(-0.0005), check(0.0005)
    slope = ((hi - lo) * (shot.rgb - target)).sum() / 0.001
    assert shot.opacity_gradient[0] == pytest.approx(slope, rel=0.01, abs=0.001)


def test_projected_opacity_compensation_and_depth_units():
    b = _scene()
    w = np.eye(4)
    w[2, 3] = 100
    k = np.array([[100, 0, 6.5], [0, 100, 3.5], [0, 0, 1]])
    site = {key: value[:1].copy() for key, value in b.splats.items()}
    site["x"][:] = 0
    site["s"][:] = [1, 2, 3]
    cloud = replace(b, splats=site)
    classic = render_observation(cloud, w, k, (13, 7), eps2d=0.5)
    aa = render_observation(cloud, w, k, (13, 7), eps2d=0.5, antialiased=True)
    assert classic.alpha[3, 6] == pytest.approx(0.4)
    assert aa.alpha[3, 6] == pytest.approx(0.4 * np.sqrt(4 / (1.5 * 4.5)))
    assert aa.depth[3, 6] == pytest.approx(100)
    np.testing.assert_allclose(aa.rgb[3, 6], aa.alpha[3, 6] * site["c"][0], atol=1.0e-6)
    w[2, 3] = -100
    empty = render_observation(cloud, w, k, (13, 7), background=0.72)
    assert np.max(empty.alpha) == np.max(empty.depth) == 0
    np.testing.assert_allclose(empty.rgb, 0.72)


def test_rasterizer_integration_contract_using_cpu_autograd():
    """Exercise stock RGB+ED call layout and both derivatives without a GPU."""
    import torch

    b = _scene()
    observe = Observer(b, antialiased=True)
    observe.gpu = {
        key: torch.as_tensor(b.splats[key], dtype=torch.float32) for key in "xqsoc"
    }

    def one_ray(x, q, s, opacity, rgb, w, k, width, height, **options):
        assert options["render_mode"] == "RGB+ED"
        assert options["rasterize_mode"] == "antialiased"
        assert w.shape == (1, 4, 4) and k.shape == (1, 3, 3)
        assert (width, height) == (1, 1)
        alpha = opacity[0].reshape(1, 1, 1, 1)
        out = torch.cat((opacity[0] * rgb[0], x[0, 2:3] + w[0, 2, 3]))
        return out[None, None, None], alpha, {}

    observe.raster = one_ray
    image, alpha, _, votes, grad = observe._cuda(
        b.W[0], b.K[0], (1, 1), np.ones((1, 1, 5)), np.asarray(0.1), np.zeros((1, 1, 3))
    )
    assert image.shape == (1, 1, 4)
    assert image[0, 0, 3] == pytest.approx(70)
    assert alpha[0, 0] == pytest.approx(0.4)
    np.testing.assert_allclose(votes[0], 0.4)
    assert not votes[1:].any()
    # d(0.5 * sum(C^2))/d(log opacity) for C = a*0.8 + (1-a)*0.1
    assert grad[0] == pytest.approx(3 * 0.38 * 0.4 * 0.7)
