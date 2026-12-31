"""Visible-layer fusion tests using synthetic cameras and known occlusion."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_capture.splat_surface import (
    depth_features,
    depth_layer,
    measure,
    training_views,
)


def test_trimmed_moment_keeps_subvoxel_depth_and_excludes_a_back_layer():
    z = torch.tensor([10.25, 84.25])
    f = depth_features(z, torch.ones(2, 3), 10, 1, 80)
    area = torch.ones(15, 15)
    area[:3] = 0.55
    sample = 0.95 * f[0] + 0.05 * f[1]
    mixed = area[..., None] * sample
    mixed[-3:] = 0.5 * f[0] + 0.5 * f[1]
    depth, weight, color = depth_layer(mixed, area, 10, 1, 0.8)
    assert depth[7, 7].item() == pytest.approx(10.25)
    assert (z @ torch.tensor([0.95, 0.05])).item() > 13
    assert weight[7, 7] > 0.85
    assert not weight[:3].any() and not weight[-3:].any()
    torch.testing.assert_close(color, torch.ones_like(color))


def test_fuse_uses_rendered_layer_and_never_queries_reserved_cameras():
    w = np.repeat(np.eye(4)[None], 6, 0)
    w[:, 2, 3] = 40
    w[1, 2, 3] = 999
    k = np.array([[40, 0, 16], [0, 40, 16], [0, 0, 1]])
    x = np.array([[-6, -6, -3], [6, 6, 3], [0, 0, 0.25]])
    b = SimpleNamespace(
        num_views=6,
        splits={"train": [0, 2, 3, 4, 5], "val": [1]},
        W=w,
        K=np.repeat(k[None], 6, 0),
        resolution=(32, 32),
        splats={
            "x": x,
            "q": np.tile([1, 0, 0, 0], (3, 1)),
            "o": np.ones(3),
            "s": np.ones_like(x),
            "c": np.ones_like(x) * 0.33,
        },
    )
    queried = []

    def raster(x, q, s, o, features, camera, lens, *args, **kwargs):
        queried.append(float(camera[0, 2, 3]))
        alpha = torch.zeros(1, 32, 32, 1)
        alpha[:, 3:-3, 3:-3] = 1
        return features[2] * alpha, alpha, {}

    for true_depth in (0.25, 1.75):
        x[2, 2] = true_depth
        surface = measure(b, device="cpu", rasterize=raster, maximum=4)
        strong = (surface.views > 2) & (np.abs(surface.position[:, :2]).max(1) < 4)
        assert strong.sum() > 10
        np.testing.assert_allclose(surface.position[strong, 2], true_depth, atol=1e-4)
        np.testing.assert_allclose(surface.normal[strong, 2], -1, atol=1e-4)
    assert queried == [40.0] * 8
    with pytest.raises(ValueError, match="three"):
        training_views(b, 2)
    b.splits["train"].append(1)
    with pytest.raises(ValueError, match="overlap"):
        training_views(b, 5)


def test_outline_reports_tangent_lines_without_floating_specks_or_border():
    from gaussian_capture.splat_surface import outline_lines

    mask = np.zeros((24, 40), bool)
    mask[3:21, 5:36] = True
    mask[1, 2] = True
    lines = outline_lines(mask, 4)
    np.testing.assert_allclose(lines[:, 2], [-36, -21, 5, 3], atol=1e-6)
    mask[:4, 5:36] = True
    np.testing.assert_array_equal(outline_lines(mask, 4)[3], 0)
