# SPDX-License-Identifier: MIT
"""Synthetic finite and directional emitters. All positions in scene units."""

import math
from pathlib import Path

import pytest
import torch

from gaussian_capture.relight.emitter import DiskVisibility
from gaussian_capture.relight.occlusion import Projection, Scene


def plate(distance=None, dtype=torch.float32):
    v = torch.tensor([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=dtype)
    f = torch.tensor([[0, 1, 2], [0, 3, 2], [0, 1, 0]])
    view = Projection(v.new_zeros(3), torch.eye(3, dtype=dtype), 8, 2.0, distance)
    return view, v, f


@pytest.mark.parametrize("distance", [None, 4.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_winding_misses_backface_relative_depth(distance, dtype):
    p, v, f = plate(distance, dtype)
    x = v.new_tensor(
        [
            [0.0, 0.0, 0.5],
            [-0.3, 0.2, 0.8],
            [1.45, 0.2, 0.25],
            [0.0, 0.0, -0.25],
            [0.0, 0.0, 0.0],
        ]
    )
    base = DiskVisibility(1)
    cover, depth = base.coverage(p, v, f, x)
    torch.testing.assert_close(cover, v.new_tensor([1.0, 1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(depth, v.new_tensor([0.5, 0.8, 0.0, 0.0, 0.0]))
    # The nearest blocker to the source is the one with *larger*
    # separation from the receiver. Coplanar duplicates do not count twice.
    v2 = torch.cat([v, v + v.new_tensor([0.0, 0.0, -0.4])])
    f2 = torch.cat([f, f + 4, f])
    m, d = base.coverage(p, v2, f2, x[:2])
    torch.testing.assert_close(m, cover[:2])
    torch.testing.assert_close(d, depth[:2] + 0.4)


def test_penumbra_and_tangent_averages_are_reproducible():
    p, v, f = plate()
    # Right boundary of the plane, disk straddles the boundary exactly.
    x = v.new_tensor([[1.0, 0.0, 0.8], [0.1, 0.0, 0.8], [1.8, 0.0, 0.8]])
    expected = x.new_tensor([0.5, 1.0, 0.0])
    a = DiskVisibility()
    state = torch.get_rng_state()
    mass, gap = a.coverage(p, v, f, x, 0.04)
    assert torch.equal(state, torch.get_rng_state())
    torch.testing.assert_close(mass, expected)
    torch.testing.assert_close(gap, expected * 0.8)
    tangents = x.new_tensor([[[0.09, 0.0, 0.0], [0.0, 0.1, 0.0]]]).repeat(3, 1, 1)
    b = DiskVisibility(32, tangents)
    for spread in (0.0, 0.04):
        m, d = b.coverage(p, v, f, x, spread)
        torch.testing.assert_close(m, expected)
        torch.testing.assert_close(d, expected * 0.8)
        assert torch.equal(m, b.coverage(p, v, f, x, spread)[0])


def test_scale_and_perspective():
    p, v, f = plate(4.0)
    x = v.new_tensor([[1.13, 0.0, 0.8]])
    # At z=0 the finite line hits x=1.13/(1+.8/4), while the
    # corresponding parallel ray misses.
    a = DiskVisibility(8)
    assert a.coverage(p, v, f, x)[0].item() == 1.0
    assert a.coverage(plate()[0], v, f, x)[0].item() == 0.0
    for scale in (1e-4, 1e4):
        u = Projection(p.origin, p.frame, 16, scale * p.radius, scale * p.distance)
        m, d = a.coverage(u, v * scale, f, x * scale, 0.02)
        assert m.item() == 1.0
        assert d.item() / scale == pytest.approx(0.8)


def test_scene_and_lift():
    p, v, f = plate()
    x = v.new_tensor([[0.1, 0.1, 0.1], [0.4, 0.2, 0.8]])
    n = v.new_tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    z = Scene(p.origin, p.radius, v, f)
    # No medium, so this does not need a splat rasterizer.
    lit, veil, gap = z.cast(n[0], x, n, None, lift=0.2, solid=DiskVisibility(), size=16)
    torch.testing.assert_close(lit, x.new_tensor([1.0, 0.0]))
    torch.testing.assert_close(veil, torch.ones_like(veil))
    torch.testing.assert_close(gap, x.new_tensor([0.0, 0.8]))


@pytest.mark.parametrize("m", [True, 0, -1, 3, 1010, 2.0])
def test_ray_count(m):
    with pytest.raises(ValueError):
        DiskVisibility(m)


def test_malformed_input():
    p, v, f = plate(4.0)
    x = v[:1].clone()
    for a in (f - 1, f + len(v), f.float(), f[:, :2]):
        with pytest.raises(ValueError):
            DiskVisibility().coverage(p, v, a, x)
    with pytest.raises(ValueError):
        DiskVisibility(tangents=x).coverage(p, v, f, x)
    with pytest.raises(ValueError):
        DiskVisibility().coverage(p, v, f, x, math.nan)
    with pytest.raises(ValueError):
        DiskVisibility().coverage(p, v, f, x - 5.0)
    with pytest.raises(ValueError):
        DiskVisibility().coverage(p, v * math.nan, f, x)
    with pytest.raises(ValueError):
        DiskVisibility(backend="cuda").coverage(p, v, f, x)
    assert DiskVisibility().coverage(p, v, f[:0], x)[0].item() == 0.0
    assert DiskVisibility().coverage(p, v, f, x[:0])[0].numel() == 0
    assert (
        Path(__file__).parents[1] / "gaussian_capture" / "relight" / "emitter.cu"
    ).is_file()
