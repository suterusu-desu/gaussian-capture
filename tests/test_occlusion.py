# SPDX-License-Identifier: MIT
import pytest
import torch

from gaussian_capture.relight.light import Lamp
from gaussian_capture.relight.occlusion import (
    Medium,
    Projection,
    Scene,
    basis,
    coverage,
    deep_map,
    depth_map,
    transmission,
)


def square():
    v = torch.tensor(
        [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]]
    )
    f = torch.tensor([[0, 1, 2], [0, 3, 2], [0, 2, 0]])
    return Scene(torch.zeros(3), 4.0, v, f)


def test_continuous_frame_for_moving_light():
    r = torch.linspace(-1.0, 1.0, 91)
    f = torch.stack([basis(t) for t in torch.stack([r.sin(), r * 0.1, r.cos()], 1)])
    torch.testing.assert_close(f @ f.mT, torch.eye(3).expand_as(f))
    torch.testing.assert_close(f.det(), torch.ones(len(f)))
    assert f.diff(dim=0).abs().max() < 0.03


@pytest.mark.parametrize("distance", [None, 7.1, 1.0e5])
def test_depth_interpolation_and_slope(distance):
    a = square()
    a.vertices[:, 2] = a.vertices[:, 0] * 1.1
    p = Projection(a.center, torch.eye(3), 64, a.radius, distance)
    tex = depth_map(p, a.vertices, a.faces)
    assert not torch.isnan(tex).any()
    x = (torch.arange(p.size) - 0.5 * (p.size - 1)) * p.pixel
    expected = x * 1.1 / (1.0 - x * 1.1 / (distance or torch.inf))
    torch.testing.assert_close(
        tex[32, 24:40], expected[24:40], atol=1.0e-5, rtol=1.0e-5
    )
    u = torch.linspace(-0.6, 0.6, 85)
    v = torch.stack([u, u * 0.25, u * 1.1], 1)
    n = torch.tensor([1.1, 0.0, -1.0]).expand_as(v)
    z, _ = coverage(p, tex, v, n, bias=p.pixel * 0.4)
    assert z.max() == 0
    t, _ = coverage(p, tex, v + torch.tensor([0.0, 0.0, 0.31]), n, bias=p.pixel * 0.4)
    assert t.min() == 1
    scale, w, k = p.camera()
    q = ((v - a.center) * scale) @ w[:3, :3].T + w[:3, 3]
    uv = q @ k.T
    torch.testing.assert_close(
        uv[:, :2] / uv[:, 2:] - 0.5, p.project(v)[0], atol=0.025, rtol=0.0001
    )


def test_tent_visibility_and_two_sided_penumbra():
    a = square()
    w = torch.linspace(1.4, 2.6, 121)
    v = torch.stack([w, torch.zeros_like(w), torch.full_like(w, 1.8)], 1)
    n = torch.tensor([0.0, 0.0, -1.0]).expand_as(v)

    def occ(r):
        return a.cast(n[0], v, n, None, size=128, samples=24, spread=r)[0]

    hard, penumbra = occ(0.0), occ(0.22)
    assert hard[0] == 0 and hard[-1] == 1
    assert hard.diff().min() >= -1.0e-6
    assert (penumbra > 0).sum() > (hard > 0).sum()
    assert (penumbra < 1).sum() > (hard < 1).sum()
    assert penumbra.diff().abs().max() < hard.diff().abs().max()


def test_deep_transmittance_uses_weighted_prefix_and_empty_plane():
    p = Projection(torch.zeros(3), torch.eye(3), 5, 2.0, None)
    m = Medium(
        torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]),
        None,
        torch.ones(2, 3),
        torch.tensor([0.3, 0.4]),
    )

    def draw(x, q, s, o, features, w, k, n):
        torch.testing.assert_close(s[:, 0], x[:, 2].abs())
        weights = torch.tensor([0.3, 0.28])
        return (weights @ features).expand(n, n, -1), None

    z = deep_map(p, m, draw, slices=5)
    xyz = torch.zeros(5, 3)
    xyz[:, 2] = torch.arange(5) - 2
    result = transmission(p, z, xyz)
    torch.testing.assert_close(result, torch.tensor([1.0, 0.85, 0.7, 0.56, 0.42]))
    assert torch.equal(transmission(p, z, xyz, 1.0)[1:], result[:-1])


def test_linear_visibility_and_distance_falloff():
    a = square()
    pos = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [3.0, 0.0, 0.0]])
    n = torch.tensor([0.0, 0.0, -1.0]).expand_as(pos)

    def render(c, d=None, k=1):
        return a.rays(Lamp((0, 0, -1), (c, c, c), 0.07, d, k), pos, n, None, size=32)

    dark = render(0.0, k=5)
    v = render(4.0, k=5)
    assert not dark.power.any()
    torch.testing.assert_close(v.shade, dark.shade)
    torch.testing.assert_close(
        v.shade, torch.tensor([[1.0], [0.0], [1.0]]).expand(3, 5)
    )
    torch.testing.assert_close(v.power.sum(1), torch.full((1, 3), 4.0))
    point = render(1.0, 10.0)
    torch.testing.assert_close(
        point.power[:, 0, 0], 100.0 / torch.tensor([81.0, 121.0, 109.0])
    )
    with pytest.raises(ValueError):
        render(3.0, 1.0)
    with pytest.raises(ValueError):
        render(-1.0)
    with pytest.raises(ValueError):
        render(1.0, k=0)
