# SPDX-License-Identifier: MIT
import pytest
import torch

from gaussian_capture.geometry import quat_to_rotmat
from gaussian_capture.relight.deep_transport import (
    conserving_draw,
    footprint_fraction,
    optical_transmission,
)
from gaussian_capture.relight.occlusion import Projection, transmission


def projection():
    return Projection(
        torch.zeros(3, dtype=torch.float64),
        torch.eye(3, dtype=torch.float64),
        8,
        2.0,
        None,
    )


def test_exact_conservative_covariance():
    g = torch.Generator().manual_seed(130)
    n = 63
    x = torch.randn(n, 3, generator=g, dtype=torch.float64)
    q = torch.randn(n, 4, generator=g, dtype=x.dtype)
    s = torch.rand(n, 3, generator=g, dtype=x.dtype) * 0.15 + 0.002
    w = torch.eye(4, dtype=x.dtype)
    w[2, 3] = 8.0
    k = torch.diag(x.new_tensor([148.0, 163.0, 1.0]))
    factor = footprint_fraction(x, q, s, w, k)
    y = x + w[:3, 3]
    projection = torch.eye(3, dtype=x.dtype).expand(n, -1, -1)[:, :2].clone()
    projection[:, :, 2] = -y[:, :2] / y[:, 2:]
    jac = (k[:2, :2] @ projection) / y[:, 2:, None]
    local = (
        quat_to_rotmat(q)
        @ torch.diag_embed(s.square())
        @ quat_to_rotmat(q).transpose(1, 2)
    )
    cov = jac @ local @ jac.transpose(1, 2)
    before = torch.linalg.det(cov).sqrt()
    after = torch.linalg.det(cov + 0.09 * torch.eye(2, dtype=x.dtype)).sqrt()
    torch.testing.assert_close(before, factor * after)
    assert ((factor > 0.0) & (factor <= 1.0)).all()


def test_no_mutation_or_artificial_gain():
    x = torch.tensor([[0.25, 0.12, 0.7]])
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    s = 0.07 * torch.ones_like(x)
    opacity = torch.tensor([0.77])
    material = torch.tensor([[0.1, 0.9]])
    w = torch.eye(4)
    k = torch.eye(3)

    def draw(*args):
        return args

    result = conserving_draw(draw)(x, q, s, opacity, material, w, k, 32)
    assert result[3].item() < opacity.item() and result[4] is material
    torch.testing.assert_close(opacity, torch.tensor([0.77]))
    torch.testing.assert_close(
        footprint_fraction(x, q, s, w, k, variance=0.0), torch.ones(1)
    )
    with pytest.raises(ValueError):
        footprint_fraction(x, q, s, w, k, variance=-0.09)


def test_beer_lambert_before_spatial_averaging():
    p = projection()
    center = p.origin[None]
    texture = torch.ones((8, 8, 5), dtype=center.dtype)
    # z=0 projects to plane 2 with five planes. Use six for a half step.
    texture = texture.new_ones((8, 8, 6))
    texture[:, :4, 3:] = 0.04
    texture[:, 4:, 3:] = 0.64
    v = optical_transmission(p, texture, center, floor=1.0e-12)
    torch.testing.assert_close(v, torch.tensor([0.50], dtype=center.dtype))
    assert transmission(p, texture, center).item() > 0.66
    # If the two rays are constant in depth, coverage must stay arithmetic.
    texture[:, :4, :] = 0.0
    texture[:, 4:, :] = 1.0
    torch.testing.assert_close(optical_transmission(p, texture, center), v)


def test_opaque_transparent_border_and_monotonicity():
    p = projection()
    z = torch.linspace(-5.0, 5.0, 124, dtype=p.origin.dtype)
    xyz = torch.stack([z * 0.0 + 2.0, z * 0.0 + 5.0, z], 1)
    T = torch.tensor([1.0, 0.9, 0.3, 0.001, 0.0, 0.0], dtype=z.dtype).repeat(8, 8, 1)
    value = optical_transmission(p, T, xyz)
    assert value[0] == 1.0 and value[-1] == 0.0
    assert (value[1:] <= value[:-1] + 1.0e-12).all()
    torch.testing.assert_close(
        optical_transmission(p, torch.ones_like(T), xyz), torch.ones_like(z)
    )
    torch.testing.assert_close(
        optical_transmission(p, torch.zeros_like(T), xyz), torch.zeros_like(z)
    )
    with pytest.raises(ValueError):
        optical_transmission(p, T, xyz, floor=0.0)


@pytest.mark.parametrize("distance", [None, 10.0])
def test_medium_option_is_confined_to_uncertain_light_paths(distance):
    from gaussian_capture.relight.occlusion import Medium, Scene

    v = torch.tensor([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    a = Scene(torch.zeros(3), 3.0, v, torch.tensor([[0, 1, 2]]))
    a.medium = Medium(
        torch.tensor([[0.0, 0.0, -1.0]]),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        0.02 * torch.ones(1, 3),
        torch.tensor([0.75]),
    )
    point = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -0.50]])
    record = []

    def draw(x, q, s, o, y, w, k, n):
        record.append(o.item())
        return ((o @ y).expand(n, n, -1),)

    def query(variance):
        a.medium.pixel_variance = variance
        return a.cast(
            torch.tensor([0.0, 0.0, -1.0]),
            point,
            torch.zeros_like(point),
            draw,
            size=32,
            slices=25,
            distance=distance,
        )

    legacy, old, depth = query(None)
    corrected, new, same = query(0.09)
    assert record[0] == 0.75 and 0.0 < record[1] < 0.75
    torch.testing.assert_close(a.medium.o, torch.tensor([0.75]))
    torch.testing.assert_close(legacy[0], corrected[0])
    assert corrected[0] == 0.0
    assert corrected[1] > legacy[1]
    assert (new > old).all()
    torch.testing.assert_close(depth, same)


def test_view_independent_monotonic_attenuation():
    p = projection()
    gen = torch.Generator().manual_seed(7021)
    clear = torch.rand(8, 8, 15, generator=gen, dtype=torch.float64).cumprod(2)
    dark = clear * torch.rand(8, 8, 15, generator=gen, dtype=clear.dtype).cumprod(2)
    x = torch.rand(161, 3, generator=gen, dtype=clear.dtype) * 4.0 - 2.0
    a = optical_transmission(p, clear, x)
    b = optical_transmission(p, dark, x)
    assert (b <= a + 1.0e-12).all() and (b >= 0.0).all()


def test_pinhole_scale_together_is_invariant():
    p = projection()
    _, view, K = p.camera()
    q = torch.tensor([[0.2, 0.25, 0.61, 0.72]], dtype=view.dtype)
    x = torch.tensor([[0.35, 0.12, 0.81]], dtype=view.dtype)
    s = torch.tensor([[0.22, 0.11, 0.02]], dtype=view.dtype)
    original = footprint_fraction(x, q, s, view, K)
    scaled = view.clone()
    scaled[:3, 3] *= 0.17
    actual = footprint_fraction(x * 0.17, q, s * 0.17, scaled, K)
    torch.testing.assert_close(original, actual)
