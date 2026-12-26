# SPDX-License-Identifier: MIT
from types import SimpleNamespace

import torch

from gaussian_capture.relight.fiber_profile import (
    balanced_kernel,
    band_light,
    illumination,
    occupancy,
    projection,
)
from gaussian_capture.relight.filament import filament


def test_reciprocal_positive():
    u = torch.linspace(-0.997, 0.997, 97, dtype=torch.float64)[:, None]
    v = torch.linspace(-0.983, 0.983, 77, dtype=torch.float64)[None, :]
    ci = (1.0 - u.square()).sqrt()
    co = (1.0 - v.square()).sqrt()
    l = u * v + 0.35 * ci * co
    for radius in [0.0001, 0.15, 0.72]:
        s, f, spread = [u.new_tensor(x) for x in (0.049, 0.073, radius)]
        basis = balanced_kernel(u, v, l, s, f, spread)
        opposite = balanced_kernel(v, u, l, s, f, spread)
        reversed_sign = balanced_kernel(-u, -v, l, s, f, spread)
        for i, item in enumerate(basis):
            assert item.min() >= 0.0
            torch.testing.assert_close(item / ci, opposite[i] / co)
            torch.testing.assert_close(item, reversed_sign[(0, 1, 3, 2, 4)[i]])
        g, sym, _pos, _neg, body = basis
        r, b = filament(u, v, l, s, f, spread)
        torch.testing.assert_close(g + f * sym, r)
        torch.testing.assert_close((1.0 - f).square() * body, b)


def test_white_furnace_for_both_tilt_signs():
    # Sphere measure du dphi. Divide out projected incident area and
    # integrate with the projected outgoing area of a cylinder. White
    # pigment maximizes the body term, pure tilt maximizes the asymmetry.
    dtype = torch.float64
    u = torch.tensor([-0.99, -0.72, -0.29, 0.0, 0.29, 0.72, 0.99], dtype=dtype)[
        :, None, None
    ]
    v = ((torch.arange(256, dtype=dtype) + 0.5) / 128 - 1)[None, :, None]
    phi = (torch.arange(32, dtype=dtype) + 0.5) * (2 * torch.pi / 32)
    ci, co = (1.0 - u.square()).sqrt(), (1.0 - v.square()).sqrt()
    vl = u * v + ci * co * phi.cos()
    for roughness, spread in [(0.195, 0.0), (0.37, 0.6)]:
        for reflectance in [0.0003, 0.097]:
            f = u.new_tensor(reflectance)
            g, a, b, c, body = balanced_kernel(
                u, v, vl, u.new_tensor(roughness**2), f, u.new_tensor(spread)
            )
            for lobe in (a, b, c):
                response = g + f * lobe + (1 - f).square() * body
                energy = (response * co / ci).mean((1, 2)) * (4 * torch.pi)
                assert energy.min() > 0.0 and energy.max() < 1.0


def test_moment_bound():
    # Distribution of angular kernels at fixed projected cosines.
    tilt = torch.tensor(0.06, dtype=torch.float64)
    stdev = 0.045
    r = torch.linspace(-1.0, 1.0, 4001, dtype=tilt.dtype)

    def cone(mu, s2):
        d = torch.exp(-0.5 * (r - mu).square() / s2)
        return d / d.sum()

    symmetric = 0.5 * (cone(tilt, stdev**2) + cone(-tilt, stdev**2))
    v0 = stdev**2 + tilt**2
    directed = cone(tilt, v0)
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        m = torch.lerp(symmetric, directed, p)
        center = torch.sum(m * r)
        var = torch.sum(m * (r - center) ** 2)
        torch.testing.assert_close(center, p * tilt)
        torch.testing.assert_close(var, v0 + p * (1.0 - p) * tilt**2)
        assert var >= v0 - 1.0e-10


def test_partition_3d_material():
    rot = torch.eye(4, dtype=torch.float64)
    matrix = rot.new_tensor([[1.0, 0.02, 0.18], [0.02, 0.75, 0.14], [0.21, 0.12, 0.81]])
    n = rot.new_tensor([0.5, -0.5, 2.0**-0.5])
    depth = rot.new_tensor([80.0])
    k = rot.new_tensor([[316.0, 0.0, 8.0], [0.0, 345.0, 4.0], [0.0, 0.0, 1.0]])
    xy = rot.new_tensor([[11.0, 2.0]])
    J = (k[:2] - xy.T @ k[2:]) @ matrix / depth[0]
    C = J @ J.T + 0.09 * torch.eye(2, dtype=rot.dtype)
    Q = C.inverse()
    a, b, c = Q[0, 0], Q[1, 0], Q[1, 1]
    width = rot.new_tensor([0.07])
    p, inv = projection(
        (matrix @ n)[None], rot, depth, k, xy, rot.new_tensor([[a, b, c]]), width
    )
    z = J @ n
    torch.testing.assert_close(p[0], torch.linalg.solve(C, z))
    torch.testing.assert_close(inv, (1.0 - (p[0] @ z) + width.square()).rsqrt())
    where = rot.new_tensor([[-0.2, -0.3], [1.0, -0.2], [-0.33, -0.4]])
    mu = where @ p[0]
    occ = occupancy(mu, inv.expand(3))
    assert torch.all(occ >= 0.0)
    torch.testing.assert_close(occ.sum(1), rot.new_ones(3))
    torch.testing.assert_close(occ.flip(1), occupancy(-mu, inv.expand(3)))


def test_linear_light_and_population_sign():
    generator = torch.Generator().manual_seed(91352)

    def points(*s):
        return torch.rand(*s, generator=generator)

    def unit(*s):
        return torch.nn.functional.normalize(points(*s) - 0.5, dim=-1)

    f = torch.full((8,), 0.048)
    material = torch.linspace(0.01, 0.08, 9).expand(8, -1)
    signed = (2 * points(8, 9) - 1.0) * material
    axis = unit(8, 3)
    view = unit(8, 3)
    direction = unit(1, 4, 3)
    tint = points(8, 3)
    reach = points(8, 4)
    a, b = points(1, 4, 3), points(1, 4, 3)

    def render(power, flip=1.0, factor=1.0):
        rays = SimpleNamespace(
            toward=direction, power=power, spread=torch.linspace(0.01, 0.2, 4)
        )
        basis = illumination(
            axis * flip, view, torch.full_like(f, 0.2), f, tint, rays, reach * factor
        )
        return band_light(basis, material, signed * flip)

    assert render(a).min() >= 0
    assert not render(a * 0).any()
    assert not render(a, factor=0.0).any()
    torch.testing.assert_close(render(a), render(a, -1.0))
    torch.testing.assert_close(render(a + b), render(a) + render(b))
