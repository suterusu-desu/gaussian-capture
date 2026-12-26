# SPDX-License-Identifier: MIT
"""Synthetic controls for the bounded two-parameter inverse problem."""

from types import SimpleNamespace

import pytest
import torch

from gaussian_capture.relight.fiber_inverse import (
    F_MAX,
    F_MIN,
    STEP,
    ProfileSolver,
    chart_coordinates,
    constrain,
    depth_confidence,
    linear_response,
    normal_equations,
)


def test_wedge_projection_satisfies_variational_inequality():
    gen = torch.Generator().manual_seed(882)
    state = torch.randn(200, 2, 2, generator=gen, dtype=torch.float64)
    h = state @ state.transpose(1, 2) + 0.02 * torch.eye(2, dtype=state.dtype)
    f = torch.rand(200, generator=gen, dtype=state.dtype) * 0.07 / STEP
    g = torch.randn(200, 2, generator=gen, dtype=state.dtype) * 6.0
    packed = h[:, [0, 0, 1], [0, 1, 1]]
    point = constrain(g, packed, f)
    val = f + point[:, 0]
    assert (val >= F_MIN / STEP - 1e-12).all() and (val <= F_MAX / STEP + 1e-12).all()
    assert (point[:, 1].abs() <= val + 1e-12).all()
    # For a concave quadratic it suffices to check every corner.
    derivative = g - (h @ point[..., None]).squeeze(-1)
    for edge in (F_MIN / STEP, F_MAX / STEP):
        for sign in (-1.0, 1.0):
            corner = torch.stack((edge - f, torch.full_like(f, sign * edge)), 1)
            assert ((corner - point) * derivative).sum(1).max() < 1e-9


def test_axis_tangent_damping_and_physical_width():
    moment = torch.diag_embed(torch.tensor([[6.0, 1.0, 0.0]]))
    tangent = torch.tensor([[1.0, 0.0, 0.0]])
    scales = torch.tensor([[1.0, 0.5, 0.25]])
    normal, width, q = chart_coordinates(moment, tangent, scales, physical_width=0.07)
    torch.testing.assert_close(normal.abs(), torch.tensor([[0.0, 1.0, 0.0]]))
    torch.testing.assert_close(width, torch.tensor([0.14]))
    assert q.item() > 0.7
    with pytest.raises(ValueError):
        chart_coordinates(moment, tangent, scales * 0.0, physical_width=0.07)
    with pytest.raises(ValueError):
        chart_coordinates(moment, tangent * 0.0, scales, physical_width=0.07)
    with pytest.raises(ValueError):
        chart_coordinates(moment * float("nan"), tangent, scales, physical_width=0.07)


def test_axial_sign_equivariance_and_blocked_light():
    axis = torch.tensor([[0.0, 1.0, 0.0]])
    c = SimpleNamespace(
        roughness=torch.tensor([0.25]),
        specular=torch.tensor([0.047]),
        albedo=torch.full((1, 3), 0.17),
    )
    view = torch.tensor([[0.0, 0.0, -1.0]])
    rays = SimpleNamespace(
        power=torch.tensor([[[1.0, 2.0, 3.0]]]),
        toward=torch.tensor([[[0.0, 0.1, -(0.99**0.5)]]]),
        spread=torch.tensor([0.06]),
    )
    full = torch.ones(1, 1)
    a, b, d = linear_response(axis, view, c, rays, full)
    x, y, z = linear_response(-axis, view, c, rays, full)
    torch.testing.assert_close(a, x)
    torch.testing.assert_close(b, y * torch.tensor([1.0, -1.0]))
    assert b[0, 1] > 0.0
    torch.testing.assert_close(d, z)
    for term in linear_response(axis, view, c, rays, full * 0.0):
        assert term.count_nonzero() == 0


def test_parallax_confidence_uses_only_registered_support():
    xy = torch.tensor([[2, 2]])
    row = torch.tensor([0, 0])
    k = torch.eye(3)
    view = torch.eye(4)
    image = torch.zeros(5, 5, 3)
    image[2, 2, 0] = 1.0
    args = (
        xy,
        torch.tensor([100.0]),
        torch.tensor([4.0]),
        torch.tensor([100.0, 122.0]),
        row,
        view,
        k,
        image,
    )
    assert torch.equal(depth_confidence(*args, []), torch.ones(2))
    weight = depth_confidence(*args, [(view, k, image)] * 2)
    assert 1.0 >= weight[0] > 0.95 and 0.25 <= weight[1] < 0.4
    meters = tuple(v / 1000 if 1 <= i <= 3 else v for i, v in enumerate(args))
    scaled = depth_confidence(*meters, [(view, k, image)] * 2, units_per_mm=0.001)
    torch.testing.assert_close(scaled, weight)
    with pytest.raises(ValueError):
        depth_confidence(*args, [], units_per_mm=0.0)


def test_unsupported_carriers_keep_their_original_material():
    full = torch.ones(3)
    solver = ProfileSolver(
        torch.tensor([0.04, 0.097, 0.097]),
        full * 0.08,
        full,
        full * 12,
        torch.tensor([1.0, 1.0, 0.0]),
    )
    with pytest.raises(ValueError, match="Calibrate"):
        solver.material()
    with pytest.raises(ValueError, match="Insufficient"):
        solver.advance(sweep=0)
    for sweep in (0, 1):
        solver.curvature[::2, :, 0] = 1.0
        solver.gradient[::2, :, 0] = 0.01
        solver.advance(sweep=sweep)
    for t in (0.0, 1.0):
        solver.advance(fraction=0.5, progress=t)
    f, p, supported = solver.material()
    assert supported.tolist() == [True, False, False]
    assert f[0].min() > 0.04 and (p.abs() <= f).all()


def test_diagonal_majorizer_includes_cross_site_overlap():
    row = torch.zeros(2, dtype=torch.long)
    col = torch.arange(2)
    probability = torch.full((2, 9), 1.0 / 9.0)
    area = torch.tensor([0.4, 0.6])
    xy = torch.tensor([[0, 0]])
    support = row, col, area, probability, torch.ones(2), xy
    slopes = torch.tensor([[0.03, -0.01], [-0.01, 0.04]])
    response = torch.full((2,), 0.08), slopes, torch.zeros(2)
    target = torch.tensor([0.08])
    state = torch.zeros(2, 9, 2)
    g, h = normal_equations(state, response, support, (1, 1), target, 0.79)
    assert g.abs().max() < 1e-7
    gen = torch.Generator().manual_seed(270819)
    steps = torch.randn(100, 2, 9, 2, generator=gen)
    p, q = steps.unbind(-1)
    a, b, c = h.unbind(-1)
    upper = (a * p * p + 2 * b * p * q + c * q * q).sum((1, 2))
    linear = (steps * slopes[:, None, :]).sum(-1)
    energy = (linear * area[:, None] * probability).sum((1, 2)).square() / 0.0813
    assert (energy <= upper + 1e-10).all()
