# SPDX-License-Identifier: MIT
import pytest
import torch

from gaussian_capture.sheet_density import (
    coverage_moments,
    fit_sheet_density,
    paired_observation,
    sample_sheet_density,
    sample_weights,
    sheet_ratio,
)


def setup():
    v = torch.eye(4, dtype=torch.float64)
    k = torch.tensor(
        [[2200.0, 0.0, 400.0], [0.0, 2200.0, 400.0], [0.0, 0.0, 1.0]], dtype=v.dtype
    )
    x = v.new_tensor([[0.0, 0.0, 1100.0]])
    s = v.new_tensor([[1.6, 0.7, 0.05]])
    r = v[None, :3, :3].contiguous()
    return x, r, s, v, k


def test_normal_and_camera_depth():
    x, r, s, v, k = setup()
    torch.testing.assert_close(sheet_ratio(x, r, s, v, k), torch.ones_like(x[:, 0]))
    edge = r[:, :, [0, 2, 1]].clone()
    edge[:, :, 2].neg_()
    assert sheet_ratio(x, edge, s, v, k).item() < 0.4
    torch.testing.assert_close(sheet_ratio(-x, edge, s, v, k), torch.ones_like(x[:, 0]))


def test_no_change_to_round_filaments_and_points():
    x, r, s, v, k = setup()
    for dims in [[0.07, 0.07, 0.07], [1.3, 0.06, 0.06]]:
        assert sheet_ratio(x, r, s.new_tensor([dims]), v, k).item() == 1.0


def test_relates_exact_filtered_integrals():
    x, r, s, v, k = setup()
    c = r.clone()
    c[:, 1:, 1:] = x.new_tensor([[0.6, 0.8], [-0.8, 0.6]])

    def peak(q):
        p = 2.0 * q[:, :2, :] * s[:, None, :]
        cov = p @ p.transpose(1, 2)
        return (cov.det() / (cov + 0.09 * torch.eye(2, dtype=x.dtype)).det()).sqrt()

    torch.testing.assert_close(sheet_ratio(x, c, s, v, k), peak(c) / peak(r))
    torch.testing.assert_close(
        sheet_ratio(x, c, s, v, k), sheet_ratio(20.0 * x, c, 20.0 * s, v, k)
    )


def test_gradient_and_orientation_invariance():
    x, r, s, v, k = setup()
    x[:, 0] = 132.0
    r[:, 1:, 1:] = x.new_tensor([[0.28, 0.96], [-0.96, 0.28]])
    u = sheet_ratio(x, r, s, v, k)
    torch.testing.assert_close(
        u, sheet_ratio(x, r[:, :, [2, 0, 1]], s[:, [2, 0, 1]], v, k)
    )
    assert torch.autograd.gradcheck(
        lambda a, b: sheet_ratio(a, r, b, v, k),
        (x.requires_grad_(), s.requires_grad_()),
    )


def test_shape_validation():
    x, r, s, v, k = setup()
    with pytest.raises(ValueError):
        sheet_ratio(x, r, s.squeeze(0), v, k)
    with pytest.raises(ValueError):
        sheet_ratio(x, r, s, v, k, variance=0)
    with pytest.raises(ValueError):
        sheet_ratio(x.float(), r, s, v, k)
    with pytest.raises(ValueError):
        fit_sheet_density(s[0], k)
    with pytest.raises(ValueError):
        sample_sheet_density(s[0], s[0], k)


def test_paired_observation_and_sorted_weights():
    d = torch.float64
    alpha = torch.tensor([0.56, 0.68], dtype=d)
    kernel = torch.tensor(
        [[[1.0, 0.6], [0.8, 0.32]], [[0.2, 0.1], [0.4, 0.81]]], dtype=d
    )

    def render(o, c):
        a = kernel * o
        w = torch.stack([a[..., 0], (1.0 - a[..., 0]) * a[..., 1]], -1)
        return w @ c, w.sum(-1)

    a = alpha * kernel
    t = (1.0 - a).prod(-1)
    front = torch.tensor([0.02, 0.04, 0.01], dtype=d)
    b = torch.full_like(front, 0.02)
    plate = torch.full_like(front, 0.68)
    dark = front * (1.0 - t[..., None]) + b * t[..., None]
    photo = front * (1.0 - t[..., None]) + plate * t[..., None]
    obs = paired_observation(dark, photo, plate, b)
    torch.testing.assert_close(obs[0], t)
    torch.testing.assert_close(obs[2], torch.ones_like(t))
    with torch.no_grad():
        ext, interior = sample_weights(alpha, render, obs)
    slope = 0.5 * t / (t + obs[1] + 0.00045).sqrt()
    expected = (slope[..., None] * a / (1.0 - a)).sum((0, 1))
    torch.testing.assert_close(ext, expected)
    w = torch.stack([a[..., 0], (1.0 - a[..., 0]) * a[..., 1]], -1)
    torch.testing.assert_close(interior, (w * (1.0 - t[..., None]) ** 8).sum((0, 1)))
    assert not ext.requires_grad
    assert not interior.requires_grad


def test_conservation_and_unsampled_sites():
    r = torch.tensor([0.25, 0.38, 1.0, 0.15], dtype=torch.float64)
    p = torch.tensor([0.52, 0.99999, 0.41, 0.002], dtype=r.dtype)
    u = torch.full_like(p, 2.0)
    tol = torch.zeros_like(p)
    M = coverage_moments(r, u, tol) + coverage_moments(torch.ones_like(p), u, tol)
    fit = fit_sheet_density(p, M)
    assert fit[0, 1] > 0.90
    assert (fit[2:] == 0).all()
    assert fit[1, 0] <= 0.0
    assert torch.all((0.0 <= fit[:, 1]) & (fit[:, 1] <= 1.0))
    mixed = sample_sheet_density(p, r, fit)
    assert mixed[0] < p[0]
    torch.testing.assert_close(mixed[2:], p[2:])
    torch.testing.assert_close(fit_sheet_density(p, M * 0.0), torch.zeros_like(fit))
    # Repeated contributions over an interior should prevent opacity drift.
    G = coverage_moments(r, tol, u) + coverage_moments(torch.ones_like(p), tol, u)
    shield = fit_sheet_density(p, M + G * 1.0e4)
    assert (shield[:2].abs() < 0.01).all()


def test_angle_weighted_bound_minimum():
    from gaussian_capture.sheet_density import _box

    w = torch.tensor([0.2, 0.9, 0.33, 0.5], dtype=torch.float64)
    a = torch.ones_like(w) * 2.0
    b = torch.tensor([1.1, -0.92, 0.88, -1.02], dtype=w.dtype)
    c = torch.ones_like(w) * 1.2
    d = torch.tensor([1.8, 0.18, -2.0, -0.27], dtype=w.dtype)
    e = torch.tensor([1.2, -1.8, 2.0, 0.22], dtype=w.dtype)
    x, y = _box(a, b, c, d, e, w).unbind(1)
    dx = a * x + b * y - d
    dy = b * x + c * y - e
    torch.testing.assert_close(x, (x - dx).clamp(torch.full_like(w, -1.22), w))
    torch.testing.assert_close(y, (y - dy).clamp(0.0, 1.0))
