# SPDX-License-Identifier: MIT
"""Off-axis half-vector transport against independent solid-angle quadrature."""

import math

import torch

from gaussian_capture.relight.shading import ggx, half_vector, widened


def test_signed_cosines_near_silhouette():
    # The view dips below the receiving plane. The limiting normal
    # stays well away from perfect alignment with the half vector.
    light = torch.tensor([0.997, 0.05, 0.074], dtype=torch.float64)
    light /= light.norm()
    view = torch.tensor([-0.999, 0.018, -0.034], dtype=light.dtype)
    view /= view.norm()
    nh, vh, r = half_vector(light[2], view[2], light @ view, 0.0)
    h = (light + view) / (light + view).norm()
    torch.testing.assert_close(nh, h[2])
    torch.testing.assert_close(vh, view @ h)
    assert 0 < nh < 0.6 and r == 0
    assert ((light[2] + 0.001) / (light + view).norm()) > 0.90


def test_equal_area_radius_reciprocity_and_finite_gradients():
    vl = torch.tensor([1.0, 0.0, -0.5, -0.99, -1.0], requires_grad=True)
    a, b = 0.23, -0.02
    nh, vh, r = half_vector(a, b, vl, 0.11)
    assert r[0] == 0.11
    torch.testing.assert_close(r.square() * vh, torch.full_like(vh, 0.11**2))
    for x, y in zip(half_vector(b, a, vl, 0.11), (nh, vh, r), strict=True):
        torch.testing.assert_close(x, y)
    (nh + vh + widened(torch.full_like(r, 0.05), r)).sum().backward()
    assert torch.isfinite(vl.grad).all()


def test_wide_oblique_gloss_against_independent_disk_integral():
    # Compare a finite cap with the averaged reflection of its point
    # sources. Hold emitted power fixed across changes of angular area.
    n = 8192
    k = torch.arange(n, dtype=torch.float64) + 0.5
    angle = (3.0 - math.sqrt(5.0)) * math.pi * k
    view_z = k.new_tensor([0.06, 0.1, 0.22, 0.45, 0.72])[:, None]
    view_x = (1.0 - view_z.square()).sqrt()
    radius = 0.24
    z = 1.0 - (1.0 - math.cos(radius)) * (k / n)
    rad = (1.0 - z.square()).sqrt()
    # Mirror direction is (-view_x, 0, view_z).
    x = -view_x * z + view_z * rad * angle.cos()
    y = rad * angle.sin()
    nl = view_z * z + view_x * rad * angle.cos()
    length = ((view_x + x).square() + y.square() + (view_z + nl).square()).sqrt()
    h = (view_z + nl) / length
    a = k.new_tensor(0.29)
    f0 = k.new_tensor(0.031)
    lit = nl.clamp_min(0)
    exact = (lit * ggx(lit, view_z, h, length * 0.5, a, f0)).mean(1)
    nh, vh, area = half_vector(view_z, view_z, 2.0 * view_z.square() - 1, radius)

    def estimate(spread):
        alpha = widened(a, spread)
        return (view_z * ggx(view_z, view_z, nh, vh, alpha, f0)).flatten()

    old = estimate(torch.full_like(area, radius))
    corrected = estimate(area)
    assert (corrected - exact).abs().sum() < 0.6 * (old - exact).abs().sum()
    assert (corrected[-1] - exact[-1]).abs() < 0.01
