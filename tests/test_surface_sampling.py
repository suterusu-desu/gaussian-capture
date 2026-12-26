import math
from dataclasses import replace

import pytest
import torch

from gaussian_capture.relight.shading import diffuse_moment, projected_bias
from gaussian_capture.surface_sampling import Charts, filter_conics, sample_surface


def sample(*, gap=0.0, minority=0.08, reorder=False, radius=3, medium=0.01):
    # Equal-depth sites sorted in the wrong order for reconstruction.
    # Three still-visible layers occupy 99%, a fraction of the remainder,
    # and an unrelated medium. One true contributor has zero volume weight.
    x = torch.tensor(
        [
            [-0.25, 0.0, 2.0],
            [-0.1, 0.0, 2.0],
            [0.1, 0.0, 2.0],
            [0.25, 0.0, 2.0],
            [0.0, 0.0, 2.0 + gap],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0],
        ]
    )
    labels = torch.tensor([81, 81, 81, 81, 81, 2, 0])
    if reorder:
        labels = torch.where(labels == 81, 1, labels)
    charts = Charts.from_labels(labels)
    view = torch.eye(4)
    k = torch.tensor([[2.0, 0.0, 1.5], [0.0, 2.0, 1.5], [0.0, 0.0, 1.0]])
    normal = torch.tensor([[0.0, 0.0, -1.0]]).expand_as(x)
    t = torch.tensor([1 - minority - medium, 0.0, 0.0, 0.0, 0.0, minority, medium])
    weights = t.new_zeros(4, 5, len(t))
    weights[1, 1] = t
    weights[3, 3] = t * 0.75

    def draw(f):
        return weights @ f, weights.sum(-1)

    def project(x, q, s, opacity, rgb, view, k, bg, size, eps, extra):
        c = x @ k.T
        meta = {
            "means2d": (c[:, :2] / c[:, 2:])[None],
            "conics": x.new_tensor([1.0, 0.0, 1.0]).expand(1, len(x), 3),
            "radii": x.new_full((1, len(x), 2), 2),
        }
        return draw(rgb)[0], draw(rgb)[1], draw(extra)[0], meta

    plan = sample_surface(
        x,
        None,
        None,
        torch.ones(len(x)),
        normal,
        charts,
        view,
        k,
        (5, 4),
        thickness=0.15,
        projector=project,
        radius=radius,
    )
    return plan, draw, labels


def test_conics_sensor_footprint():
    base = torch.tensor([[2.5, 0.5], [0.5, 1.23]], dtype=torch.float64)
    for r in (0.11, 0.4, 0.78, 1.0):
        applied = torch.linalg.inv(base + 0.09 * torch.eye(2, dtype=base.dtype))
        q = applied[[0, 0, 1], [0, 1, 1]]
        got = filter_conics(q, r, 0.09)
        want = torch.linalg.inv(base * r**2 + 0.09 * torch.eye(2, dtype=base.dtype))
        torch.testing.assert_close(got, want[[0, 0, 1], [0, 1, 1]])


def test_mass_conservation_and_hidden_site():
    plan, draw, labels = sample(minority=0.005)
    assert 0.5 < plan.blend[1, 1] <= 1.0
    assert plan.blend[3, 3] == 0
    assert set(plan.required(torch.tensor([0, 5, 6])).tolist()) == set(range(7))
    w = torch.nn.functional.one_hot(plan.charts.index, 3).float()
    y, a = plan.integrate(w, draw)
    expected, alpha = draw(w)
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(a, alpha, rtol=0, atol=0)
    assert not torch.any(labels[plan.site.long()] != 81)


def test_center_occlusion_and_auxiliary_channels():
    plan, draw, _ = sample(gap=0.4, minority=0.0, medium=0.0)
    assert plan.blend[1, 1] == 1.0
    assert 4 not in plan.site
    feat = torch.eye(7).requires_grad_()
    v, alpha = plan.integrate(feat, draw, channels=4)
    assert v[1, 1, 3] > 0.16
    torch.testing.assert_close(v[1, 1, :4], v[1, 1, :4].flip(0))
    torch.testing.assert_close(v[:, :, 4:], draw(feat)[0][:, :, 4:])
    v.sum().backward()
    assert feat.grad[3, 3] > 0.0
    assert (feat.grad >= 0).all()
    assert alpha.shape == (4, 5)


def test_labels_cannot_change_integration():
    p, draw, _ = sample(minority=0.01)
    q, _, _ = sample(minority=0.01, reorder=True)
    value = torch.randn(7, 5)
    a = p.integrate(value, draw)[0]
    b = q.integrate(value, draw)[0]
    torch.testing.assert_close(a, b)
    ambiguous, func, _ = sample()
    torch.testing.assert_close(ambiguous.integrate(value, func)[0], func(value)[0])
    assert not len(ambiguous.site)


def test_support_and_linearity():
    p, draw, _ = sample(minority=0.02)
    a, b = torch.randn(7, 3), torch.randn(7, 3)

    def f(x):
        return p.integrate(x, draw)[0]

    torch.testing.assert_close(f(a + 2 * b), f(a) + 2 * f(b))
    assert not f(a * 0).any()
    torch.testing.assert_close(
        f(torch.ones_like(a)), draw(a)[1][..., None].expand_as(f(a))
    )
    with pytest.raises(ValueError, match="support"):
        sample(radius=0)
    with pytest.raises(ValueError, match="integer label"):
        Charts.from_labels(torch.tensor([1.1]))
    with pytest.raises(ValueError):
        Charts.from_labels(torch.tensor([-1, 2]))
    with pytest.raises(ValueError):
        Charts.from_labels(torch.tensor([0, 0]))
    with pytest.raises(ValueError, match="incompatible"):
        p.integrate(a[:3], draw)
    with pytest.raises(ValueError, match="raster shape"):
        replace(p, blend=p.blend.T).integrate(a, draw)


def test_reciprocal_moment_white_furnace():
    # Quadrature with equal projected area. The first circular moment
    # integrates to zero on the tangent plane, and to 2/3 on the normal.
    n = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    raw = n.new_tensor([[1.0, -12.0, 5.0]])
    bias = projected_bias(raw, n.new_tensor([[0.62, 0.25, 0.1]]))
    width = 96
    phi, r2 = torch.meshgrid(
        torch.arange(48, dtype=n.dtype) * math.pi / 24,
        (torch.arange(width, dtype=n.dtype) + 0.5) / width,
        indexing="ij",
    )
    lamp = torch.stack(
        [torch.cos(phi) * r2.sqrt(), torch.sin(phi) * r2.sqrt(), (1.0 - r2).sqrt()], -1
    ).view(1, -1, 3)
    view = n.new_tensor([[0.6, 0.0, 0.8]])
    response = diffuse_moment(n, bias, view, lamp)
    assert response.min() > 0
    direction = 1.0 + ((view - 2 * n / 3) * bias).sum()
    torch.testing.assert_close(response.mean(), direction, rtol=2e-5, atol=1e-6)
    assert response.mean() * 0.62 <= 0.85
    l = lamp[:, 13]
    torch.testing.assert_close(
        diffuse_moment(n, bias, view, l[:, None]),
        diffuse_moment(n, bias, l, view[:, None]),
    )
    torch.testing.assert_close(
        diffuse_moment(n, 0 * bias, view, lamp), torch.ones_like(response)
    )
    assert not projected_bias(raw, torch.ones_like(n)).any()
    with pytest.raises(ValueError):
        projected_bias(raw, n, budget=2)
