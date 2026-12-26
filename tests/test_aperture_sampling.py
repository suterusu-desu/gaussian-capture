import math
from dataclasses import replace

import pytest
import torch

from gaussian_capture.aperture_sampling import Aperture
from gaussian_capture.surface_sampling import Charts, Sampling


def case(*, scale=1.0, flat=False, lost=False, other=False, reverse=False):
    labels = torch.tensor([20, 20, 12, 0, 20, 0])
    if reverse:
        labels = torch.where(labels == 20, 1, labels)
    charts = Charts.from_labels(labels)
    chosen = int(charts.index[0])
    dtype = torch.float64
    blend = torch.full((4, 5), 0.7, dtype=dtype)
    if other:
        blend.zero_()
    plan = Sampling(
        charts,
        torch.ones(20, dtype=torch.int32),
        torch.arange(20, dtype=torch.int32),
        blend.flatten() * 0.9997,
        torch.full_like(
            blend, int(charts.index[2]) if other else chosen, dtype=torch.int32
        ),
        blend,
    )
    x = torch.zeros((6, 3), dtype=dtype)
    x[:, 2] = 8.0
    if not flat:
        x[1, 2] = 18.0
    x *= scale
    s = torch.full_like(x, scale)
    normal = torch.zeros_like(x)
    normal[:, 2] = -1.0
    w = torch.eye(4, dtype=dtype)
    k = torch.tensor([[30.0, 0.0, 2.5], [0.0, 30.0, 2.0], [0.0, 0.0, 1.0]], dtype=dtype)
    shifts = []

    def draw(f, lens):
        dx, dy = (lens - k)[:2, 2].tolist()
        shifts.append((dx, dy))
        if dx == 0 and dy == 0:
            weights = [0.6997, 0.3000, 0.0001, 0.0002, 0.0, 0.0]
        else:
            # A site completely hidden at the center is visible off axis.
            t = 0.5 + 0.3 * dx - 0.4 * dy + dx * dx + dy * dy
            mass = 0.60 if lost and dx > 0 and dy < 0 else 0.9996
            weights = [mass * t, 0.0, 1 - mass, 0.0, mass * (1 - t), 0.0]
        weights = f.new_tensor(weights).expand(4, 5, -1)
        # Fixed accumulation order, independent of packed channel count.
        total = sum(weights[..., i, None] * f[i] for i in range(len(f)))
        return total, weights.sum(-1)

    return Aperture(plan, chosen), draw, (x, normal, s, w, k), shifts


def test_quadrature_order_and_chart_mass():
    aperture, draw, data, shifts = case()
    before = data[-1].clone()
    sites = torch.eye(6, dtype=before.dtype)
    y, alpha, gate = aperture.integrate(
        sites, draw, *data, channels=6, return_weight=True
    )
    torch.testing.assert_close(data[-1], before, rtol=0, atol=0)
    d = 1 / math.sqrt(12)
    assert len(shifts) == 5
    assert shifts[0] == (0.0, 0.0)
    for pair, want in zip(
        shifts[1:], ((-d, -d), (-d, d), (d, -d), (d, d)), strict=True
    ):
        assert pair == pytest.approx(want)
    assert (gate == 1).all()
    expected = y.new_tensor([0.9997 * 2 / 3, 0, 0.0001, 0.0002, 0.9997 / 3, 0])
    torch.testing.assert_close(y, expected.expand_as(y))
    torch.testing.assert_close(alpha, draw(sites, before)[1], atol=0, rtol=0)
    torch.testing.assert_close(y.sum(-1), alpha)
    keep = aperture.required(torch.tensor([0, 2, 3]))
    assert keep.tolist() == [0, 1, 2, 3, 4]


def test_unrelated_charts_alpha_channels_and_linearity():
    aperture, draw, data, _ = case()
    rng = torch.Generator().manual_seed(70)
    f = torch.randn((6, 8), generator=rng, dtype=torch.float64, requires_grad=True)
    g = torch.randn(f.shape, generator=rng, dtype=f.dtype)

    def run(feat):
        return aperture.integrate(feat, draw, *data, channels=2)[0]

    raw, _ = draw(f, data[-1])
    torch.testing.assert_close(run(f)[..., 2:], raw[..., 2:], rtol=0, atol=0)
    torch.testing.assert_close(run(f + 0.21 * g), run(f) + 0.21 * run(g))
    assert not run(f * 0).any()
    run(f)[..., :2].sum().backward()
    assert f.grad[4, 0] > 0
    assert f.grad.min() >= 0
    labels = torch.nn.functional.one_hot(aperture.plan.charts.index).to(f.dtype)
    actual, _ = aperture.integrate(labels, draw, *data)
    torch.testing.assert_close(actual, draw(labels, data[-1])[0])


@pytest.mark.parametrize("kwargs", [{"flat": True}, {"lost": True}, {"other": True}])
def test_exact_fallback(kwargs):
    aperture, draw, data, _ = case(**kwargs)
    f = torch.eye(6, dtype=torch.float64)
    want, alpha = aperture.plan.integrate(f, lambda x: draw(x, data[-1]))
    got, a, gate = aperture.integrate(f, draw, *data, return_weight=True)
    assert not gate.any()
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    torch.testing.assert_close(a, alpha, rtol=0, atol=0)


def test_chart_permutation_units_and_normal_disagreement():
    f = torch.eye(6, dtype=torch.float64)

    def solve(**opts):
        ap, draw, data, _ = case(**opts)
        return ap.integrate(f, draw, *data)[0]

    expected = solve()
    torch.testing.assert_close(solve(reverse=True), expected)
    torch.testing.assert_close(solve(scale=0.001), expected)
    torch.testing.assert_close(solve(scale=500), expected)
    ap, draw, data, _ = case(flat=True)
    data[1][1, 2] = 1
    actual, _ = ap.integrate(f, draw, *data)
    torch.testing.assert_close(actual, expected)


def test_invalid_inputs():
    ap, draw, data, _ = case()
    f = torch.eye(6, dtype=torch.float64)
    for value in [0, -1, True, 2.5, 3]:
        with pytest.raises(ValueError, match="index"):
            replace(ap, chart=value)
    with pytest.raises(ValueError, match="inputs"):
        ap.integrate(f[:-1], draw, *data)
    with pytest.raises(ValueError, match="inputs"):
        ap.integrate(f, draw, *data, channels=0)
    with pytest.raises(ValueError, match="inputs"):
        ap.integrate(f, draw, *data[:-1], data[-1].long())
    with pytest.raises(ValueError, match="raster shape"):
        ap.integrate(f, lambda v, k: (draw(v, k)[0][:-1], None), *data)


def test_remote_reverse_face_cannot_activate_depth_gate():
    aperture, draw, data, _ = case(flat=True)
    x, normal, scales, view, lens = data
    x[1, 2] = 1000.0
    normal[1, 2] = 1.0
    features = torch.eye(6, dtype=x.dtype)

    def faint_tail(values, k):
        if torch.equal(k, lens):
            weights = values.new_tensor([0.9995, 0.0002, 0.0001, 0.0002, 0.0, 0.0])
            image = (weights[:, None] * values).sum(0)
            return image.expand(4, 5, -1), weights.sum().expand(4, 5)
        return draw(values, k)

    def run():
        return aperture.integrate(
            features,
            faint_tail,
            x,
            normal,
            scales,
            view,
            lens,
            channels=6,
            return_weight=True,
        )

    target, alpha = aperture.plan.integrate(
        features, lambda f: faint_tail(f, lens), channels=6
    )
    result, coverage, gate = run()
    assert not gate.any()
    torch.testing.assert_close(target, result, rtol=0, atol=0)
    torch.testing.assert_close(alpha, coverage, rtol=0, atol=0)

    # A true second facing fold still triggers finite sensor integration.
    normal[1, 2] = -1.0
    result, coverage, gate = run()
    assert (gate == 1).all()
    torch.testing.assert_close(result.sum(-1), coverage)
    assert (result[..., 4] > 0).all()
