import math

import pytest
import torch

from gaussian_capture.footprint import sheet_footprint
from gaussian_capture.geometry import quat_to_rotmat


def _inputs():
    def t(values):
        return torch.tensor(values, dtype=torch.float64)

    means = t([[0, 0, 100], [0, 0, 100], [0, 0, 100], [0, 0, 100], [0, 0, -100]])
    quats = t([[1, 0, 0, 0]] * len(means))
    # An edge-on sheet, a true filament, a round point, a resolved sheet, and a clipped point.
    scales = t(
        [[2, 0.01, 3], [2, 0.01, 0.01], [0.02, 0.02, 0.02], [2, 0.3, 5], [2, 0.01, 3]]
    )
    opacity = t([0.72] * len(means))
    view = torch.eye(4, dtype=torch.float64)
    intrinsics = t([[500, 0, 160], [0, 500, 120], [0, 0, 1]])
    return means, quats, scales, opacity, view, intrinsics


def _covariances(q, s):
    axes = quat_to_rotmat(q) * s[:, None, :]
    return axes @ axes.transpose(1, 2)


def _project(x, cov, view, k, eps):
    p = x @ view[:3, :3].T + view[:3, 3]
    j = (view[:2, :3] - p[:, :2, None] / p[:, 2:, None] * view[2, :3]) / p[:, 2:, None]
    j = k[:2, :2] @ j
    return j @ cov @ j.transpose(1, 2) + torch.eye(2, dtype=x.dtype) * eps


def test_only_an_undersampled_sheet_is_changed():
    args = _inputs()
    x, q, s, a, view, k = args
    base = _covariances(q, s)
    cov, opacity = sheet_footprint(*args, eps2d=0.15)
    assert torch.equal(cov[1:], base[1:]) and torch.equal(opacity[1:], a[1:])
    assert opacity[0] < a[0]
    old = _project(x, base, view, k, 0.15)
    new = _project(x, cov, view, k, 0.15)
    assert abs(float(new[0, 1, 1]) - 2 * math.log(16) / math.pi**2) < 1e-10
    torch.testing.assert_close(old[:, 0, 0], new[:, 0, 0])
    torch.testing.assert_close(
        a * torch.linalg.det(old).sqrt(), opacity * torch.linalg.det(new).sqrt()
    )
    torch.testing.assert_close(cov[:, 2], base[:, 2])


def test_matches_covariance_path_and_reprojection_off_axis():
    x, q, s, a, view, k = _inputs()
    x[0] = x.new_tensor([17, 1, 100])
    k[1, 1] = 352.0
    q[0] = q.new_tensor([0.924, 0, 0, 0.383])
    c = math.sqrt(0.5)
    view[:2, :2] = view.new_tensor([[c, -c], [c, c]])
    base = _covariances(q, s)
    one = sheet_footprint(x, q, s, a, view, k, eps2d=0.09)
    two = sheet_footprint(x, None, None, a, view, k, eps2d=0.09, covars=base)
    torch.testing.assert_close(one, two)
    old = _project(x, base, view, k, 0.09)
    new = _project(x, one[0], view, k, 0.09)
    torch.testing.assert_close(
        a * torch.linalg.det(old).sqrt(), one[1] * torch.linalg.det(new).sqrt()
    )
    assert torch.all(torch.linalg.eigvalsh(one[0]) > 0)
    assert torch.linalg.eigvalsh(one[0] - base).min() > -1e-13


def test_noop_for_resolved_or_empty():
    args = _inputs()
    x, q, s, a, view, k = args
    cov, opacity = sheet_footprint(*args, eps2d=0.75)
    assert torch.equal(cov, _covariances(q, s)) and torch.equal(opacity, a)
    v, o = sheet_footprint(x[:0], q[:0], s[:0], a[:0], view, k, eps2d=0.1)
    assert v.shape == (0, 3, 3) and o.shape == (0,)


@pytest.mark.parametrize("covariance_path", [True, False])
def test_gradients_at_round_and_edge_on_footprints(covariance_path):
    x, q, s, a, view, k = (t.float() for t in _inputs())
    for t in x, q, s, a:
        t.requires_grad_()
    if covariance_path:
        cov, opacity = sheet_footprint(
            x, None, None, a, view, k, eps2d=0.15, covars=_covariances(q, s)
        )
    else:
        cov, opacity = sheet_footprint(x, q, s, a, view, k, eps2d=0.15)
    (cov.sum() + opacity.sum()).backward()
    for t in x, q, s, a:
        assert torch.isfinite(t.grad).all()


def test_reject_ambiguous_or_inconsistent_configurations():
    args = _inputs()
    x, q, s, a, view, k = args
    with pytest.raises(ValueError):
        sheet_footprint(*args, eps2d=0.0)
    with pytest.raises(ValueError):
        sheet_footprint(*args, eps2d=0.15, nyquist_amplitude=1.0)
    with pytest.raises(ValueError):
        sheet_footprint(x, q, s, a, view, k.float(), eps2d=0.15)
    with pytest.raises(ValueError):
        sheet_footprint(*args, eps2d=0.15, covars=_covariances(q, s))
    with pytest.raises(ValueError):
        sheet_footprint(x, None, None, a, view, k, eps2d=0.15)
