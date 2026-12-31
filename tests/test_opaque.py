"""A primitive may be exposed at one edge and carry solid colour elsewhere."""

import numpy as np
import pytest
import torch

from gaussian_capture.opaque import condition_detail, diffuse_fit, opaque_rim


def test_color_finish_distinguishes_hidden_from_unsupported():
    # A hidden lobe has no silhouette evidence. A repeatedly visible edge
    # with no opaque interior cannot justify directional extrapolation.
    field = [None] * 4 + [torch.rand(3, 3), torch.ones(3, 15, 3)]
    gram = torch.zeros(3, 4, 4)
    gram[2, 0, 0] = 1
    rhs = torch.zeros(3, 4, 3)
    rhs[2, 0] = 0.7
    area = torch.tensor([[0.0, 0.0], [2.0, 2.0], [4.0, 2.0]])
    result = condition_detail(field, area, gram, rhs)
    assert torch.equal(result[4][:2], field[4][:2])
    assert torch.equal(result[5][0], field[5][0])
    assert not result[5][1:].any()
    torch.testing.assert_close(result[4][2], torch.full((3,), 0.7))
    assert len(condition_detail(field[:5], area, gram, rhs)) == 5


def test_ridge_keeps_constant_and_correct_real_basis_signs():
    ray = torch.cat((torch.eye(3), -torch.eye(3)))
    features = torch.cat((torch.ones(6, 1), ray), 1)
    rgb = 0.5 + 0.1 * ray
    c, sh = diffuse_fit((features.T @ features)[None], (features.T @ rgb)[None])
    torch.testing.assert_close(c, torch.full_like(c, 0.5))
    real = ray[:, [1, 2, 0]] * torch.tensor([-1.0, 1.0, -1.0]) * 0.4886025119029199
    torch.testing.assert_close(c + real @ sh[0], 0.5 + 0.1 * ray / 1.15)


def test_edge_changes_only_exposed_observed_color(monkeypatch):
    class Pair:
        def __init__(self):
            self.indices = {0: 0, 2: 1}

        frames = torch.tensor([240, 128], dtype=torch.uint8)[
            :, None, None, None
        ].expand(-1, 9, 9, 3)

        def matte(self, j, frame, bg):
            assert j in self.indices
            coverage = torch.ones(9, 9, 1)
            if j == 0:
                coverage[:, :2] = 0
            return coverage, torch.ones_like(coverage)

    def raster(x, q, s, o, probe, w, *args, **kwargs):
        # Only the first primitive is on the silhouette. The third is hidden.
        index = (torch.arange(9) > 4).long().expand(9, 9)
        return probe[index][None], torch.ones(1, 9, 9, 1), {}

    monkeypatch.setattr("gaussian_capture.raster.ensure_gsplat", lambda: (raster, None))
    w = torch.eye(4).repeat(3, 1, 1)
    w[:, 2, 3] = 10
    field = [
        torch.zeros(3, 3),
        torch.ones(3, 4),
        torch.ones(3, 3),
        torch.ones(3),
        torch.full((3, 3), 0.3),
        torch.ones(3, 15, 3),
    ]
    result = opaque_rim(field, Pair(), w, w[:, :3, :3], lambda j: None, None)
    for x, y in zip(field[:4], result[:4], strict=True):
        assert torch.equal(x, y)
    assert torch.equal(result[4][1:], field[4][1:])
    assert torch.equal(result[5][1:], field[5][1:])
    assert result[4][0, 0].item() == pytest.approx((240 + 5 * 128) / (6 * 255))
    np.testing.assert_allclose(result[5][0], 0, atol=1e-5)
