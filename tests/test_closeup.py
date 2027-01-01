"""Detail from a still, on made-up pictures without a GPU."""

import numpy as np
import torch
import torch.nn.functional as F

from gaussian_capture.closeup import finer, follow, share, tiles, warped


def noise(size, cell, seed):
    rng = torch.Generator().manual_seed(seed)
    small = torch.rand(1, 1, size // cell, size // cell, generator=rng)
    return F.interpolate(small, (size, size), mode="bicubic", align_corners=False).clamp(0, 1)


def test_flow_finds_a_smooth_offset():
    size = 256
    b = 0.4 * noise(size, 8, 1) + 0.3 * noise(size, 32, 2) + 0.2
    v, u = torch.meshgrid(*(torch.arange(size) / size,) * 2, indexing="ij")
    true = torch.stack((5 + 3 * torch.sin(3 * v), -4 + 3 * u))[None].float()
    a = warped(b, true) * 0.8  # another exposure
    mask = torch.zeros(1, 1, size, size)
    mask[..., 24:-24, 24:-24] = 1
    miss = (follow(a, b, mask) - true).norm(dim=1)[0, 40:-40, 40:-40]
    assert true.norm(dim=1).mean() > 5
    assert miss.median() < 0.2 and miss.quantile(0.95) < 0.6


def test_only_fine_detail_changes():
    v, u = torch.meshgrid(*(torch.arange(200) / 200,) * 2, indexing="ij")
    shading = (0.3 + 0.4 * u).expand(1, 3, -1, -1)
    pores = 0.03 * torch.sin(200 * u) * torch.sin(200 * v)
    photo = 0.5 + 0.2 * v + pores
    out, _ = finer(shading, photo.expand(1, 3, -1, -1), torch.ones(1, 1, 200, 200), 8.0)
    change = (out - shading)[0, 0, 40:-40, 40:-40]
    assert np.corrcoef(change.flatten(), pores[40:-40, 40:-40].flatten())[0, 1] > 0.95
    assert F.avg_pool2d(change[None, None], 60).abs().max() < 0.005


def test_a_place_belongs_to_the_view_that_sees_it_best():
    K = [torch.tensor([[400.0, 0, 50], [0, 400, 50], [0, 0, 1]])] * 2
    W = [torch.eye(4), torch.eye(4)]
    W[1] = W[1].clone()
    W[1][0, 3] = -10.0
    depth = [torch.full((100, 100), 500.0)] * 2
    good = torch.linspace(0, 1, 100).expand(100, 100)
    a, b = share([good, 1 - good], depth, W, K)
    assert a[50, 95] == 1 and a[50, 20] == 0
    assert b[50, 5] == 1 and b[50, 90] == 0
    hidden = [depth[0], torch.full((100, 100), 480.0)]
    assert share([good, 1 - good], hidden, W, K)[0][50, 20] == 1


def test_tiles_cover_the_weight():
    weight = torch.zeros(300, 500, dtype=torch.uint8)
    weight[100:200, 300:450] = 255
    spots = tiles(weight, 128)
    covered = torch.zeros(300, 500, dtype=torch.bool)
    for y, x in spots:
        covered[y : y + 128, x : x + 128] = True
    assert covered[weight > 0].all()
    assert (0, 0) not in spots


def test_broad_colour_needs_an_explicit_still(monkeypatch):
    import gaussian_capture.closeup as module

    side = 128
    W = torch.eye(4).repeat(2, 1, 1)
    K = torch.tensor([[100.0, 0, 64], [0, 100.0, 64], [0, 0, 1]]).repeat(2, 1, 1)

    def place(draw, full, pose, lens, center, side):
        return pose, lens, 0, torch.ones_like(full[:, :1])

    def draw(pose, lens, shape):
        a = torch.ones(1, 1, *shape)
        return 0.25 * a.expand(1, 3, *shape), a, a * 100

    monkeypatch.setattr(module, "place_still", place)
    monkeypatch.setattr(module, "follow", lambda a, b, m: torch.zeros(1, 2, *a.shape[2:]))
    photo = np.full((side, side, 3), 140, dtype="u1")
    fine, full = module.prepare(draw, [photo, photo], W, K, np.zeros(3), 1, color_views=[1])
    assert fine.target[64, 64, 0] == 64
    assert full.target[64, 64, 0] == 140
    assert torch.equal(fine.weight, full.weight)
    assert full.weight[64, 64] > 0


def test_change_backdrop_keeps_real_foreground_in_a_hole():
    from types import SimpleNamespace

    from gaussian_capture.backing import PhotographicBacking
    from gaussian_capture.closeup import _interior
    from gaussian_capture.losses import over_backdrop

    # A held image with no usable border would fail plate_color if inspected.
    raw = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    raw[1] = 210
    raw[1, 6:26, 6:26] = [132, 105, 79]
    bg = torch.full((3,), 40 / 255)
    target = bg.expand(32, 32, 3).clone()
    target[6:26, 6:26] = torch.tensor([132, 105, 79]) / 255
    pair = PhotographicBacking(raw, raw.shape, [1], "cpu")
    prior = torch.full((32, 32, 1), 0.32)
    disputed = torch.zeros(32, 32, dtype=torch.bool)
    disputed[12, 12] = True
    hold = SimpleNamespace(ignored=lambda j: disputed)
    coverage, weight = _interior(pair, 1, target, bg, prior, hold)
    changed = over_backdrop(target, coverage, bg, torch.ones_like(bg))
    assert weight[15, 15] == 1 and coverage[15, 15] == 1
    assert torch.equal(changed[15, 15], target[15, 15])
    for i in [0, 6, 7, 12]:
        assert weight[i, i] == 0 and coverage[i, i] == prior[i, i]
