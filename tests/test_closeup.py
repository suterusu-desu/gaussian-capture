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
