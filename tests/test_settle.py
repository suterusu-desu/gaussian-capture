"""Settling cameras on matches and outlines, on a ray-traced ball without a GPU."""

import numpy as np
import torch

from gaussian_capture.dense_bundle import Grid, adjust, move
from gaussian_capture.settle import pull

RADIUS, SIZE = 90.0, 160


def ball(W, K, size=(SIZE, SIZE)):
    """Coverage and depth of a ball."""
    v, u = torch.meshgrid(torch.arange(size[0]) + 0.5, torch.arange(size[1]) + 0.5, indexing="ij")
    covers, depths = [], []
    for w, k in zip(W, K, strict=True):
        ray = torch.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], torch.ones_like(u)), -1).double()
        long = ray.norm(dim=-1)
        c = w[:3, 3]
        b = ray @ c / long
        gap = (c @ c) - b**2
        covers.append(((RADIUS - gap.clamp_min(0).sqrt()) * k[0, 0] / c[2] + 0.5).clamp(0, 1))
        depths.append((b - (RADIUS**2 - gap).clamp_min(1e-9).sqrt()) / long)
    return torch.stack(covers)[:, None].float(), torch.stack(depths)[:, None].float()


def ring(count, distance=1500.0, focal=1100.0):
    a = torch.linspace(0, 2 * np.pi, count + 1, dtype=torch.float64)[:-1]
    W = torch.eye(4, dtype=torch.float64).repeat(count, 1, 1)
    W[:, 0, 0], W[:, 0, 2] = a.cos(), a.sin()
    W[:, 2, 0], W[:, 2, 2] = -a.sin(), a.cos()
    W[:, 2, 3] = distance
    K = torch.tensor([[focal, 0, SIZE / 2], [0, focal, SIZE / 2], [0, 0, 1]], dtype=torch.float64)
    return W, K.repeat(count, 1, 1)


def linked(W, K, slip, count=60):
    """Matches to the next two views only, `slip` pixels too far to the right with every step."""
    n = len(W)
    rng = np.random.default_rng(1)
    spot = torch.as_tensor(rng.uniform(-25, 25, (n, count, 2))) + SIZE / 2
    x = torch.cat(((spot - SIZE / 2) / K[0, 0, 0], torch.ones(n, count, 1).double()), -1)
    c = W[:, None, :3, 3]
    b, a = (x * c).sum(-1), x.square().sum(-1)
    depth = (b - (b**2 - a * (c.square().sum(-1) - RADIUS**2)).sqrt()) / a
    world = torch.einsum("nji,nkj->nki", W[:, :3, :3], x * depth[..., None] - c)
    target = (torch.arange(n)[:, None] + torch.tensor([1, 2])) % n
    there = torch.einsum("njac,nkc->njka", W[target][..., :3, :3], world) + W[target][..., None, :3, 3]
    match = K[0, 0, 0] * there[..., :2] / there[..., 2:] + SIZE / 2
    match[..., 0] += slip * torch.tensor([1.0, 2.0])[None, :, None]
    root = torch.eye(2).expand(n, 2, count, 2, 2).clone()
    root[target < torch.arange(n)[:, None]] = 0  # nothing closes the turn
    return Grid(W.clone(), K[:1, 0, 0].log(), torch.zeros(n, dtype=torch.long),
                torch.full((2,), SIZE / 2).double(), spot, 1 / depth, target, match, root)  # fmt: skip


def test_outlines_measure_a_shift_and_a_lens():
    W, K = ring(3)
    inside = (ball(W, K)[0][:, 0] * 255).round().byte()
    middle = torch.zeros(3, dtype=torch.float64)
    grid = linked(W, K, 0.0)
    step = torch.zeros(3, 6, dtype=torch.float64)
    step[:, 3], step[:, 4] = 3.0, -2.0
    pose, *_ = move(grid, step, torch.zeros(1, dtype=torch.float64), middle)
    H, g, miss = pull(ball, inside, pose, K, middle, 1.2)
    part = slice(3, 5)
    found = torch.linalg.solve(H[:, part, part], g[:, part])
    assert (found - torch.tensor([-3.0, 2.0])).abs().max() < 0.3
    # A shift of 3.6 mm is 2.64 pixels, on average 2/pi of that across the outline.
    assert (miss - 1.68).abs().max() < 0.1
    # The outlines of a ball cannot tell how it is turned.
    assert H[:, :3, :3].diagonal(dim1=1, dim2=2).max() < 2e-2 * RADIUS**2 * H[:, 3, 3].min()
    # A longer lens at constant size changes next to nothing.
    assert H[:, 6, 6].max() < 2e-2 * RADIUS**2 * H[:, 3, 3].min()


def test_outlines_stop_the_drift_that_matches_allow():
    n = 24
    W, K = ring(n)
    inside = (ball(W, K)[0][:, 0] * 255).round().byte()
    middle = torch.zeros(3, dtype=torch.float64)

    def off(grid):
        return grid.pose[:, :2, 3].norm(dim=1)

    alone = linked(W, K, 1.2)
    adjust(alone, fixed_focal=True)
    both = linked(W, K, 1.2)
    for sigma in (2.4, 1.2, 1.2):
        H, g, _ = pull(ball, inside, both.pose, K, middle, sigma)
        adjust(both, fixed_focal=True, own=(H, g, middle))
    assert off(alone).max() > 3.0
    assert off(both).max() < 0.5 and off(both)[0] < 0.5


def test_a_part_that_differs_moves_no_camera():
    W, K = ring(3)
    inside = (ball(W, K)[0][:, 0] * 255).round().byte()
    inside[1, 125:] = 0  # one photograph ends higher up
    middle = torch.zeros(3, dtype=torch.float64)
    H, g, miss = pull(ball, inside, W, K, middle, 1.2)
    found = torch.linalg.solve(H[:, 3:5, 3:5], g[:, 3:5])
    assert found.abs().max() < 0.1 and miss.max() < 0.1
