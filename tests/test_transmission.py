# SPDX-License-Identifier: MIT
from types import SimpleNamespace

import torch

from gaussian_capture.transmission import (
    RayEvidence,
    constrain,
    coverage_bound,
    opacity_limits,
    optical_gap,
)


def test_contradictions_must_repeat_on_seen_rays():
    hits = RayEvidence.zeros(torch.zeros(4))
    valid = torch.tensor([True, True, False, True])
    size = torch.ones((4, 3))
    shown = torch.ones(4)
    for _ in range(2):
        hits.observe(valid, shown, torch.tensor([0.0, 1.0, 0.0, 0.0]))
    torch.testing.assert_close(hits.attenuation(size), torch.ones(4))
    for _ in range(20):
        hits.observe(valid, shown, torch.tensor([0.0, 1.0, 0.0, 1.0]))
    factor = hits.attenuation(size)
    assert factor[0] < 0.01
    assert (factor[1:] == 1).all()
    initial, maximum, keep = opacity_limits(torch.full((4,), 0.7), factor)
    assert keep.tolist() == [False, True, True, True]
    assert maximum[0] < 0.02
    assert (maximum >= initial).all()


def test_bound_and_gap_are_conservative_and_finite():
    a = torch.zeros((12, 12))
    white = torch.ones_like(a)
    dark = coverage_bound(a, white)
    assert (coverage_bound(a, a) > dark).all()
    assert coverage_bound(a, white, white)[4, 4] > 0.9
    assert optical_gap(a, dark).max() == 0
    assert torch.isfinite(optical_gap(white, dark)).all()
    assert optical_gap(white, white).max() == 0


def test_saturated_stack_even_behind_first_opaque_layer():
    # Two centres with the same image coordinates, an offscreen point and
    # one behind the camera. A reserved camera is deliberately never read.
    xyz = torch.tensor(
        [[8.0, 7.0, 1.0], [16.0, 14.0, 2.0], [-1.0, 9.0, 1.0], [-8.0, -7.0, -1.0]]
    )
    size = torch.ones(4, 3)
    opacity = torch.full((4,), 0.92)
    reads = []
    w = torch.eye(4).expand(13, 4, 4)
    k = torch.eye(3).expand(13, 3, 3)
    zero = torch.zeros((15, 17, 1))
    pair = SimpleNamespace(
        indices=list(range(1, 13)), matte=lambda j, y, b: (zero, 1 - zero)
    )

    def draw(*args, res, with_alpha):
        assert res == (17, 15) and with_alpha
        return None, 1 - zero

    init, limit, keep = constrain(
        (xyz, None, size, opacity), pair, w, k, reads.append, None, True, draw
    )
    assert reads == pair.indices
    assert keep.tolist() == [False, False, True, True]
    assert (limit[:2] < 0.015).all()
    torch.testing.assert_close(init[2:], opacity[2:])
