from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_capture import infill


def test_visibility_rows_must_match_training_only():
    b = SimpleNamespace(num_views=4, splits={"train": [0, 2, 3], "val": [1]})
    ids = np.array([0, 2, 3])
    x = np.zeros((5, 3))
    n = np.broadcast_to([0, 0, 1], x.shape)
    v = np.ones((3, 5), dtype=bool)
    infill._validate(b, ids, x, n, v)
    for bad in ([0, 1, 3], [0, 2, 2], [0, 2], [0, 2, 5]):
        with pytest.raises(ValueError, match="training"):
            infill._validate(b, np.array(bad), x, n, v)
    with pytest.raises(ValueError, match="visibility"):
        infill._validate(b, ids, x, n, v.T)
    with pytest.raises(ValueError, match="unit"):
        infill._validate(b, ids, x, n * 0, v)


def test_half_pixel_projection_and_behind():
    points = torch.tensor([[0.5, 0.5, 1], [5, 3, 2], [2, 1, -1], [0, 0, 1]])
    uv, inside = infill.project(points, torch.eye(4), torch.eye(3), (2, 3))
    assert inside.tolist() == [True, True, False, False]
    image = torch.arange(6.0).view(2, 3, 1)
    torch.testing.assert_close(
        infill.sample(image, uv)[:2, 0], torch.tensor([0.0, 5.0])
    )


def test_fully_covered_mixed_and_untrusted_rays_cannot_reward_insertion():
    parent = torch.tensor([1.0, 0.3, 0.0, 0.1, 0.2])
    measured = torch.tensor([1.0, 1.0, 0.0, 0.5, 1.0])
    opaque = torch.tensor([True, True, False, False, True])
    trust = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0])
    a = torch.full_like(parent, 0.2, requires_grad=True)
    loss = infill.correction_loss(a, parent, measured, trust, opaque, 2.0)
    loss.backward()
    assert torch.equal(a.grad.sign(), torch.tensor([0.0, -1.0, 1.0, 1.0, 0.0]))
    # With any interleaving the product of residual transmittances is invariant.
    before, added, after = 0.3, 0.5, 0.6
    baseline = 1 - (1 - before) * (1 - after)
    composite = before + (1 - before) * added + (1 - before) * (1 - added) * after
    change = infill.correction_loss(
        torch.tensor(added),
        torch.tensor(baseline),
        torch.tensor(1.0),
        torch.tensor(1.0),
        torch.tensor(True),
        2.0,
    )
    assert change.item() == pytest.approx((1 - composite) ** 2 - (1 - baseline) ** 2)


def test_background_behind_surface_carries_risk():
    a = torch.tensor([[1.0], [0.0], [0.5]])
    m = torch.tensor([[1.0], [0.0], [1.0]])
    s = infill.support(m, a, torch.ones_like(m), m == 1.0)
    torch.testing.assert_close(
        s, torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.25, 0.0, 1.0]])
    )


def test_foreground_requires_reliable_neighbours():
    matte = torch.ones(9, 10, 1)
    trust = matte.clone()
    trust[3, 3] = 0.6
    matte[5, 6] = 0.92
    inside = infill.foreground(matte, trust, 1)
    assert inside[1, 1] and inside[7, 8]
    assert not (inside[0].any() or inside[2:5, 2:5].any() or inside[4:7, 5:8].any())


def test_tangent_frames():
    z = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -0.8, 0.6]]
    )
    q = infill.tangent_quaternions(z)
    w, x, y, h = q.T
    actual = torch.stack(
        (2 * (x * h + y * w), 2 * (y * h - x * w), 1 - 2 * (x * x + y * y)), 1
    )
    torch.testing.assert_close(actual, z)


def test_no_repeated_visible_holes_rejects():
    e = (torch.zeros(1, 3), None, torch.zeros(1, 9), None, None, None)
    with pytest.raises(ValueError, match="repeated"):
        infill.solve(e, spacing=1.0)
    with pytest.raises(ValueError, match="inward"):
        infill.solve(e, spacing=1.0, offsets=(-1.0,))


def test_sparse_edits_require_both_permission_and_exterior_evidence():
    from gaussian_capture.infill_refine import _eligible

    area = torch.tensor([[10.0, 1.0], [10.0, 0.4], [0.1, 0.02], [10.0, 3.0]])
    mask = torch.tensor([True, True, True, False])
    assert _eligible(mask, area).tolist() == [0]
    with pytest.raises(ValueError, match="boolean"):
        _eligible(mask.float(), area)


def test_revealing_a_hole_or_covering_empty_space_increases_loss():
    from gaussian_capture.infill_refine import _paired_error

    m = torch.zeros(16, 24, 1)
    m[:, :12] = 1
    z = torch.zeros(16, 24, 3)
    a = torch.full_like(m, 0.5, requires_grad=True)
    _paired_error(z, a, m, z, z, z, m, torch.ones_like(m)).backward()
    assert a.grad[6, 5] < 0 and a.grad[6, 18] > 0
    assert _paired_error(z, m, m, z, z, z, m, torch.ones_like(m)) == 0


def test_condition_real_gradients_on_hidden_and_exposed_splats(monkeypatch):
    from gaussian_capture import freespace, infill_refine, raster

    side = 32
    frame = np.zeros((4, side, side, 3), dtype=np.uint8)
    frame[[0, 1, 3]] = 210
    frame[[0, 1, 3], 8:24, 8:24] = 110
    targets = frame.copy()
    targets[targets == 210] = 40

    def rows(n):
        return {
            "x": np.tile([0.0, 0.0, 2.0], (n, 1)),
            "q": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
            "s": np.ones((n, 3)),
            "o": np.full(n, 0.5),
            "c": np.full((n, 3), 0.25),
            "H": np.zeros((n, 15, 3)),
        }

    b = SimpleNamespace(
        num_views=4,
        splits={"train": [0, 1, 3], "val": [2]},
        resolution=(side, side),
        W=np.repeat(np.eye(4)[None], 4, axis=0),
        K=np.repeat(np.eye(3)[None], 4, axis=0),
        splats=rows(3),
    )
    # Tiny differentiable renderer. The first two source rows cover
    # the background. The third is hidden. The infill is inside.
    fg = torch.zeros(side, side, 1)
    fg[8:24, 8:24] = 1

    def rasterize(x, q, s, o, probe, *args, **kwargs):
        return (
            ((1 - fg) * (probe[0] + probe[1]) + 0.5 * fg * probe[-1])[None],
            None,
            None,
        )

    def draw(field, *args, **kwargs):
        opacity = field[3]
        alpha = (1 - fg) * opacity[0] + fg * opacity[-1]
        return alpha * field[4][-1], alpha

    monkeypatch.setattr(raster, "ensure_gsplat", lambda: (rasterize, None))
    monkeypatch.setattr(freespace, "_draw_freespace", draw)
    layer = [rows(1)[k] for k in "xqsoc"]

    def run(ids):
        return infill_refine.condition(
            b,
            layer,
            [True, False, True],
            targets,
            frame,
            [40 / 255] * 3,
            ids,
            epochs=1,
            device="cpu",
        )

    with pytest.raises(ValueError, match="training"):
        run([0, 1, 2])
    report = run([0, 1, 3])
    assert set(report["train"]) == {0, 1, 3}
    assert report["changed"].tolist() == [0]
    assert 0 < report["attenuated"][0] < report["original"][0] == 0.5
    assert report["o"][0] > 0.5
    assert report["gram"][0, 0, 0] > 0
    assert np.all(b.splats["o"] == 0.5)
