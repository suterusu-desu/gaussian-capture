"""Splats that start behind, tilted and thick come back to a measured sphere."""

import numpy as np
import pytest
import torch

from gaussian_capture import surface_hold
from gaussian_capture.surface import Surface
from gaussian_capture.surface_hold import SurfaceHold, facing, third_axis


def sphere(count=20_000, radius=40.0):
    k = np.arange(count) + 0.5
    z = 1 - 2 * k / count
    turn = np.pi * (1 + 5**0.5) * k
    ring = np.sqrt(1 - z**2)
    n = np.stack((ring * np.cos(turn), ring * np.sin(turn), z), 1)
    views, spread = np.full(count, 20.0), np.full(count, 0.3)
    spread[n[:, 1] > 0.6] = 3.0  # one side is uncertain, like hair
    return Surface(n * radius, n, np.full((count, 3), 0.5), views, spread)


def test_facing_gives_the_normal_as_third_axis():
    n = np.array([[0, 0, 1.0], [0, 0, -1], [1, 0, 0], [0.6, -0.8, 0], [0, 0.6, -0.8]])
    axis = third_axis(torch.as_tensor(facing(n))).numpy()
    np.testing.assert_allclose(axis, n, atol=1e-9)


def test_strays_return_and_uncertain_places_stay_free():
    surface = sphere()
    hold = SurfaceHold(surface, band=0.3, thickness=0.1, device="cpu")
    rng = np.random.default_rng(4)
    pick = rng.choice(len(surface), 3000, replace=False)
    n = surface.normal[pick]
    away = rng.uniform(-2.5, 2.5, len(pick))
    away[:100] = -9.0  # deep inside
    x = torch.as_tensor(surface.position[pick] + away[:, None] * n)
    q = torch.as_tensor(rng.normal(size=(len(pick), 4)))
    s = torch.zeros((len(pick), 3), dtype=torch.float64)
    o = torch.zeros(len(pick), dtype=torch.float64)
    before = [v.clone() for v in (x, q, s)]
    hold.apply(x, q, s, o)
    sure = (n[:, 1] < 0.55) & (abs(away) < 3)
    free = (n[:, 1] > 0.7) | (abs(away) > 3)
    out = x.norm(dim=1).numpy() - 40.0
    assert abs(out[sure]).max() < 0.33
    # A splat that was close enough has only been turned and flattened.
    close = sure & (abs(away) < 0.25)
    np.testing.assert_allclose(x[close], before[0][close], atol=0.03)
    assert abs((third_axis(q).numpy() * n).sum(1))[sure].min() > 0.998
    assert s[sure, 2].max() <= np.log(0.1) + 1e-9 and s[sure, :2].abs().max() == 0
    for now, old in zip((x, q, s), before, strict=True):
        np.testing.assert_array_equal(now[free], old[free])
    # Only what lies deep under sure skin is hidden.
    deep = (away == -9.0) & (n[:, 1] < 0.55)
    assert deep.sum() > 20 and o[deep].max() < -5
    # Nine deep needs more than nine to the side of the nearest sure skin.
    assert (o[sure | (n[:, 1] > 0.9)] == 0).all()


def test_the_first_cloud_covers_only_what_was_measured():
    surface = sphere()
    hold = SurfaceHold(surface, device="cpu")
    cloud = hold.cloud()
    assert len(cloud["x"]) == (surface.spread < 1).sum()
    assert {len(v) for v in cloud.values()} == {len(cloud["x"])}
    # On the skin, on the uncertain side, under the skin and well above it.
    probe = np.array([[40.0, 0, 0], [0, 40.0, 0], [32.0, 0, 0], [60.0, 0, 0]])
    np.testing.assert_array_equal(hold.free(probe), [False, True, False, True])
    # Fog under the skin goes, what stands on it or beside it stays.
    n = surface.normal[::50]
    fog = {k: np.tile(v[:1], (len(n), *[1] * (v.ndim - 1))) for k, v in cloud.items()}
    for radius in (34.0, 39.0, 41.0):
        new = hold.resurface({**fog, "x": (n * radius).astype("f4")})
        assert new["x"].dtype == cloud["x"].dtype and len(new["q"]) == len(new["x"])
        left = new["x"][len(cloud["x"]) :]
        assert (left[:, 1] / radius > 0.5).all()
    # What is far in may be the other side of the subject, like hair on its back.
    for radius in (48.0, 10.0):
        new = hold.resurface({**fog, "x": (n * radius).astype("f4")})
        assert len(new["x"]) == len(cloud["x"]) + len(n)
    for bad in ({"band": 4.0}, {"thickness": 0}, {"every": 0}):
        with pytest.raises(ValueError, match="Invalid limits"):
            SurfaceHold(surface, device="cpu", **bad)
    with pytest.raises(ValueError, match="too uncertain"):
        SurfaceHold(surface, spread=0.1, device="cpu")


def test_a_frame_that_misses_a_part_has_no_say_there(monkeypatch):
    """The surface fills columns 10 to 30. The second frame shows skin only up to 20."""
    claimed = torch.zeros(48, 48)
    claimed[:, 10:30] = 1
    monkeypatch.setattr(
        surface_hold, "sheet", lambda *a, **k: lambda W, K, shape: (claimed.expand(len(W), 1, *shape), None)
    )
    frames = np.full((2, 48, 48, 3), 40, "u1")
    frames[0, :, 10:30] = 180
    frames[1, :, 10:20] = 180
    frames[1, 24, 14] = 40  # a dark speck of the subject itself
    eyes = np.stack([np.eye(4)] * 2), np.stack([np.eye(3)] * 2)
    hold = SurfaceHold(sphere(2000), device="cpu").witness(*eyes, frames, (40 / 255,) * 3, edge=2)
    first, second = hold.ignored(0), hold.ignored(1)
    assert not first.any()
    assert second[:, 20:30].all() and not second[:, 10:18].any() and not second[:, 30:].any()
    image = torch.full((48, 48, 3), 0.7, requires_grad=True)
    goal = torch.as_tensor(frames[1]).float() / 255
    (hold.fair(1, image, goal) - image).abs().sum().backward()
    assert (image.grad[:, 20:30] == 0).all() and (image.grad[:, 10:18] != 0).all()

    class TrainingOnly:
        shape = frames.shape

        def __len__(self):
            return len(frames)

        def __getitem__(self, key):
            assert np.array_equal(key, [1])
            return frames[key]

    hold.witness(*eyes, TrainingOnly(), (40 / 255,) * 3, ids=[1], edge=2)
    assert not hold.ignored(0).any()
    assert torch.equal(hold.ignored(1), second)
