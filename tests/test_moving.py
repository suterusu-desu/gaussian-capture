"""Moving a capture onto another one, with analytic pictures and a lumpy ball."""

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from gaussian_capture.bundle import read_bundle, write_bundle
from gaussian_capture.contributions import _real_harmonics
from gaussian_capture.moving import Similarity, match, move_bundle, turned
from gaussian_capture.stills import CalibratedStill
from gaussian_capture.surface import Surface

TURN = Rotation.from_rotvec([0.05, -0.12, 0.04]).as_matrix()
CHANGE = Similarity(1.04, TURN, np.array([6.0, -9.0, 4.0]))


def lumpy(count, seed, hair=0.0):
    """A ball with a nose and dents. `hair` lifts its upper half."""
    ray = np.random.default_rng(seed).normal(size=(count, 3))
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)

    def radius(v):
        wave = 5 * np.sin(5 * v[:, 0]) * np.cos(4 * v[:, 1]) + 4 * np.sin(6 * v[:, 2])
        nose = 22 * np.exp(-((v - [0, 0.1, -0.995]) ** 2).sum(1) / 0.03)
        return 90 + wave + nose + hair * np.clip(-3 * v[:, 1] - 0.3, 0, 1)

    x = ray * radius(ray)[:, None]
    a = np.cross(ray, [0.3, 0.9, 0.2])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    sides = []
    for t in (a, np.cross(ray, a)):
        ends = [v / np.linalg.norm(v, axis=1, keepdims=True) for v in (ray + 1e-4 * t, ray - 1e-4 * t)]
        sides.append(ends[0] * radius(ends[0])[:, None] - ends[1] * radius(ends[1])[:, None])
    n = np.cross(*sides)
    n *= np.sign(np.sum(n * ray, 1, keepdims=True)) / np.linalg.norm(n, axis=1, keepdims=True)
    return Surface(x, n, np.full((count, 3), 0.5), np.ones(count), np.full(count, 0.1))


def test_a_bald_capture_finds_its_place_under_hair():
    found, report = match(lumpy(30000, 1), CHANGE.surface(lumpy(30000, 2, hair=25.0)))
    x = lumpy(2000, 3).position
    miss = np.linalg.norm(found.points(x) - CHANGE.points(x), axis=1)
    assert abs(found.scale - CHANGE.scale) < 0.002
    assert miss.max() < 0.4
    assert 0.3 < report["matched"] < 0.9


def test_a_part_that_only_one_capture_has_does_not_mislead():
    """One capture is a whole ball in a frame far away, the other only its front."""
    part = CHANGE.surface(lumpy(40000, 2))
    part = part.take(part.position[:, 2] < -30)
    found, _ = match(lumpy(30000, 1), part)
    x = lumpy(4000, 3).position
    x = x[x[:, 2] < -30]
    assert np.linalg.norm(found.points(x) - CHANGE.points(x), axis=1).max() < 0.4


def test_turned_harmonics_show_the_same_color_from_the_turned_side():
    rng = np.random.default_rng(4)
    old, ray = rng.normal(size=(5, 15, 3)), rng.normal(size=(50, 3))
    before = np.einsum("rk,nkc->nrc", _real_harmonics(ray, 3), old)
    after = np.einsum("rk,nkc->nrc", _real_harmonics(ray @ TURN.T, 3), turned(old, TURN))
    np.testing.assert_allclose(after, before, atol=1e-9)


def test_a_moved_bundle_keeps_every_picture(tmp_path):
    rng = np.random.default_rng(5)
    n = 40
    q = rng.normal(size=(n, 4))
    splats = {
        "x": rng.normal(size=(n, 3)) * 50, "q": q / np.linalg.norm(q, axis=1, keepdims=True),
        "s": rng.uniform(1, 5, (n, 3)), "o": rng.uniform(0.1, 0.9, n), "c": rng.uniform(0, 1, (n, 3)),
        "H": rng.normal(size=(n, 15, 3)),
    }  # fmt: skip
    W = np.repeat(np.eye(4)[None], 3, 0)
    W[:, :3, :3] = [Rotation.from_rotvec([0, a, 0]).as_matrix() for a in (0, 0.7, 1.4)]
    W[:, 2, 3] = 800
    K = np.repeat(np.array([[900.0, 0, 64], [0, 900, 64], [0, 0, 1]])[None], 3, 0)
    still = CalibratedStill("front", tmp_path / "a.png", (128, 128), W[1], K[1])
    Image.new("RGB", (128, 128)).save(still.image)
    source = write_bundle(
        tmp_path / "a", W=W, K=K, resolution=(128, 128), splats=splats, stills=[still],
        points_mm=splats["x"], metadata={"max_radius_mm": 100.0, "world_up": [0.0, -1.0, 0.0]},
        export_ply=False,
    )  # fmt: skip
    a, b = read_bundle(source), read_bundle(move_bundle(source, tmp_path / "b", CHANGE))

    def shape(bundle, w):
        """Pixels and projected covariance, in units that ignore the scale."""
        turn = w[:3, :3] @ Rotation.from_quat(bundle.splats["q"], scalar_first=True).as_matrix()
        x = bundle.splats["x"] @ w[:3, :3].T + w[:3, 3]
        half = turn * bundle.splats["s"][:, None]
        return x[:, :2] / x[:, 2:], half @ half.transpose(0, 2, 1) / x[:, 2, None, None] ** 2

    for i in range(3):
        for one, other in zip(shape(a, a.W[i]), shape(b, b.W[i]), strict=True):
            np.testing.assert_allclose(one, other, atol=2e-6)
    np.testing.assert_allclose(shape(b, b.stills[0].W)[0], shape(b, b.W[1])[0], atol=2e-6)
    assert np.isclose(b.manifest["metadata"]["max_radius_mm"], 104.0)
    np.testing.assert_allclose(b.world_up, TURN @ [0, -1, 0], atol=1e-6)
