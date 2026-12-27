# SPDX-License-Identifier: MIT
from dataclasses import replace

import numpy as np
import pytest

from gaussian_capture.relight.olat.reflectance import Reflectance, scale


def sample():
    pts = np.array([[0, 0.0, 0], [1.0, 0.0, 0], [1.0, 1.0, 0]])
    return Reflectance(
        np.tile([0.0, 0.0, 1.0], (3, 1)),
        np.array([1.0, 1.0, 0.05]),
        np.array([[0.8, 0.4, 0.2], [0.4, 0.2, 0.1], [1.0, 1.0, 1.0]]),
        np.array([0.02, 0.04, 0.03]),
        np.array([0.3, 0.55, 0.9]),
        np.array([1.0, 0.5, 0.05]),
        np.arange(3),
        pts,
    )


def test_observed_vertex_correspondence(tmp_path):
    ref = sample()
    path = tmp_path / "measured.npz"
    ref.save(path)
    got = Reflectance.load(path)
    with pytest.raises(FileExistsError):
        ref.save(path)
    points = np.vstack([got.points, [1.0, 1.0, 1.0]])
    v = got.on_vertices(points)
    assert np.all(v.material_confidence[2:] == 0)
    assert np.all(v.roughness[2:] == 0)
    q = got.sample(
        points,
        np.array([[0, 1, 2], [0, 2, 3]]),
        np.array([[0.3, 0.6, 0.1], [0.0, 0.3, 0.7]]),
    )
    np.testing.assert_allclose(q.albedo[0], [0.6, 0.3, 0.15])
    np.testing.assert_allclose(q.normals[0], [0.0, 0.0, 1.0])
    assert q.material_confidence[0] == pytest.approx(0.6)
    assert q.specular[0] == pytest.approx(0.03)
    assert np.all(q.albedo[1] == 0)
    with pytest.raises(ValueError, match="locations"):
        got.on_vertices(points + 0.01)
    with pytest.raises(ValueError, match="barycentric"):
        got.sample(points, np.array([[0, 1, 2]]), np.array([[-0.3, 0.5, 0.8]]))
    with pytest.raises(ValueError, match="triangle"):
        got.sample(points, np.array([[0, -1, 2]]), np.array([[0.3, 0.5, 0.2]]))
    with pytest.raises(ValueError, match="confidence"):
        got.on_vertices(points, minimum=0.0)


def test_material_does_not_silently_flip_the_normal():
    ref = sample()
    mix = replace(ref, normals=np.array([[0.0, 0.0, 1], [0.0, 0.0, -1], [0.0, 0.0, 1]]))
    val = mix.sample(mix.points, np.array([[0, 1, 2]]), np.array([[0.5, 0.5, 0.0]]))
    assert val.confidence.item() == 0 and not np.any(val.normals)
    with pytest.raises(ValueError):
        replace(ref, material_confidence=np.ones(3))
    with pytest.raises(ValueError):
        replace(ref, indices=np.array([1, 2, 1]))
    with pytest.raises(ValueError):
        replace(ref, albedo=np.full((3, 3), np.nan))


def test_power_scale_robust_to_a_glint_and_deep_shadow():
    reference = np.tile([0.22, 0.1, 0.09], (55, 1))
    observed = reference / 2.1
    observed[:6] = 0.85
    observed[6:12] = 0.006
    c = np.ones(len(reference))
    assert scale(reference, observed, c) == pytest.approx(2.1, abs=0.005)
    with pytest.raises(ValueError, match="few"):
        scale(reference, observed, c * 0.0)
    with pytest.raises(ValueError):
        scale(reference, observed, c * np.nan)
