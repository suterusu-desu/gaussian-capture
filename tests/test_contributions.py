import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gaussian_capture.contributions import PinholeTrace


def inputs(z=(4.0, 2.0)):
    n = len(z)
    return {
        "means": np.column_stack([np.zeros(n), np.zeros(n), z]),
        "quats": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        "scales": np.ones((n, 3)),
        "opacities": np.full(n, 0.5),
        "view": np.eye(4),
        "intrinsics": np.array([[8.0, 0.0, 8.5], [0.0, 8.0, 7.5], [0.0, 0.0, 1.0]]),
        "eps2d": 0.1,
    }


def test_occlusion_and_visible_feature_weights():
    geom = inputs()
    sample = PinholeTrace(**geom).pixel(8, 7)
    assert sample.indices.tolist() == [1, 0]
    np.testing.assert_allclose(sample.alpha, [0.5, 0.5])
    np.testing.assert_allclose(sample.weights, [0.5, 0.25])
    assert sample.opacity == pytest.approx(0.75)
    assert sample.composite([1.0, 2.0]) == pytest.approx(1.25)
    rgb = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(sample.composite(rgb, [0, 0, 1]), [0.5, 0.25, 0.25])
    np.testing.assert_allclose(
        sample.composite_sh(rgb, np.zeros((2, 15, 3)), [0, 0, 1]), [0.5, 0.25, 0.25]
    )


def test_depth_alpha_and_background_handling():
    geom = inputs((-2.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
    geom["opacities"][3] = 0.002
    geom["opacities"][4:] = 1.0
    t = PinholeTrace(**geom, near_plane=1.0, far_plane=5.0)
    # First visible high-opacity sample leaves .001 transmission.
    # Adding the next would cross the rasterizer's early-out threshold.
    v = t.pixel(8, 7)
    assert v.indices.tolist() == [4]
    assert v.opacity == pytest.approx(0.999)
    v = t.pixel(100, 100)
    assert not len(v.indices)
    assert v.opacity == 0.0
    np.testing.assert_allclose(v.composite(np.ones((7, 3)), 0.125), [0.125] * 3)
    v = PinholeTrace(**inputs((0.0, -1.0))).pixel(8, 7)
    np.testing.assert_allclose(
        v.composite_sh(np.zeros((2, 3)), np.zeros((2, 8, 3)), 0.2), [0.2] * 3
    )


def test_projection_uses_both_rows_of_the_depth_derivative():
    g = inputs((4.0,))
    g["means"][0] = [1.3, 1.7, 4.0]
    g["scales"][0] = [0.8, 0.4, 0.95]
    q = Rotation.from_euler("xyz", [29.0, 7.0, -36.0], degrees=True)
    g["quats"][0] = q.as_quat()[[3, 0, 1, 2]]
    g["view"][:3, :3] = Rotation.from_euler("yx", [-0.08, 0.07]).as_matrix()
    g["view"][:3, 3] = [0.2, 0.3, 0.6]
    g["intrinsics"][1, 1] = 11.0

    def project(x):
        p = g["intrinsics"] @ (g["view"][:3, :3] @ x + g["view"][:3, 3])
        return p[:2] / p[2]

    point = g["means"][0]
    b = q.as_matrix() @ np.diag(g["scales"][0])
    step = 1e-5
    jac = np.array(
        [
            (project(point + step * axis) - project(point - step * axis)) / (2 * step)
            for axis in b.T
        ]
    )
    cov = jac.T @ jac + np.eye(2) * g["eps2d"]
    sample = PinholeTrace(**g).pixel(11, 12)
    uv = project(point) - [11.5, 12.5]
    expected = 0.5 * np.exp(-0.5 * uv @ np.linalg.solve(cov, uv))
    assert sample.opacity == pytest.approx(expected, rel=2e-5)


def test_harmonics_use_camera_to_primitive_rays():
    g = inputs((4.0,))
    g["view"][:3, 3] = [1.0, 0.0, 0.0]
    hit = PinholeTrace(**g).pixel(10, 7)
    c = np.full((1, 3), 0.6)
    coefficients = np.eye(3)[None]
    # The first three real basis functions are proportional to [-y, z, -x].
    expected = 0.6 + np.sqrt(3 / (4 * np.pi)) * np.array([0.0, 4.0, -1.0]) / np.sqrt(17)
    np.testing.assert_allclose(hit.shaded_rgb(c, coefficients)[0], expected, atol=1e-7)
    np.testing.assert_allclose(
        hit.composite_sh(c, coefficients), expected * 0.5, atol=1e-7
    )
    np.testing.assert_allclose(hit.composite_sh(c * 0, coefficients * 0), [0.0] * 3)


def test_ties_and_scalar_opacity_column():
    g = inputs((2.0, 2.0))
    g["opacities"] = g["opacities"][:, None]
    assert PinholeTrace(**g).pixel(8, 7).indices.tolist() == [0, 1]


def test_invalid_input_fails_before_attribution():
    g = inputs()
    for key, value in [
        ("means", [1, 2, 3]),
        ("quats", np.zeros((2, 4))),
        ("scales", np.zeros((2, 3))),
        ("opacities", [1.1, 0.8]),
        ("eps2d", 0.0),
        ("intrinsics", np.zeros((3, 3))),
        ("view", np.zeros((4, 4))),
        ("near_plane", -1.0),
    ]:
        with pytest.raises(ValueError):
            PinholeTrace(**(g | {key: value}))
    cam = PinholeTrace(**g)
    with pytest.raises(ValueError):
        cam.pixel(8, -1)
    p = cam.pixel(8, 7)
    with pytest.raises(ValueError):
        p.composite([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        p.composite([np.nan, 0.0])
    with pytest.raises(ValueError):
        p.composite([[1.0], [2.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        p.composite_sh(np.zeros((2, 3)), np.zeros((2, 4, 3)))
