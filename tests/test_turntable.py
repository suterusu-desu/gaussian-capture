import numpy as np
import pytest

from gaussian_capture.orbits import WORLD_UP
from gaussian_capture.turntable import turned_cameras


def look(eye, target):
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, WORLD_UP)
    x /= np.linalg.norm(x)
    w = np.eye(4)
    w[:3, :3] = np.stack((x, np.cross(z, x), z))
    w[:3, 3] = -w[:3, :3] @ eye
    return w


def test_views_turn_around_the_target_and_keep_the_reference():
    target = np.array([4.0, -7.0, 12.0])
    camera = look(np.array([60.0, -90.0, -800.0]), target)
    views = turned_cameras(camera, target, [-30, 0, 30], [0, 15], up=WORLD_UP)
    assert views.shape == (6, 4, 4)
    np.testing.assert_allclose(views[1], camera, atol=1e-9)
    seen = views[:, :3, :3] @ target + views[:, :3, 3]
    np.testing.assert_allclose(seen, np.tile(seen[1], (6, 1)), atol=1e-9)
    np.testing.assert_allclose(np.linalg.det(views[:, :3, :3]), 1)
    eyes = -np.einsum("nji,nj->ni", views[:, :3, :3], views[:, :3, 3]) - target
    # The right of the reference picture, and up, are positive.
    side = (eyes - eyes[1]) @ camera[0, :3]
    assert side[0] < -100 and side[2] > 100
    assert ((eyes[3:] - eyes[:3]) @ np.array(WORLD_UP) > 100).all()
    level = [np.degrees(np.arccos(e @ eyes[1] / (e @ e))) for e in eyes[:3]]
    assert 29 < level[0] < 30.1 and abs(level[0] - level[2]) < 1e-9
    with pytest.raises(ValueError, match="above or below"):
        turned_cameras(camera, target, [0], [88], up=WORLD_UP)
