"""Intentional failure controls for independent rigid-capture evidence."""

import numpy as np
import pytest

from gaussian_capture.drift import (
    fit_lens,
    fit_pose,
    loop_closure,
    projection_errors,
    ring_support,
    silhouette_errors,
    triangulate_tracks,
)


def orbit(count=12, n=24):
    a = np.arange(count) * 2 * np.pi / count
    b = np.radians(-30.0)
    z = np.stack(
        (-np.sin(a) * np.cos(b), np.full_like(a, np.sin(b)), np.cos(a) * np.cos(b)),
        axis=1,
    )
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    w = np.tile(np.eye(4), (count, 1, 1))
    w[:, :3, :3] = np.stack((x, np.cross(z, x), z), 1)
    w[:, 2, 3] = 600.0
    k = np.array([[1200.0, 0.0, 360.0], [0.0, 1170.0, 355.0], [0.0, 0.0, 1.0]])
    world = np.random.default_rng(19).uniform(-90, 90, (n, 3))
    p = (world @ w[:, :3, :3].transpose(0, 2, 1) + w[:, None, :3, 3]) @ k.T
    return w, k, world, p[:, :, :2] / p[:, :, 2:]


def test_fixed_projection_and_closure_subtract_the_real_last_step():
    w, k, world, xy = orbit()
    assert np.linalg.norm(xy[-1] - xy[0], axis=1).mean() > 20
    assert np.max(loop_closure(w, k, world, xy)) < 1e-9
    xy[-1, 1] += [3, 4]
    xy[0, 2] = np.nan
    err = projection_errors(w[:, :3], np.tile(k, (len(w), 1, 1)), world, xy)
    assert err[-1, 1] == pytest.approx(5) and np.isnan(err[0, 2])
    seam = loop_closure(w, k, world, xy)
    assert seam[1] == pytest.approx(5) and np.isnan(seam[2])
    w[2, 2, 3] = -500
    assert np.isinf(projection_errors(w, k, world, xy)[2]).all()


def test_triangulation_rejects_missing_parallel_and_inconsistent_tracks():
    w, k, world, xy = orbit()
    xy[1:, 0] = np.nan
    xy[0, 1, 0] += 8.0
    tri = triangulate_tracks(w, k, xy)
    assert tri["observations"][0] == 1
    assert tri["max_error_px"][1] > 2
    assert not tri["valid"][:2].any()
    assert np.isnan(tri["points"][:2]).all()
    np.testing.assert_allclose(tri["points"][2:], world[2:], atol=1e-9)
    pair = triangulate_tracks(w[[0, 0]], k, xy[[0, 0]])
    assert not pair["valid"].any()
    seen = xy[:2].copy()
    weak = triangulate_tracks(w[:2], k, seen, min_parallax_deg=60)
    assert not weak["valid"].any()
    opposite = w[[0, 0]].copy()
    opposite[1, :3, :3] = np.diag([-1, 1, -1]) @ opposite[0, :3, :3]
    center = np.tile(k[:2, 2], (2, 1, 1))
    assert not triangulate_tracks(opposite, k, center)["valid"][0]


def test_silhouette_tail_does_not_create_an_edge_from_support():
    observed = np.zeros((100, 100), bool)
    observed[10:90, 20:80] = True
    shifted = np.roll(observed, 4, axis=1)
    result = silhouette_errors(observed, shifted)
    assert result["contour_p95_px"] == 4
    assert result["iou"] == pytest.approx(56 / 64)
    short = observed.copy()
    short[70:] = False
    assert silhouette_errors(observed, short)["contour_p95_px"] > 10
    keep = np.indices(short.shape)[0] < 65
    same = silhouette_errors(observed, short, keep)
    assert same["iou"] == 1 and same["contour_p95_px"] == 0
    with pytest.raises(ValueError, match="comparable"):
        silhouette_errors(observed, short, observed & ~short)
    with pytest.raises(ValueError, match="binary"):
        silhouette_errors(observed.astype(float) * 0.3, short)


def test_ordered_orbit_coverage_does_not_bridge_a_missing_sector():
    w, *_ = orbit(count=120)
    keep = np.ones(len(w), bool)
    stats = ring_support(w, keep)
    assert stats["largest_gap_deg"] == pytest.approx(3)
    assert abs(stats["travel_deg"]) == pytest.approx(357)
    assert stats["coverage_deg"] == pytest.approx(357)
    np.testing.assert_allclose(stats["elevation_deg"], -30)
    keep[66:77] = False
    w[~keep] = np.nan
    stats = ring_support(w, keep)
    assert stats["longest_failure"] == 11
    assert stats["largest_gap_deg"] == pytest.approx(36)
    assert stats["coverage_deg"] == pytest.approx(324)


def test_held_rows_do_not_change_fitted_lens_or_training_pose():
    pytest.importorskip("cv2")
    w, k, world, xy = orbit()
    fit = np.arange(1, len(w) - 1)
    xy[0] += 23.0
    xy[-1] = np.nan
    xy[1:4, 2:5] = np.nan
    prior = k.copy()
    prior[[0, 1], [0, 1]] *= 0.87
    result = fit_lens(world, xy, prior, fit)
    assert result["focal_px"] == pytest.approx(k[0, 0], rel=2e-5)
    assert result["half_disagreement"] < 1e-4
    assert result["calibration_error"] > 0.1
    assert result["sensitivity_px"] > 0.1
    assert result["identifiable"]
    assert not result["bound_hit"]
    pred = fit_pose(world, xy[2], k)
    np.testing.assert_allclose(pred, w[2], atol=1e-5)


def test_inconsistent_focal_halves_or_unobservable_flat_plane():
    pytest.importorskip("cv2")
    w, k, world, xy = orbit()
    xy[6:] = 1.15 * (xy[6:] - k[:2, 2]) + k[:2, 2]
    report = fit_lens(world, xy, k, range(len(w)))
    assert report["half_disagreement"] > 0.1
    world[:, 2] = 0.0
    image = world[:, :2] * np.diag(k)[:2] / 600.0 + k[:2, 2]
    report = fit_lens(world, np.tile(image, (8, 1, 1)), k, range(8))
    assert not report["identifiable"]
    assert report["sensitivity_px"] < 1e-4


def test_degenerate_and_malformed_inputs_fail():
    w, k, world, xy = orbit()
    with pytest.raises(ValueError, match="six"):
        fit_pose(world[:5], xy[0, :5], k)
    with pytest.raises(ValueError, match="collinear"):
        fit_pose(np.arange(world.size).reshape(-1, 3), xy[1], k)
    with pytest.raises(ValueError, match="distinct"):
        fit_lens(world, xy, k, [1, 1, 2, 3])
    with pytest.raises(ValueError, match="parallax"):
        triangulate_tracks(w, k, xy, min_parallax_deg=0)
    xy[0, 3, 0] = np.nan
    with pytest.raises(ValueError, match="pair"):
        projection_errors(w, k, world, xy)
    w[0, 0, 0] *= -1
    with pytest.raises(ValueError, match="rigid"):
        projection_errors(w, k, world, xy)
