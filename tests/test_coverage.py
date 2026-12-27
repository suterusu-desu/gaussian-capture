# SPDX-License-Identifier: MIT
"""Occlusion, angle conventions and auditable coverage artifacts on small solids."""

import json

import numpy as np
import pytest

from gaussian_capture import TriangleRays, audit_bundle, audit_cameras, audit_path
from gaussian_capture.cli import main
from gaussian_capture.coverage import _azimuth_span


def _views(yaw, tilt=0):
    a, b = np.deg2rad(np.broadcast_arrays(yaw, tilt))
    w = np.repeat(np.eye(4)[None], len(a), axis=0)
    right = np.stack((np.cos(a), np.zeros_like(a), np.sin(a)), 1)
    f = np.stack((-np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)), 1)
    w[:, :3, :3] = np.stack((right, np.cross(f, right), f), 1)
    w[:, 2, 3] = 10.0
    return (
        w,
        np.array([[25.0, 0.0, 16.0], [0.0, 25.0, 16.0], [0.0, 0.0, 1.0]]),
        (32, 32),
    )


def _plate():
    return np.array([[-1.0, -1.0, 0.0], [0.0, 2.0, 0.0], [1.0, -1.0, 0.0]]), np.array(
        [[0, 1, 2]]
    )


@pytest.mark.parametrize("backend", ["numpy", "embree"])
def test_open_segment_visibility_and_euclidean_ray_distance(backend):
    if backend == "embree":
        pytest.importorskip("embreex")
    v, f = _plate()
    pts = np.concatenate([v + [0, 0, i] for i in range(16)])
    faces = np.concatenate([f + 3 * i for i in range(16)])
    r = TriangleRays(pts, faces, backend)
    ids, depth = r.first_hit([0, 0, -10], [[0, 0, 7], [4, 2, 1], [0, 0, -1]])
    np.testing.assert_array_equal(ids, [0, -1, -1])
    np.testing.assert_allclose(depth, [10, np.inf, np.inf], atol=2.0e-5)
    ids, depth = r.first_hit([[0, 0, 18], [0, 0, 0.4]], [[0, 0, -1], [0, 0, -3]])
    np.testing.assert_array_equal(ids, [15, 0])
    np.testing.assert_allclose(depth, [3.0, 0.4], atol=2.0e-5)
    visible = r.visible(
        [0, 0, -10], [[0, 0, -10], [0, 0, -1], [0, 0, 0], [0, 0, 1], [0, 0, 15]]
    )
    np.testing.assert_array_equal(visible, [True, True, True, False, False])
    assert r.visible([0, 1, 0], np.empty((0, 3))).shape == (0,)


def test_first_hit_rejects_bad_geometry_and_zero_directions():
    v, f = _plate()
    for bad in (f.astype(float), f - 1, f + 1, np.zeros((0, 3), int)):
        with pytest.raises(ValueError, match="triangle"):
            TriangleRays(v, bad, "numpy")
    r = TriangleRays(v, f, "numpy")
    with pytest.raises(ValueError, match="nonzero"):
        r.first_hit([0, 0, 0], [[0, 0, 0]])
    with pytest.raises(ValueError, match="finite"):
        r.visible([np.nan, 0, 0], v)


def test_triangle_support_accounts_for_occlusion_winding_area_and_clipping():
    v, f = _plate()
    pts = np.concatenate([v, 0.5 * v + [0, 0, 1], v + [20, 0, 0]])
    faces = np.concatenate([f, f + 3, f + 6])
    masks = {
        "front": np.array([True, False, False]),
        "pair": np.array([True, True, False]),
    }
    result = audit_cameras(*_views([0]), pts, faces, regions=masks, backend="numpy")
    np.testing.assert_array_equal(result.visibility[:, 0], [True, False, False])
    np.testing.assert_array_equal(result.metrics["eligible"], [1, 1, 0])
    assert result.summary["regions"]["pair"]["unseen"] == pytest.approx(0.2)
    assert result.summary["regions"]["all"]["unseen"] == pytest.approx(5 / 9)
    assert result.summary["regions"]["front"]["unseen"] == 0.0
    back = audit_cameras(*_views([0]), v, f[:, ::-1], backend="numpy")
    assert not back.visibility.any()
    with pytest.raises(ValueError, match="Degenerate"):
        audit_cameras(*_views([0]), v, np.array([[0, 0, 2]]))
    with pytest.raises(ValueError, match="mask"):
        audit_cameras(*_views([0]), v, f, regions={"empty": np.zeros(1, bool)})


def test_nearly_opposite_directions_do_not_imply_good_triangulation():
    v, f = _plate()
    d = audit_cameras(*_views([-70, 70]), v, f, backend="numpy")
    assert d.metrics["angular_span_deg"][0] == pytest.approx(140.0)
    assert d.metrics["parallax_deg"][0] == pytest.approx(40.0)
    assert d.metrics["elevation_gap_deg"][0] == pytest.approx(80.0)
    n = audit_cameras(*_views([0, 76]), v, f, max_incidence=75, backend="numpy")
    assert n.metrics["observations"].tolist() == [1]
    assert n.metrics["parallax_deg"][0] == 0.0


def test_elevation_and_off_axis_coverage_are_independent():
    v, f = _plate()
    d = audit_cameras(
        *_views([0, 0, 0, 45], [-30, 0, 30, -30]),
        v,
        f,
        takes=["up", "turn", "up", "low"],
        train=[2, 0, 1],
        backend="numpy",
    )
    assert d.camera_ids.tolist() == [2, 0, 1]
    assert d.take_ids.tolist() == ["up", "up", "turn"]
    assert d.metrics["take_count"][0] == 2
    assert d.metrics["elevation_span_deg"][0] == pytest.approx(60.0)
    assert d.metrics["elevation_gap_deg"][0] == pytest.approx(50.0)
    assert d.metrics["low_views"][0] == d.metrics["high_views"][0] == 1
    assert d.metrics["low_azimuth_span_deg"][0] == 0.0
    both = audit_cameras(*_views([0, 0, 0, 45], [-30, 0, 30, -30]), v, f)
    assert both.metrics["low_azimuth_span_deg"][0] == pytest.approx(45.0)
    assert both.summary["regions"]["all"]["narrow_low_azimuth"] == 0.0
    np.testing.assert_allclose(
        _azimuth_span(
            np.array([[-179.0, 179.0, 0.0], [20.0, 44.0, 0.0]]),
            np.array([[1, 1, 0], [0, 0, 0]], bool),
        ),
        [2.0, 0.0],
    )


def test_point_proxy_filters_centers_and_reports_approximation():
    w, k, res = _views([0])
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, -11.0]])
    d = audit_cameras(w, k, res, x)
    assert d.summary["method"] == "point-center-proxy"
    assert d.summary["weighting"] == "sample count"
    assert d.metrics["observations"].tolist() == [1, 0, 1, 0]
    assert np.isnan(d.metrics["best_incidence_deg"]).all()
    assert audit_cameras(w, k, res, x, max_samples=2).metrics[
        "sample_ids"
    ].tolist() == [0, 3]
    with pytest.raises(ValueError, match="positive"):
        audit_cameras(w, k, res, x, max_samples=0)


def test_cli_geometric_audit_train_default_and_all_opt_in(tmp_path, capsys):
    w, k, res = _views([0, 5, 10, 15], [-20, 0, 25, 0])
    scene = tmp_path / "scene.npz"
    surface = tmp_path / "plate.npz"
    dest = tmp_path / "report" / "audit.npz"
    summary = dest.with_suffix(".json")
    v, f = _plate()
    np.savez(scene, W=w, K=k, train=[2, 0, 1], val=[3], take_ids=[100, 2, 7, 3])
    np.savez(
        surface, vertices=v, triangles=f, region_names=["patch"], region_masks=[[True]]
    )
    with pytest.raises(ValueError, match="resolution"):
        audit_path(scene, surface)
    argv = [
        "audit",
        str(scene),
        "--surface",
        str(surface),
        "--resolution",
        "32",
        "32",
        "--out",
        str(dest),
        "--json",
        str(summary),
        "--backend",
        "numpy",
    ]
    assert main(argv) == 0
    data = json.loads(capsys.readouterr().out)
    assert data == json.loads(summary.read_text())
    with np.load(dest, allow_pickle=False) as archive:
        assert data == json.loads(str(archive["summary"]))
        assert archive["region_names"].tolist() == ["all", "patch"]
        assert archive["visibility"].shape == (1, 3)
        assert archive["camera_ids"].tolist() == [2, 0, 1]
    assert data["views"] == 3 and data["split"] == "train"
    assert audit_path(scene, surface, resolution=res, split="all").summary["views"] == 4
    before = dest.read_bytes()
    with pytest.raises(SystemExit):
        main(argv)
    assert before == dest.read_bytes()


def test_audit_validates_split_calibration_and_declared_surface(tmp_path):
    w, k, res = _views([0, 10])
    src = tmp_path / "cameras.npz"
    v, f = _plate()
    np.savez(src, W=w, K=k, resolution=res, train=[1], val=[1], xyz=v)
    with pytest.raises(ValueError, match="overlap"):
        audit_path(src)
    with pytest.raises(ValueError, match="differs"):
        audit_path(src, resolution=(32, 64))
    assert audit_path(src, split="all").summary["views"] == 2
    w[1, 0, 0] = 2.0
    with pytest.raises(ValueError, match="rigid"):
        audit_cameras(w, k, res, v, f)
    assert audit_cameras(w, k, res, v, f, train=[0]).summary["views"] == 1
    np.savez(src, W=w[:1], K=k, resolution=res)
    with pytest.raises(ValueError, match="surface"):
        audit_path(src)
    surface = tmp_path / "bad.npz"
    np.savez(surface, vertices=v, triangles=f, region_masks=np.ones((1, 1), bool))
    with pytest.raises(ValueError, match="region_names"):
        audit_path(src, surface)


def test_audit_bundle_uses_registered_up_and_rejects_reserved_subsets():
    from types import SimpleNamespace

    w, k, res = _views([0, 0], [-30, 30])
    v, f = _plate()
    bundle = SimpleNamespace(
        W=w,
        K=k,
        resolution=res,
        take_ids=[10, 20],
        num_views=2,
        splits={"train": [0], "val": [1]},
        world_up=[0, 1, 0],
    )
    result = audit_bundle(bundle, v, f)
    assert result.elevation_deg.tolist() == pytest.approx([30.0])
    with pytest.raises(ValueError, match="reserved"):
        audit_bundle(bundle, v, f, train=[1])
