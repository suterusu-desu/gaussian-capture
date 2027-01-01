"""CPU checks of the surface measurement, on synthetic textured ellipsoids."""

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree
from test_dense_registration import RADII, _orbit, _photo

from gaussian_capture.cli import main
from gaussian_capture.surface import (
    Surface,
    beside_jump,
    calibrate,
    crossings,
    fuse,
    gather,
    limits,
    measure,
    nearby,
    overshoot,
    rims,
)

SIZE, FOCAL = 200, 1300.0


def _capture(count=14, step=0.12):
    angles = (np.arange(count) - (count - 1) / 2) * step
    W = _orbit(np.tile(angles, 2), np.repeat([-0.12, 0.14], count))
    K = torch.tensor([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1.0]])
    images, depth = zip(*(_photo(w, FOCAL, SIZE) for w in W), strict=True)
    return W, K.double().expand(len(W), 3, 3), np.stack(images), torch.stack(depth)


def _miss(points):
    """First-order signed distance to the ellipsoid."""
    level = np.linalg.norm(points / RADII, axis=1)
    slope = np.linalg.norm(points / RADII**2, axis=1) / level
    return (level - 1) / slope


def _maps(W, K, depth, fat=0.0, empty=None):
    for i, (w, k, z) in enumerate(zip(W, K, depth, strict=True)):
        seen = z.isfinite()
        color = torch.full((*z.shape, 3), 0.4)
        aside = torch.zeros_like(z) if empty is None else empty[i]
        yield w, k, (z.nan_to_num(9e3) - fat).float(), seen.float(), color, aside


def test_depth_maps_average_to_the_surface():
    W, K, _, depth = _capture()
    box = -RADII - 6, RADII + 6
    volume = fuse(_maps(W, K, depth), *box, voxel=3.0, band=9.0, device="cpu")
    found = crossings(*volume)
    miss = _miss(found.position)
    assert len(found) > 2000
    assert np.abs(miss).max() < 0.8 and abs(np.median(miss)) < 0.15
    outward = found.position / RADII**2
    outward /= np.linalg.norm(outward, axis=1)[:, None]
    assert ((outward * found.normal).sum(1) > 0.97).mean() > 0.98


def test_surface_stays_inside_the_outlines():
    from scipy.ndimage import distance_transform_edt

    W, K, _, depth = _capture()
    outside = np.stack([distance_transform_edt(~z.isfinite().numpy()) for z in depth])
    outside = torch.as_tensor(outside)
    box = -RADII - 9, RADII + 9
    options = {"voxel": 3.0, "band": 9.0, "device": "cpu"}
    fat = crossings(*fuse(_maps(W, K, depth, 4.0), *box, **options))
    cut = crossings(*fuse(_maps(W, K, depth, 4.0, outside), *box, **options))
    assert np.median(_miss(fat.position)) > 2.5
    # The side of the head is an outline in some views, its front in none.
    height = abs(cut.position[:, 1]) > 90
    assert np.percentile(_miss(cut.position[height]), 90) < 0.75 * 3.0
    # One picture of another shape cannot carve the surface that the rest see.
    other = torch.zeros_like(outside)
    other[3] = 50.0
    same = crossings(*fuse(_maps(W, K, depth, 0.0, other), *box, **options))
    assert abs(np.median(_miss(same.position))) < 0.15


def test_outline_points_are_exact_even_where_the_average_is_not():
    W, K, images, depth = _capture()
    box = -RADII - 6, RADII + 6
    # The averaged depth lies 1.5 mm too deep everywhere.
    volume, bound, start, voxel = fuse(
        _maps(W, K, depth, -1.5), *box, voxel=3.0, band=9.0, device="cpu"
    )
    rows = np.concatenate(
        [
            rims(images[i], W[i], K[i], np.isfinite(depth[i].numpy()), volume, start, 3)
            for i in range(len(W))
        ]
    )
    miss = _miss(rows[:, :3])
    # One pixel covers 1.15 mm, and the picture has hard pixel steps.
    assert len(rows) > 2000 and abs(np.median(miss)) < 0.15
    assert np.percentile(abs(miss), 90) < 0.8
    rim = gather(rows, cell=3.0)
    assert np.percentile(abs(_miss(rim.position)), 90) < 0.5
    deep = crossings(volume, bound, start, voxel)
    fixed = calibrate(deep, rim, reach=60, width=30)
    assert np.median(_miss(deep.position)) < -0.9
    assert np.median(abs(_miss(fixed.position))) < 0.45


def test_outlines_correct_an_average_that_is_far_off():
    from scipy.ndimage import distance_transform_edt

    W, K, images, depth = _capture()
    inside = [np.isfinite(z.numpy()) for z in depth]
    outside = torch.as_tensor(np.stack([distance_transform_edt(~m) for m in inside]))
    box = -RADII - 9, RADII + 9
    maps = _maps(W, K, depth, -5.0, outside)
    volume, bound, start, voxel = fuse(maps, *box, voxel=3.0, band=9.0, device="cpu")

    def touches(**options):
        views = zip(images, W, K, inside, strict=True)
        return np.concatenate([rims(*v, volume, start, 3, **options) for v in views])

    rows = touches(hull=bound)
    assert len(touches()) < 0.1 * len(rows)
    assert np.percentile(abs(_miss(rows[:, :3])), 90) < 1.0
    rim, deep = gather(rows, cell=3.0), crossings(volume, bound, start, voxel)
    fixed = calibrate(deep, rim, reach=60, width=30)
    near = cKDTree(rim.position).query(deep.position)[0] < 10
    assert near.mean() > 0.5  # the cameras stand on an arc and see few outlines in front
    assert np.median(_miss(deep.position[near])) < -3.0
    assert np.median(abs(_miss(fixed.position[near]))) < 0.7


def test_outlines_limit_the_surface_where_nothing_was_measured():
    from scipy.ndimage import distance_transform_edt

    W, K, _, depth = _capture()
    outside = np.stack([distance_transform_edt(~z.isfinite().numpy()) for z in depth])
    blind = [z.clone() for z in depth]
    for z in blind:
        z[: len(z) * 2 // 5] = torch.inf  # no view measures the top of the head
    maps = _maps(W, K, blind, 0.0, torch.as_tensor(outside))
    box = -RADII - 9, RADII + 9
    volume, bound, start, voxel = fuse(maps, *box, voxel=3.0, band=9.0, device="cpu")
    known = crossings(volume, bound, start, voxel).position
    edge = limits(bound, start, voxel, known, gap=6.0)
    assert len(edge) > 500 and not edge.views.any()
    assert cKDTree(known).query(edge.position)[0].min() > 6.0
    # Outlines never cut into the subject. They are tight only where they touch.
    miss = _miss(edge.position)
    assert miss.min() > -0.5 * voxel
    touched = abs(edge.position[:, 2] + 10) < 40
    assert np.percentile(abs(miss[touched]), 90) < 0.5 * voxel
    outward = edge.position / RADII**2
    outward /= np.linalg.norm(outward, axis=1)[:, None]
    assert np.median((outward * edge.normal).sum(1)[touched]) > 0.95


def test_an_outline_of_another_shape_is_recognized():
    from scipy.ndimage import distance_transform_edt

    W, K, _, depth = _capture()
    outside = np.stack([distance_transform_edt(~z.isfinite().numpy()) for z in depth])
    outside[5] = np.roll(outside[5], 12, 1)
    x = np.random.default_rng(0).normal(size=(4000, 3))
    x = x / np.linalg.norm(x / RADII, axis=1)[:, None]
    cut = overshoot(torch.as_tensor(x), W, K, torch.as_tensor(outside))
    assert cut[5] > 6 and (cut < 2.5).sum() == len(W) - 1


def test_a_part_that_differs_does_not_spoil_the_rest_of_an_outline():
    from scipy.ndimage import distance_transform_edt

    W, K, _, depth = _capture()
    inside = np.stack([z.isfinite().numpy() for z in depth])
    low = inside.any((0, 2)).nonzero()[0][-1] - 25
    inside[5, low:] = False  # one photograph ends higher up
    outside = torch.as_tensor(np.stack([distance_transform_edt(~m) for m in inside]))
    x = np.random.default_rng(0).normal(size=(40000, 3))
    x = torch.as_tensor(x / np.linalg.norm(x / RADII, axis=1)[:, None])
    assert overshoot(x, W, K, outside)[5] > 6
    cut, trust = overshoot(x, W, K, outside, limit=6.0, around=8)
    assert (cut < 2.5).all()
    assert trust[5, : low - 12].all() and not trust[5, low + 10][inside[4, low + 10]].any()
    assert trust[[0, 4, 6]].all()


def test_pixels_beside_a_depth_jump_are_found():
    depth = torch.full((1, 20, 20), 100.0)
    depth[:, :, 10:] = 130.0
    known = torch.ones_like(depth, dtype=torch.bool)
    known[:, 15:] = False
    mask = beside_jump(depth, known, limit=5.0, reach=2)[0]
    assert mask[5, 7:13].all() and not mask[5, :7].any() and not mask[5, 13:].any()
    assert not mask[18].any()


def test_neighbors_surround_each_camera():
    W, *_ = _capture()
    target = nearby(W.numpy(), np.zeros((4, 3)), count=5)
    look = -np.einsum("nji,nj->ni", W[:, :3, :3], W[:, :3, 3])
    look /= np.linalg.norm(look, axis=1)[:, None]
    for i, row in enumerate(target):
        angle = np.degrees(np.arccos(np.clip(look[row] @ look[i], -1, 1)))
        assert ((angle == 0) | ((angle > 3) & (angle < 22))).all()
        assert len(set(row)) > 3
    with pytest.raises(ValueError, match="useful angle"):
        nearby(W.numpy()[[0, -1]], np.zeros((4, 3)))


def test_photographs_give_the_shape(tmp_path):
    W, K, images, _ = _capture()
    x = np.random.default_rng(1).normal(size=(3000, 3))
    x = x / np.linalg.norm(x / RADII, axis=1)[:, None]
    seeds = x + np.random.default_rng(2).normal(size=x.shape)
    depths = []

    def observe(ids, views, grid, sigma, error, count, energy):
        np.testing.assert_array_equal(ids, np.arange(len(images)))
        np.testing.assert_array_equal(grid.pose.numpy(), W)
        assert views.stride == 3
        assert sigma.shape == error.shape == count.shape == energy.shape == views.valid.shape
        assert (energy >= 0).all() and (energy[count >= 3] > 0).any()
        depths.append(len(ids))

    found = measure(images, W, K, seeds, voxel=3.0, device="cpu", on_depth=observe)
    assert depths == [len(images)]
    miss, seen = _miss(found.position), found.views > 0
    # Points that only the outlines give lie around the subject, within a cell.
    assert np.percentile(miss[~seen], 2) > -3.0
    front = seen & (found.position[:, 2] < -20)
    assert front.sum() > 1500
    assert np.median(abs(miss[front])) < 0.4
    assert np.percentile(abs(miss[front]), 95) < 1.5
    found.save(tmp_path / "surface.npz")
    again = Surface.load(tmp_path / "surface.npz")
    np.testing.assert_allclose(again.position, found.position, atol=1e-4)
    with pytest.raises(FileExistsError):
        found.save(tmp_path / "surface.npz")
    scene = tmp_path / "scene.npz"
    np.savez(scene, W=W, K=K, p=seeds)
    with pytest.raises(ValueError, match="photographs"):
        main(["surface", str(scene), "--out", str(tmp_path / "out.npz")])
