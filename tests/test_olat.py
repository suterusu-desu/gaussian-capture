# SPDX-License-Identifier: MIT
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from gaussian_capture.relight.olat import (
    Evidence,
    Gates,
    Options,
    Surface,
    Tracking,
    solve,
)
from gaussian_capture.relight.olat.lights import dot
from gaussian_capture.relight.olat.surface import unit
from gaussian_capture.relight.olat.track import project


def sphere(*, fixed=False, noise=0.0008):
    # Analytic sphere intersection, physical point lights, independent of
    # both the proxy visibility implementation and the reconstruction model.
    t = 26
    size = 84
    rng = np.random.default_rng(342)
    i = np.arange(500)
    z = 2 * (i + 0.5) / len(i) - 1
    r = np.sqrt(1 - z * z)
    a = np.pi * (3 - np.sqrt(5)) * i
    p = np.stack([r * np.cos(a), r * np.sin(a), z], 1)
    tri = ConvexHull(p).simplices
    surface = Surface(p, tri, normals=p, center=np.zeros(3))
    c = (size - 1) / 2
    k = np.array([[128.0, 0, c], [0, 128.0, c], [0, 0, 1.0]])
    w = np.eye(4)
    w[2, 3] = 5.0
    ids = np.flatnonzero((p[:, 2] < -0.35) & (p[:, 2] > -0.90))[::5]
    marker = p[ids]
    t0 = np.arange(t) * 2 * np.pi / t
    pos = np.stack([np.cos(t0), np.sin(t0), -0.87 - 0.5 * np.sin(2 * t0)], axis=1)
    pos = unit(pos) * (4.6 + 0.48 * np.sin(t0 * 2 + 0.3))[:, None]
    if fixed:
        pos[:] = pos[0]
    power = 2.2 * np.exp(0.24 * np.sin(t0 * 3 + 0.1) + 0.08 * rng.normal(size=t))
    yy, xx = np.mgrid[:size, :size]
    ray = unit(np.stack([(xx - c) / 128, (yy - c) / 128, np.ones_like(xx)], axis=2))
    frames, tracks, masks = [], [], []
    for j in range(t):
        cam = w.copy()
        cam[:2, 3] = [0.012 * np.sin(t0[j] * 2), 0.008 * np.cos(t0[j])]
        uv = project(k, cam, marker)[0]
        tracks.append(uv + rng.normal(0, 0.025, uv.shape))
        b = dot(ray, cam[:3, 3])
        disc = b * b - np.sum(cam[:3, 3] ** 2) + 1
        v = (b - np.sqrt(disc.clip(0)))[..., None] * ray - cam[:3, 3]
        light = pos[j] - v
        cosine = dot(unit(v), unit(light)).clip(0)
        gain = power[j] * np.sum(pos[j] ** 2) / dot(light, light)
        color = np.array([0.31, 0.25, 0.18]) * (1.0 + 0.08 * v[..., 0:1])
        # Add a finite glossy lobe and an unmodeled intermittent occluder.
        half = unit(unit(light) - ray)
        spec = 0.11 * dot(half, unit(v)).clip(0) ** 90
        image = gain[..., None] * cosine[..., None] * (color / np.pi + spec[..., None])
        image[41:47, 29:42] *= 0.20 if j % 4 == 0 else 1.0
        image += rng.normal(0, noise, image.shape)
        masks.append(disc >= 0)
        frames.append(np.clip(image * (disc >= 0)[..., None], 0, 1).astype("f"))
    masks = np.stack(masks)
    tracks = np.stack(tracks)
    masks[2] = np.roll(masks[2], 12, axis=1)
    tracks[7, ::3, 0] += 8.0
    tracking = Tracking(k, w, marker, tracks, masks)
    return surface, frames, tracking, pos, power


def angle(a, b):
    return np.rad2deg(np.arccos(dot(unit(a), unit(b)).clip(-1, 1)))


def test_single_light_blind_recovery_and_drift(tmp_path):
    surface, frames, tracking, positions, power = sphere()
    fitted = solve(surface, frames, tracking, options=Options(distance=4.1))
    assert fitted.summary()["rejected"] == [2, 7]
    light = fitted.trajectory
    ok = light.accepted
    assert np.median(angle(light.xyz[ok], positions[ok])) < 2.5
    dist = np.linalg.norm(positions[ok], axis=1)
    assert np.median(abs(light.distance[ok] / dist - 1)) < 0.14
    assert np.median(abs(light.power[ok] / power[ok] - 1)) < 0.08
    assert not fitted.seen[~ok].any()
    assert not fitted.shadow[~ok].any()
    with pytest.raises(ValueError, match="rejected"):
        light.lamp(2)
    lamp = light.lamp(1)
    np.testing.assert_allclose(np.asarray(lamp.toward) * lamp.distance, light.xyz[1])
    save = tmp_path / "solve.npz"
    fitted.save(save)
    field = Evidence.load(save)
    strong = field.confidence > 0.1
    assert strong.sum() > 100
    assert np.median(angle(field.normals[strong], surface.orientation[strong])) < 2
    assert (
        np.percentile(angle(field.normals[strong], surface.orientation[strong]), 90) < 5
    )
    np.testing.assert_allclose(
        np.median(field.albedo[strong], axis=0), [0.31, 0.25, 0.18], atol=0.04
    )
    assert np.median(field.albedo[strong, 0] - field.albedo[strong, 2]) > 0.09
    assert (field.material_confidence > 0).any()
    np.testing.assert_allclose(np.trace(field.tensor, axis1=1, axis2=2), 1)
    with pytest.raises(ValueError, match="projectors"):
        replace(field, tensor=field.tensor + 0.1)


def test_reject_constant_lamp_and_unobservable_data():
    s, f, tr, _, _ = sphere(fixed=True)
    with pytest.raises(ValueError, match="rank|confidence|lamp frames"):
        solve(s, f, tr)
    with pytest.raises(ValueError, match="lamp frames"):
        solve(s, np.zeros_like(f), tr)
    with pytest.raises(ValueError, match="clip/track"):
        solve(s, f[1:], tr)
    with pytest.raises(ValueError, match="registration rejected"):
        solve(s, f, replace(tr, tracks=np.full_like(tr.tracks, np.nan)))
    with pytest.raises(ValueError, match="registration rejected"):
        solve(s, f, replace(tr, masks=~tr.masks))


def test_inconsistent_proxy_and_gates():
    with pytest.raises(ValueError, match="tracking limits"):
        Gates(iou=0.0)
    with pytest.raises(ValueError):
        Options(radius=-1.0)
    with pytest.raises(ValueError):
        Options(shadow_samples=3)
    with pytest.raises(ValueError, match="triangle"):
        Surface(np.eye(3), np.array([[0, 1, -1]]))
    s, _, tr, _, _ = sphere()
    with pytest.raises(ValueError, match="indices"):
        replace(s, indices=[0, 1, 1])
    with pytest.raises(ValueError, match="albedo"):
        replace(s, albedo=-np.ones_like(s.vertices))
    with pytest.raises(ValueError, match="intrinsics"):
        replace(tr, K=np.zeros((3, 3))).validate()


def test_white_source_outside_foreground_only():
    from gaussian_capture.relight.olat.track import bulb_cue

    a = np.zeros((80, 100, 3))
    m = np.zeros((80, 100), bool)
    m[20:70, 20:60] = True
    a[30:36, 34:40] = 1.0
    assert np.isnan(bulb_cue(a, m)).all()
    a[11:16, 75:80] = 1.0
    np.testing.assert_allclose(bulb_cue(a, m), [77.0, 13.0])
    a[70:75, 11:16] = 1.0
    assert np.isnan(bulb_cue(a, m)).all()


def test_olat_cli(tmp_path, capsys):
    from gaussian_capture.cli import main

    s, f, tr, _, _ = sphere()
    proxy, clip, sidecar, out = (
        tmp_path / (k + ".npz") for k in ("proxy", "clip", "track", "out")
    )
    np.savez(proxy, vertices=s.vertices, triangles=s.triangles, normals=s.normals)
    np.savez(clip, linear=np.stack(f))
    tr.save(sidecar)
    main(
        [
            "olat",
            "--surface",
            str(proxy),
            "--olat-clip",
            str(clip),
            "--tracking",
            str(sidecar),
            "--out",
            str(out),
        ]
    )
    assert "calibrated" in capsys.readouterr().out
    f = Evidence.load(out)
    assert np.count_nonzero(f.confidence) > 90
    np.testing.assert_allclose(s.points, f.points)


def test_independent_clips_preserve_cuts_and_sample_order(tmp_path):
    from gaussian_capture.relight.olat import combine, sample, solve_clips
    from gaussian_capture.relight.olat.lights import _regularize

    surface, frames, tr, positions, _ = sphere()

    def window(start, stop):
        return frames[start:stop], replace(
            tr, tracks=tr.tracks[start:stop], masks=tr.masks[start:stop]
        )

    first, last = window(0, 13), window(13, 26)
    measured = sample(surface, *first)
    with pytest.raises(ValueError, match="order"):
        combine(
            [measured, replace(measured, sample_indices=measured.sample_indices[::-1])]
        )
    merged = combine([combine([measured, measured]), measured])
    np.testing.assert_array_equal(merged.clip_starts(), [0, 13, 26])
    with pytest.raises(ValueError, match="offset"):
        replace(merged, cuts=np.array([0, 13, 13])).clip_starts()
    # Lighting may jump between clips even if all tracking remained valid.
    y = np.array([[1.0, 0.0, 0.0]] * 3 + [[1.0, 0.0, 0.03]] * 3)
    valid = np.ones(len(y), bool)
    assert np.max(abs(_regularize(y, valid, 1.0) - y)) > 0.001
    np.testing.assert_allclose(_regularize(y, valid, 1.0, [0, 3]), y, atol=1e-10)
    result = solve_clips(surface, [first, last], options=Options(distance=4.1))
    assert result.summary()["clip_starts"] == [0, 13]
    assert result.summary()["rejected"] == [2, 7]
    keep = result.trajectory.accepted
    assert np.median(angle(result.trajectory.xyz[keep], positions[keep])) < 2.5
    path = tmp_path / "two.npz"
    result.save(path)
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["clip_starts"], [0, 13])
        assert all(z[k].dtype.kind != "O" for k in z)


def test_olat_cli_requires_unique_pairs(tmp_path):
    from gaussian_capture.cli import main

    args = [
        "olat",
        "--surface",
        "base.npz",
        "--olat-clip",
        "one.mp4",
        "--tracking",
        "one.npz",
        "--out",
        str(tmp_path / "result.npz"),
    ]
    with pytest.raises(SystemExit):
        main([*args, "--olat-clip", "two.mp4"])
    with pytest.raises(SystemExit):
        main([*args, "--olat-clip", "one.mp4", "--tracking", "other.npz"])


def test_independent_exclusion_cannot_become_a_matching_contour(tmp_path):
    from gaussian_capture.relight.olat import sample
    from gaussian_capture.relight.olat.track import _silhouette_quality

    s, frames, track, _, _ = sphere()
    valid = np.ones_like(track.masks)
    valid[:, 56:] = False
    masks = track.masks.copy()
    masks[:, 61:] = False
    # Only the measured image has a second cut. A full-silhouette test fails.
    with pytest.raises(ValueError, match="registration rejected"):
        sample(s, frames, replace(track, masks=masks))
    path = tmp_path / "limited.npz"
    replace(track, masks=masks, support=valid).save(path)
    observation = Tracking.load(path)
    data = sample(s, frames, observation)
    assert not data.registration.accepted[[2, 7]].any()
    assert data.registration.accepted.sum() == len(frames) - 2
    for i in np.flatnonzero(data.registration.accepted):
        xy, _ = project(track.K, data.registration.W[i], s.points)
        assert (data.weight[i, xy[:, 1] >= 55] == 0).all()
    # A common cropped edge cannot create a perfect score.
    measured = track.masks[0]
    tiny = np.zeros_like(measured)
    tiny[30:50, 30:50] = True
    assert _silhouette_quality(measured, measured, 1, tiny) == (0.0, np.inf)
    for q in [valid[:2], valid.astype(float) * 0.75]:
        with pytest.raises(ValueError, match="support"):
            replace(track, support=q).validate()


def test_reserved_frame_cannot_inform_material_or_emitter_calibration():
    from gaussian_capture.relight.olat import estimate, replay, restrict, sample

    s, frames, tr, pos, _ = sphere()
    data = sample(s, frames, tr)
    selected = np.arange(len(frames)) % 6 != 0
    split = restrict(s, tr, data, selected)
    assert not split.weight[~selected].any()
    assert not split.linear[~selected].any()
    assert not split.registration.accepted[~selected].any()
    assert data.weight[~selected].any()
    options = Options(distance=4.1)
    solution = estimate(s, split, options)
    assert not solution.trajectory.accepted[~selected].any()
    cal = np.arange(len(s.points)) % 2 == 0
    held = replay(s, solution.evidence, data, 0, cal, options)
    assert not np.any(held.scored & held.calibration)
    assert angle(held.xyz, pos[0]) < 7.0
    assert held.mae < 0.02
    damaged = data.linear.copy()
    damaged[0, ~cal] = 1.0
    fault = replay(s, solution.evidence, replace(data, linear=damaged), 0, cal, options)
    np.testing.assert_array_equal(held.xyz, fault.xyz)
    assert held.power == fault.power
    assert fault.mae > 0.6
    with pytest.raises(ValueError, match="independent"):
        replay(s, solution.evidence, data, 0, cal | True)
    with pytest.raises(ValueError, match="unregistered"):
        replay(s, solution.evidence, data, 2, cal)


def test_automatic_split_isolation_and_failed_replay(tmp_path):
    import json

    from gaussian_capture.relight.olat import solve_clips

    s, frames, tr, _, _ = sphere()
    hold = np.arange(len(frames)) % 6 == 0
    tr = replace(tr, held_frames=hold)
    path = tmp_path / "obs.npz"
    tr.save(path)
    original = Tracking.load(path)
    np.testing.assert_array_equal(original.held_frames, hold)
    trial = np.array(frames)
    trial[hold] = 0
    a = solve_clips(s, [(frames, tr), (frames, tr)])
    b = solve_clips(s, [(trial, original), (frames, original)])
    for key in ("albedo", "tensor", "confidence", "roughness", "material_confidence"):
        np.testing.assert_array_equal(
            getattr(a.evidence, key), getattr(b.evidence, key)
        )
    reserved = np.tile(hold, 2)
    assert not b.trajectory.accepted[reserved].any()
    assert not b.seen[reserved].any()
    assert not b.shadow[reserved].any()
    target = tmp_path / "fit.npz"
    b.save(target)
    with np.load(target, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["held_frames"], reserved)
        rows = json.loads(z["validation"].item())
    assert [r["frame"] for r in rows] == list(np.flatnonzero(reserved))
    assert all("error" in r for r in rows if r["clip"] == 0)
    assert any(r.get("mae", 1) < 0.02 for r in rows if r["clip"] == 1)
    for damaged in (np.ones_like(hold), hold[:-1], hold.astype(int)):
        with pytest.raises(ValueError, match="held_frames"):
            replace(tr, held_frames=damaged).validate()


def test_reserve_every_is_additive(tmp_path, capsys):
    import json

    from gaussian_capture.cli import main

    s, f, tr, _, _ = sphere()
    proxy, clip, sidecar, out = (
        tmp_path / (k + ".npz") for k in ("proxy", "clip", "track", "out")
    )
    np.savez(proxy, vertices=s.vertices, triangles=s.triangles, normals=s.normals)
    np.savez(clip, linear=np.stack(f))
    ids = np.arange(len(f))
    replace(tr, held_frames=(ids == 1)).save(sidecar)
    cmd = [
        "olat",
        "--surface",
        str(proxy),
        "--olat-clip",
        str(clip),
        "--tracking",
        str(sidecar),
        "--out",
        str(out),
        "--reserve-every",
    ]
    with pytest.raises(SystemExit):
        main([*cmd, "0"])
    capsys.readouterr()
    main([*cmd, "7"])
    timing = json.loads(capsys.readouterr().out)
    assert not set(timing["rejected"]).intersection(timing["held_frames"])
    assert timing["calibrated"] + len(timing["rejected"]) + len(
        timing["held_frames"]
    ) == len(ids)
    assert [r["frame"] for r in timing["validation"]] == timing["held_frames"]
    assert timing["held_frames"] == list(
        np.flatnonzero((ids == 1) | (ids % 7 == 0))
    )
