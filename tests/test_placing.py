"""Placing photographs on a model, on a ray-traced ball without a GPU."""

import json

import numpy as np
import torch
from PIL import Image

from gaussian_capture import placing
from gaussian_capture.bundle import read_bundle, write_bundle
from gaussian_capture.placing import moved, place

RADIUS, SIZE = 90.0, 160


def ball(W, K, size=None):
    """A patterned ball on a pale backdrop."""
    h, wide = size or (SIZE, SIZE)
    v, u = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(wide) + 0.5, indexing="ij")
    images = []
    for w, k in zip(W, K, strict=True):
        ray = torch.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], torch.ones_like(u)), -1).double()
        size = ray.norm(dim=-1)
        ray = ray / size[..., None]
        c = w[:3, 3]
        b = ray @ c
        gap = (c @ c) - b**2
        half = (RADIUS**2 - gap).clamp_min(1e-9).sqrt()
        alpha = ((RADIUS - gap.clamp_min(0).sqrt()) * k[0, 0] / c[2] + 0.5).clamp(0, 1)
        far = b - half
        p = (ray * far[..., None] - c) @ w[:3, :3] / RADIUS
        color = 0.45 + 0.25 * torch.sin(torch.stack((7 * p[..., 0] + 2 * p[..., 1], 9 * p[..., 1], 8 * p[..., 2] + 3 * p[..., 0]), -1))
        rgb = color * alpha[..., None] + 0.8 * (1 - alpha[..., None])
        images.append(torch.cat((rgb, alpha[..., None], (far / size)[..., None]), -1))
    out = torch.stack(images).permute(0, 3, 1, 2).float()
    return out[:, :3], out[:, 3:4], out[:, 4:]


def ring(count, distance=1500.0, focal=1100.0):
    a = torch.linspace(0, 2 * np.pi, count + 1, dtype=torch.float64)[:-1]
    W = torch.eye(4, dtype=torch.float64).repeat(count, 1, 1)
    W[:, 0, 0], W[:, 0, 2] = a.cos(), a.sin()
    W[:, 2, 0], W[:, 2, 2] = -a.sin(), a.cos()
    W[:, 2, 3] = distance
    K = torch.tensor([[focal, 0, SIZE / 2], [0, focal, SIZE / 2], [0, 0, 1]], dtype=torch.float64)
    return W, K.repeat(count, 1, 1)


def placed(photos, inside, W, K):
    parts = zip(photos, inside, W, K, strict=True)
    blurs = (5.0, 5.0, 2.5, 2.5, 1.2, 1.2)
    return torch.cat([place(ball, *(a[None] for a in p), np.zeros(3), blurs=blurs)[0] for p in parts])


def test_cameras_return_to_the_common_subject():
    W, K = ring(6)
    shown = ball(W, K)
    photos = 0.9 * shown[0]  # darker
    inside = shown[1]
    rng = np.random.default_rng(3)
    step = torch.zeros(6, 7, dtype=torch.float64)
    step[:, :3] = torch.as_tensor(rng.normal(0, 0.012, (6, 3)))
    step[:, 3:5] = torch.as_tensor(rng.normal(0, 3.0, (6, 2)))
    begin, lens = moved(W, K, step, torch.zeros(3, dtype=torch.float64))
    found = placed(photos, inside, begin, lens)

    def miss(w):
        return (w[:, :2, 3] - W[:, :2, 3]).norm(dim=1), (w[:, :3, :3] - W[:, :3, :3]).flatten(1).norm(dim=1)

    assert miss(begin)[0].median() > 2.0
    assert miss(found)[0].max() < 0.15
    assert miss(found)[1].max() < 0.004


def test_outline_decides_between_turn_and_shift():
    """A plain face toward the camera leaves only the rim to tell them apart."""
    W, K = ring(4)
    shown = ball(W, K)
    photos = shown[0]
    inside = shown[1]
    a = np.radians(2.5)
    step = torch.zeros(4, 7, dtype=torch.float64)
    step[:, 1], step[:, 3] = a, RADIUS * np.sin(a)  # the nearest point stays in place
    begin, lens = moved(W, K, step, torch.zeros(3, dtype=torch.float64))
    found = placed(photos, inside, begin, lens)
    assert (begin[:, 0, 3] - W[:, 0, 3]).abs().min() > 3.5
    assert (found[:, 0, 3] - W[:, 0, 3]).abs().max() < 0.15


def test_stills_are_added_to_a_bundle_with_their_cameras(tmp_path, monkeypatch):
    W, K = ring(1)
    big = K.clone()
    big[:, :2] *= 2
    shown = ball(W, big, (2 * SIZE, 2 * SIZE))[0][0].permute(1, 2, 0)
    Image.fromarray((255 * shown).round().byte().numpy()).save(tmp_path / "front.png")
    step = torch.tensor([[0.02, -0.03, 0.01, 6.0, -5.0, 0.0, 0.0]], dtype=torch.float64)
    begin = moved(W, big, step, torch.zeros(3, dtype=torch.float64))[0]
    record = {
        "id": "front", "image": "front.png", "resolution": [2 * SIZE, 2 * SIZE],
        "W": begin[0].tolist(), "K": big[0].tolist(), "tags": ["clean"],
    }  # fmt: skip
    (tmp_path / "stills.json").write_text(json.dumps([record]))
    x = np.random.default_rng(1).normal(size=(9, 3))
    x -= np.median(x, 0)
    splats = {"x": x, "q": np.eye(4)[[0] * 9], "s": x**2 + 1, "o": x[:, 0] ** 0, "c": x**0}
    source = write_bundle(tmp_path / "a", W=W, K=K, resolution=(SIZE, SIZE), splats=splats, export_ply=False)
    monkeypatch.setattr(placing, "drawer", lambda field, background: ball)
    monkeypatch.setattr(placing, "COARSE_TO_FINE", (8.0, 8.0, 4.0, 4.0, 2.0, 2.0))
    out = placing.place_stills(
        source, tmp_path / "stills.json", tmp_path / "b", background=(0.8, 0.8, 0.8), device="cpu"
    )
    (still,) = read_bundle(out).stills
    assert abs(begin[0, :2, 3] - W[0, :2, 3]).max() > 4
    assert abs(still.W[:2, 3] - W[0, :2, 3].numpy()).max() < 0.3
    assert still.tags == ("clean",)
