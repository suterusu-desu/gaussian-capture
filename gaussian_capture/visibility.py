# SPDX-License-Identifier: MIT
"""Attribute observed colour and evidence to the visible volume, in primitive order."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch


def observation_ids(bundle):
    train = np.asarray(bundle.splits.get("train", []))
    if (
        train.ndim != 1
        or not len(train)
        or train.dtype.kind not in "iu"
        or train.min() < 0
        or train.max() >= bundle.num_views
        or len(np.unique(train)) != len(train)
    ):
        raise ValueError("Expected a nonempty, unique subset of training frames")
    for name, other in bundle.splits.items():
        if name != "train" and np.intersect1d(train, other).size:
            raise ValueError("Training views overlap a reserved split")
    return train


def fingerprint(bundle):
    """Tie this observation to the actual camera and primitive data and split."""
    h = hashlib.sha256()
    frames = observation_ids(bundle)
    for array in (
        bundle.W,
        bundle.K,
        frames.astype("<i8"),
        *(bundle.splats[k] for k in "xqso"),
    ):
        h.update(np.ascontiguousarray(array).view("u1"))
    return h.hexdigest()


def moments(bundle, frames, *, device="cuda", rasterize=None, eps=0.15, lines=False):
    """Training photo moments integrated with exact transmittance weights.

    A DC colour can be an extreme correction against overlapping primitives.
    Measure the original image under each footprint, never a nearest projected
    pixel or a view-independent coefficient. The gradient of unused channels
    is the transpose of the rasterizer's sparse compositing operator.
    """
    ids = observation_ids(bundle)
    width, height = bundle.resolution
    if frames.shape != (bundle.num_views, height, width, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected a calibrated uint8 RGB stack in bundle order")
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("Invalid screen variance")
    if rasterize is None:
        from .raster import ensure_gsplat

        rasterize = ensure_gsplat()[0]

    def cast(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    x, q, s, o = (cast(bundle.splats[k]) for k in "xqso")
    w, k = cast(bundle.W), cast(bundle.K)
    totals = x.new_zeros(len(x), 14 if lines else 8)
    probe = torch.zeros_like(totals, requires_grad=True)
    for j in ids:
        with torch.enable_grad():
            color = cast(np.array(frames[j])) / 255.0
            unit = torch.ones_like(color[..., :1])
            sample = torch.cat([unit, color, color.square(), unit], dim=-1)
            if lines:
                from .line_field import line_constraints

                sample = torch.cat(
                    (sample, line_constraints(color, w[j], k[j])), dim=-1
                )
            image = rasterize(
                x,
                q,
                s,
                o,
                probe,
                w[j : j + 1],
                k[j : j + 1],
                width,
                height,
                packed=False,
                eps2d=eps,
                near_plane=1.0,
                far_plane=5000.0,
            )[0]
            evidence = torch.autograd.grad(image[0], probe, grad_outputs=sample)[0]
        evidence[:, 7] = (evidence[:, 0] > 0.05).float()
        totals += evidence
    mass = totals[:, :1].clamp_min(1e-9)
    rgb = totals[:, 1:4] / mass
    var = (totals[:, 4:7] / mass - rgb.square()).clamp_min(0)
    fields = {
        "rgb": rgb,
        "variance": var,
        "mass": totals[:, 0],
        "views": totals[:, 7].long(),
    }
    if not torch.isfinite(totals).all():
        raise ValueError("Nonfinite visibility evidence")
    if lines:
        from .line_field import line_solution

        tangent, confidence = line_solution(totals[:, 8:].cpu(), totals[:, 0].cpu())
        fields.update(tangent=tangent, line_confidence=confidence)
    return {key: x.cpu().numpy() for key, x in fields.items()} | {
        "geometry": fingerprint(bundle),
        "eps": float(eps),
        "train": ids,
    }


def measure(bundle_path, images, out, **kwargs):
    from .bundle import read_bundle

    b = read_bundle(bundle_path)
    a = np.load(images, mmap_mode="r", allow_pickle=False)
    result = moments(b, a, **kwargs)
    with Path(out).open("xb") as f:
        np.savez_compressed(f, **result)
    return int(np.count_nonzero(result["views"]))
