# SPDX-License-Identifier: MIT
"""Retain the two-pass allocation decision independently of later optimization."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .bundle import read_bundle
from .error_volume import SUPPORT, ErrorVolume
from .visibility import fingerprint, observation_ids

_SCHEMA = "gaussian-capture.error-evidence/1"
_FILE = "error-evidence.npz"


def snapshot(guide, field, votes, gradient, eligible, idle, sources, dest, axes):
    """Copy even on CPU. Relocation changes the owner of a row in place."""
    volume = guide.volume
    tensors = dict(
        x=volume.x,
        q=volume.q,
        log_s=volume.log_s,
        log_d=volume.log_d,
        centers=field[0],
        rotations=field[1],
        scales=field[2],
        opacity=field[3],
        score=guide.score,
        weight=guide.weight,
        seen=guide.seen,
        impact=guide.impact,
        gradient=gradient,
        votes=votes,
        eligible=eligible,
        idle=idle,
        sources=sources,
        destinations=dest,
        axes=axes,
    )
    return dict(
        beta=np.asarray(volume.beta),
        steps=np.asarray(guide.steps),
        filter_clip=np.asarray([guide.eps, guide.near, guide.far]),
        **{k: v.detach().to("cpu", copy=True).numpy() for k, v in tensors.items()},
    )


def _identity(bundle):
    # The usual geometry fingerprint deliberately ignores color. Here even
    # identical geometry with updated radiance changes the error signal.
    h = hashlib.sha256(fingerprint(bundle).encode())
    h.update(json.dumps([bundle.manifest["units"], bundle.manifest["axes"]]).encode())
    for array in (
        bundle.resolution,
        bundle.take_ids,
        bundle.splats["c"],
        bundle.splats.get("H", []),
    ):
        h.update(np.ascontiguousarray(array).view("u1"))
    return h.hexdigest()


def _stage_hash(stage):
    return hashlib.sha256(
        json.dumps(stage, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _check(data, bundle, stage):
    n = bundle.num_splats
    if (
        data["schema"].item() != _SCHEMA
        or data["stage"].item() != _stage_hash(stage)
        or data["output"].item() != _identity(bundle)
        or data["geometry"].item() != stage["geometry"]
        or not np.array_equal(data["train"], observation_ids(bundle))
        or data["steps"].item() != 2 * len(data["train"])
    ):
        raise ValueError("Error evidence does not match this refinement")
    _Replay(data, stage["error_budget"])
    eps, near, far = _array(data["filter_clip"], (3,))
    if eps <= 0 or not 0 <= near < far:
        raise ValueError("Invalid projection settings")
    for name, width in (("centers", 3), ("rotations", 4), ("scales", 3)):
        _array(data[name], (n, width))
    for name in ("opacity", "score", "weight", "seen", "impact", "gradient"):
        _array(data[name], (n,))
    _array(data["votes"], (len(np.unique(bundle.take_ids)), n, 3))
    source, dest, axes = (data[k] for k in ("sources", "destinations", "axes"))
    for name in ("eligible", "idle"):
        if data[name].shape != (n,) or data[name].dtype != np.bool_:
            raise ValueError("Invalid allocation masks")
    for ids, limit in ((source, n), (dest, n), (axes, 3)):
        if (
            ids.shape != (source.size,)
            or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= limit))
        ):
            raise ValueError("Invalid relocation index")
    if (
        len(np.unique(np.r_[source, dest])) != 2 * len(source)
        or not data["eligible"][source].all()
        or not data["idle"][dest].all()
    ):
        raise ValueError("Relocation does not match allocation masks")


def _targets(bundle, frames):
    width, height = bundle.resolution
    if frames.shape != (bundle.num_views, height, width, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 targets in calibration order")
    h = hashlib.sha256()
    for i in observation_ids(bundle):
        h.update(np.ascontiguousarray(frames[i]).view("u1"))
    return h.hexdigest()


def save_evidence(out, bundle, frames, splats, stage, data):
    output = replace(bundle, splats=splats)
    data.update(
        schema=np.asarray(_SCHEMA),
        stage=np.asarray(_stage_hash(stage)),
        geometry=np.asarray(stage["geometry"]),
        train=observation_ids(bundle),
        source=np.asarray(_identity(bundle)),
        output=np.asarray(_identity(output)),
        targets=np.asarray(_targets(bundle, frames)),
    )
    _check(data, output, stage)
    path = Path(out) / _FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, **data)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"schema": _SCHEMA, "sha256": digest, "moves": len(data["sources"])}


def read_error_evidence(bundle_path, *, source=None, targets=None):
    """Verify the allocating bundle, optionally also checking its input paths.

    Supply the original bundle directory as source and its RGB .npy stack as
    targets. The target check reads only training pixels.
    """
    b = read_bundle(bundle_path)
    stages = b.manifest.get("metadata", {}).get("refinements", [])
    stage = dict(stages[-1]) if stages else {}
    record = stage.pop("error_evidence", {})
    if not isinstance(record, dict) or record.get("schema") != _SCHEMA:
        raise ValueError("No saved error evidence for this refinement")
    with (b.root / _FILE).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != record.get("sha256"):
            raise ValueError("Error evidence digest mismatch")
        f.seek(0)
        with np.load(f, allow_pickle=False) as archive:
            data = dict(archive)
    _check(data, b, stage)
    if source is not None and _identity(read_bundle(source)) != data["source"].item():
        raise ValueError("Error evidence source mismatch")
    if targets is not None:
        frames = np.load(targets, mmap_mode="r", allow_pickle=False)
        if _targets(b, frames) != data["targets"].item():
            raise ValueError("Error evidence training target mismatch")
    if record.get("moves") != len(data["sources"]):
        raise ValueError("Inconsistent relocation count")
    return data


def _array(a, shape):
    a = torch.as_tensor(a, device="cpu", dtype=torch.float32)
    if a.shape != shape or not torch.isfinite(a).all():
        raise ValueError(f"Expected finite array of shape {shape}")
    return a


class _Replay(ErrorVolume):
    """Only the state used by ErrorVolume.render. No optimizer or resampling."""

    def __init__(self, data, n):
        self.kernel, self.cutoff = "gaussian", SUPPORT
        self.beta = float(_array(data["beta"], ()))
        self.x = _array(data["x"], (n, 3))
        self.q = _array(data["q"], (n, 4))
        self.log_s = _array(data["log_s"], (n, 3))
        self.log_d = _array(data["log_d"], (n,))
        if (
            not n
            or self.beta <= 0
            or (self.q.norm(dim=1) < 1e-12).any()
            or not self.log_s.exp().square().isfinite().all()
            or (self.log_s.exp().square() == 0).any()
            or not self.log_d.exp().isfinite().all()
        ):
            raise ValueError("Invalid error ellipsoid")


def error_surface(evidence, W, K, size):
    """CPU full-resolution depth moments of the pre-relocation splats.

    The optional align extra accelerates the scan. These moments serve
    a new camera or resolution and differ from the pooled training rays.
    """
    from .contributions import PinholeTrace

    h, w = size
    x = evidence["centers"]
    eps, near, far = evidence["filter_clip"]
    trace = PinholeTrace(
        x,
        evidence["rotations"],
        evidence["scales"],
        evidence["opacity"],
        W,
        K,
        eps2d=eps,
        near_plane=near,
        far_plane=far,
    )
    # Subtract the camera-to-cloud distance to keep second moments precise.
    z = x @ np.asarray(W, dtype="f")[2, :3]
    center = np.median(z)
    z = z - center
    values = np.column_stack([np.ones_like(z), z, z * z])
    mass, first, second = trace.composite_image(values, w, h).transpose(2, 0, 1)
    denom = np.maximum(mass, 1.0e-6)
    mean = first / denom
    depth = np.where(mass > 0, mean + center + np.asarray(W)[2, 3], 0)
    return depth, np.maximum(second / denom - mean**2, 0), np.clip(1 - mass, 0, 1)


@torch.no_grad()
def project_error(evidence, W, K, size, surface=None):
    """Project the frozen field on CPU. Size is (height, width) in K's pixel units.

    For Eq. 9 supply (expected camera z, depth variance, transmittance) at
    this camera and resolution. Without these, all error along each ray adds.
    """
    h, w = size
    if any(not isinstance(d, (int, np.integer)) or d <= 0 for d in (h, w)):
        raise ValueError("Invalid projection size")
    W, K = _array(W, (4, 4)), _array(K, (3, 3))
    rotation = W[:3, :3]
    if (
        not torch.allclose(W[3], W.new_tensor([0, 0, 0, 1]))
        or not torch.allclose(rotation @ rotation.T, torch.eye(3), atol=1.0e-4)
        or torch.linalg.det(rotation) <= 0
        or not torch.allclose(K[2], K.new_tensor([0, 0, 1]))
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or K[0, 1] != 0
        or K[1, 0] != 0
    ):
        raise ValueError("Expected a pinhole camera without skew")
    if surface is not None:
        z, var, through = (_array(a, (h, w)) for a in surface)
        if (
            (var < 0).any()
            or ((through < 0) | (through > 1)).any()
            or ((z <= 0) & (through < 1)).any()
        ):
            raise ValueError("Invalid depth moments or transmittance")
        surface = z, var, through
    model = _Replay(evidence, len(evidence["x"]))
    prediction = model.render(W, K, (h, w), surface)
    if not torch.isfinite(prediction).all():
        raise ValueError("Invalid error projection")
    return prediction.numpy()
