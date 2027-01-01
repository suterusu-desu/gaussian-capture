# SPDX-License-Identifier: MIT
"""Depth, appearance and the transpose of one ordered compositing operator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np

from .contributions import PinholeTrace, _real_harmonics
from .drift import _calibration
from .export import C0


@dataclass(frozen=True)
class Observation:
    """Composited RGB, camera-axis expected depth, alpha and per-site signals."""

    rgb: np.ndarray
    depth: np.ndarray
    alpha: np.ndarray
    radiance: np.ndarray
    votes: np.ndarray | None
    opacity_gradient: np.ndarray | None


def _scan(
    depth, uv, conic, opacity, features, order, probes, full, target,
    selected=None, cursor=None, indices=None, values=None,
):
    """Scan the exact 1/255 ellipse, accumulating votes *after* occlusion.

    Kept scalar for the optional CPU compiler. A negative transmission marks
    rays which terminated before the next contribution, as in PinholeTrace.
    """
    height, width, channels = probes.shape
    trans = np.ones((height, width), np.float32)
    # The final channel is always the unnormalised depth moment. RGB
    # observers keep their four-plane layout, including the gradient pass.
    count = features.shape[1]
    if target is not None and count != 3:
        raise ValueError("The opacity objective requires RGB")
    image = np.zeros((height, width, count + 1), np.float32)
    votes = np.zeros((len(depth), channels), np.float32)
    change = np.zeros(len(depth), np.float32)
    for i in order:
        if opacity[i] < 1 / 255:
            continue
        a, b, c = conic[i]
        k = c - b * b / a
        radius2 = 2.0 * math.log(255.0 * opacity[i])
        if k <= 0 or radius2 < 0:
            continue
        u, v = uv[i, 0] - 0.5, uv[i, 1] - 0.5
        bound = math.sqrt(radius2 / k)
        for row in range(
            max(0, math.ceil(v - bound)), min(height, math.floor(v + bound) + 1)
        ):
            y = row - v
            centre = u - b * y / a
            term = k * y * y
            span = math.sqrt(max(0.0, (radius2 - term) / a))
            for col in range(
                max(0, math.ceil(centre - span)),
                min(width, math.floor(centre + span) + 1),
            ):
                t = trans[row, col]
                if t <= 0:
                    continue
                d2 = a * (col - centre) ** 2 + term
                alpha = min(0.999, opacity[i] * math.exp(-0.5 * d2))
                left = t * (1 - alpha)
                if left < 1e-4:
                    trans[row, col] = -t
                    continue
                trans[row, col] = left
                weight = t * alpha
                if selected is not None and cursor is not None:
                    row_id = selected[row, col]
                    if row_id >= 0:
                        offset = cursor[row_id]
                        if indices is not None and values is not None:
                            indices[offset] = i
                            values[offset] = weight
                        cursor[row_id] += 1
                for channel in range(count):
                    if target is not None and alpha < 0.999:
                        # d(pixel) / d(log opacity). Subtract the front prefix
                        # to recover the actual tail, including the background.
                        value = full[row, col, channel]
                        tail = value - image[row, col, channel]
                        delta = (t * features[i, channel] - tail) * alpha / (1 - alpha)
                        change[i] += delta * (value - target[row, col, channel])
                    image[row, col, channel] += weight * features[i, channel]
                image[row, col, count] += weight * depth[i]
                for channel in range(channels):
                    votes[i, channel] += weight * probes[row, col, channel]
    return image, 1.0 - np.abs(trans), votes, change


@cache
def _kernel():
    try:
        from numba import njit
    except ImportError:
        # The scalar path is also useful for tests and small installations.
        return _scan
    return njit(cache=True, nogil=True)(_scan)


class _Projection(PinholeTrace):
    """Reuse the CPU pixel tracer's projection, clipping and colour convention."""

    def fields(self, cloud):
        """Resolve view-dependent colour once for a full sensor or its tiles."""
        color = np.asarray(cloud["c"], dtype=np.float32).copy()
        if "H" in cloud:
            degree = math.isqrt(cloud["H"].shape[1] + 1) - 1
            basis = _real_harmonics(self._rays.astype(float), degree)
            color[self._ids] += np.einsum("nk,nkc->nc", basis, cloud["H"][self._ids])
        np.maximum(color, 0, out=color)
        return color, self._scan_fields(color)

    def draw(self, cloud, probes, background, target):
        height, width, channels = probes.shape
        votes = np.zeros((self.count, channels), np.float32) if channels else None
        gradient = np.zeros(self.count, np.float32) if target is not None else None
        if not len(self._ids):
            return (
                np.zeros((height, width, 4), np.float32),
                np.zeros((height, width), np.float32),
                np.asarray(cloud["c"], dtype=np.float32).copy(),
                votes,
                gradient,
            )
        color, fields = self.fields(cloud)
        image, alpha, output, _ = _kernel()(*fields, probes, None, None)
        if target is not None:
            full = image[..., :3] + (1 - alpha[..., None]).astype("f") * background
            gradient[self._ids] = _kernel()(*fields, probes[..., :0], full, target)[3]
        image[:, :, 3] /= np.maximum(alpha, 1e-9)
        if channels:
            votes[self._ids] = output
        return image, alpha.astype(np.float32), color, votes, gradient


class Observer:
    """Capture a bundle in native units. Only exposure queries see the photos."""

    def __init__(self, bundle, *, device="cpu", eps=0.18, antialiased=False):
        self.device = device
        self.eps = float(eps)
        self.antialiased = antialiased
        self.cloud = cloud = bundle.splats
        n = bundle.num_splats
        if (
            n <= 0
            or not 0 < self.eps < np.inf
            or cloud["x"].shape != (n, 3)
            or cloud["q"].shape != (n, 4)
            or cloud["s"].shape != (n, 3)
            or cloud["o"].shape not in ((n,), (n, 1))
            or cloud["c"].shape != (n, 3)
            or np.any(cloud["s"] <= 0)
            or np.any(np.linalg.norm(cloud["q"], axis=1) == 0)
            or np.any((cloud["o"] < 0) | (cloud["o"] > 1))
            or (
                "H" in cloud
                and cloud["H"].shape not in ((n, 3, 3), (n, 8, 3), (n, 15, 3))
            )
        ):
            raise ValueError(
                "Expected a physical DC or SH1-3 volume and positive screen variance"
            )
        if device == "cpu":
            return
        import torch

        from .raster import ensure_gsplat

        if torch.device(device).type != "cuda":
            raise ValueError("Choose cpu or a CUDA device")
        self.raster, self.harmonics = ensure_gsplat()
        self.gpu = {
            k: torch.as_tensor(cloud[k], dtype=torch.float32, device=device)
            for k in "xqsocH"
            if k in cloud
        }

    def _cuda(self, w, k, size, probes, background, target):
        import torch

        def tensor(x):
            return torch.tensor(x, dtype=torch.float32, device=self.device)

        w, k = tensor(w), tensor(k)
        x, q, s, opacity, rgb = (self.gpu[key] for key in "xqsoc")
        if "H" in self.gpu:
            high = self.gpu["H"]
            dirs = x + w[:3, 3] @ w[:3, :3]
            dirs = torch.nn.functional.normalize(dirs, dim=-1)
            coeffs = torch.cat([(rgb / C0)[:, None], high], dim=1)
            degree = math.isqrt(coeffs.shape[1]) - 1
            rgb = self.harmonics(degree, dirs, coeffs)
        rgb = rgb.clamp_min(0.0)
        channels = probes.shape[-1]
        with torch.set_grad_enabled(channels > 0 or target is not None):
            color = torch.nn.functional.pad(rgb, (0, max(0, channels - 3)))
            color.requires_grad_(channels > 0)
            opacity = opacity.detach().reshape(-1).requires_grad_(target is not None)
            result, alpha, _ = self.raster(
                x,
                q,
                s,
                opacity,
                color,
                w[None],
                k[None],
                *size,
                packed=False,
                eps2d=self.eps,
                near_plane=1e-6,
                far_plane=1e10,
                render_mode="RGB+ED",
                rasterize_mode="antialiased" if self.antialiased else "classic",
            )
            votes = gradient = None
            if target is not None:
                full = result[0, ..., :3] + (1 - alpha[0]) * tensor(background)
                loss = 0.5 * (full - tensor(target)).square().sum()
                derivative = torch.autograd.grad(
                    loss, opacity, retain_graph=channels > 0
                )[0]
                gradient = (derivative * opacity.detach()).cpu().numpy()
            if channels:
                # Transpose multiplication against the same depth-sorted rays.
                votes = torch.autograd.grad(
                    result[0, ..., :channels], color, tensor(probes)
                )[0]
                votes = votes[:, :channels].cpu().numpy()
        return (
            result[0, ..., [0, 1, 2, -1]].detach().cpu().numpy(),
            alpha[0, ..., 0].detach().cpu().numpy(),
            rgb.detach().cpu().numpy(),
            votes,
            gradient,
        )

    def __call__(self, W, K, size, *, background=0.8, probes=None, target=None):
        w, k = np.asarray(W), np.asarray(K)
        if w.shape != (4, 4) or k.shape != (3, 3):
            raise ValueError("Expected a single pinhole camera")
        _calibration(w[None], k)
        resolution = np.asarray(size)
        if (
            resolution.shape != (2,)
            or resolution.dtype.kind not in "iu"
            or np.any(resolution <= 0)
        ):
            raise ValueError("Expected a positive integer resolution (width, height)")
        width, height = size
        background = np.asarray(background, dtype=np.float32)
        if background.shape not in ((), (3,)) or not np.isfinite(background).all():
            raise ValueError("Expected a finite scalar or RGB background")
        if target is not None:
            target = np.ascontiguousarray(target, dtype=np.float32)
            if target.shape != (height, width, 3) or not np.isfinite(target).all():
                raise ValueError("Expected an H x W x 3 calibration target")
        if probes is None:
            probes = np.empty((height, width, 0), np.float32)
        probes = np.ascontiguousarray(probes, dtype=np.float32)
        if (
            probes.ndim != 3
            or probes.shape[:2] != (height, width)
            or not np.isfinite(probes).all()
        ):
            raise ValueError("Expected finite H x W x D pixel probes")
        if self.device == "cpu":
            projection = _Projection(
                *(self.cloud[key] for key in "xqso"),
                w,
                k,
                eps2d=self.eps,
                near_plane=1e-6,
                antialiased=self.antialiased,
            )
            image, alpha, rgb, votes, gradient = projection.draw(
                self.cloud, probes, background, target
            )
        else:
            image, alpha, rgb, votes, gradient = self._cuda(
                w, k, size, probes, background, target
            )
        photo = image[..., :3] + (1 - alpha[..., None]) * background
        if not all(
            np.isfinite(a).all()
            for a in (image, alpha, photo, votes, gradient)
            if a is not None
        ):
            raise FloatingPointError("Nonfinite rendered camera observation")
        return Observation(photo, image[..., 3], alpha, rgb, votes, gradient)


def render_observation(
    bundle,
    W,
    K,
    resolution,
    *,
    background=0.0,
    eps2d=0.18,
    antialiased=False,
    device="cpu",
) -> Observation:
    """Return an original-size pinhole projection without a reference image.

    RGB is composited over the supplied background without display clipping.
    Alpha and expected camera Z are H x W, with zero depth on empty pixels.
    Depth is in the input bundle's world units. Use full-resolution pixel K.
    """
    observer = Observer(bundle, device=device, eps=eps2d, antialiased=antialiased)
    return observer(W, K, resolution, background=background)
