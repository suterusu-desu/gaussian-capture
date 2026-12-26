"""Selective prefilter for edge-on Gaussian sheets in a single pinhole view."""

from __future__ import annotations

import math

import torch

from .geometry import quat_to_rotmat


def _ramp(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    u = ((x - low) / (high - low)).clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def sheet_footprint(
    means: torch.Tensor,
    quats: torch.Tensor | None,
    scales: torch.Tensor | None,
    opacity: torch.Tensor,
    view: torch.Tensor,
    intrinsics: torch.Tensor,
    *,
    eps2d: float,
    covars: torch.Tensor | None = None,
    nyquist_amplitude: float = 1 / 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return temporary world covariances and opacity for one classic 3DGS draw.

    Supply N activated quaternions (w,x,y,z) and positive principal scales or
    pass two None values and the N symmetric positive-definite world covariances
    after deformation. The latter path needs an eigensolve. Use one rigid
    world-to-camera transform, positive focal lengths, and zero skew. Pass
    exactly the rasterizer's regularization variance as eps2d.

    The result is view-dependent and must never replace the source geometry.
    Pass the returned covariance with quats=scales=None and the returned
    opacity to the rasterizer. Do not combine with a second opacity correction.

    This preserves each unoccluded Gaussian's integrated filtered alpha before
    raster cutoffs and saturation. Occlusion can still change the final image.
    The method assumes unclipped pinhole derivatives near the viewing frustum.
    """
    n = len(means)
    if means.shape != (n, 3) or opacity.shape != (n,):
        raise ValueError("Expected N×3 means and one opacity per Gaussian")
    if view.shape != (4, 4) or intrinsics.shape != (3, 3):
        raise ValueError("Expected a single 4×4 view and 3×3 intrinsics")
    if not (math.isfinite(eps2d) and eps2d > 0 and 0 < nyquist_amplitude < 1):
        raise ValueError("Require positive variance and amplitude between zero and one")
    tensors = [means, opacity, view, intrinsics]
    if covars is None:
        if (
            quats is None
            or scales is None
            or quats.shape != (n, 4)
            or scales.shape != (n, 3)
        ):
            raise ValueError("Expected N×4 quaternions and N×3 scales")
        tensors.extend([quats, scales])
    else:
        if quats is not None or scales is not None or covars.shape != (n, 3, 3):
            raise ValueError("Provide either principal axes or N×3×3 covariances")
        tensors.append(covars)
    if means.dtype not in (torch.float32, torch.float64) or any(
        t.dtype != means.dtype or t.device != means.device for t in tensors
    ):
        raise ValueError("Use one float32 or float64 dtype and one device")

    tiny = torch.finfo(means.dtype).tiny
    if covars is None:
        axes = quat_to_rotmat(quats) * scales[:, None, :]
        covars = axes @ axes.transpose(-1, -2)
        ordered = scales.sort(dim=-1).values
    else:
        ordered = torch.linalg.eigvalsh(covars).clamp_min(tiny).sqrt()
    # A filament also looks long in the image. Require a broad second axis in 3D.
    sheet = _ramp(ordered[:, 1] / ordered[:, 0].clamp_min(tiny), 4.0, 12.0)
    camera = means @ view[:3, :3].T + view[:3, 3]
    z = camera[:, 2]
    depth = torch.where(z > 0, z, torch.ones_like(z))
    focal = intrinsics.diagonal()[:2]
    slope = camera[:, :2] / depth[:, None]
    jacobian = (view[:2, :3] - slope[:, :, None] * view[2, :3]) * (
        focal / depth[:, None]
    )[:, :, None]
    mat = jacobian @ covars @ jacobian.transpose(-1, -2)
    xx = mat[:, 0, 0] + eps2d
    yy = mat[:, 1, 1] + eps2d
    xy = (mat[:, 0, 1] + mat[:, 1, 0]) * 0.5
    # Stable minor variance and projector without eigenvector sign changes.
    gap = ((xx - yy).square() + 4 * xy.square()).clamp_min(tiny).sqrt()
    major = (xx + yy + gap) * 0.5
    minor = ((xx * yy - xy.square()) / major).clamp_min(eps2d)
    gate = sheet * _ramp((major / minor).sqrt(), 2.0, 8.0) * (z > 0)
    # At half a cycle per pixel, Gaussian MTF = exp(-pi² variance / 2).
    floor = -2 * math.log(nyquist_amplitude) / math.pi**2
    extra = gate * (floor - minor).clamp_min(0.0)
    gain = (minor / (minor + extra)).sqrt()
    projector = torch.stack([major - xx, -xy, -xy, major - yy], dim=-1).reshape(n, 2, 2)
    delta = (extra / gap)[:, None, None] * projector

    # A right inverse of the pinhole Jacobian that leaves camera depth fixed.
    lift = view[:2, :3].T * (depth[:, None, None] / focal)
    widened = covars + lift @ delta @ lift.transpose(-1, -2)
    return widened, opacity * gain
