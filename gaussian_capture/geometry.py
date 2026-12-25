"""Pure SO(3) and 3x3 linear algebra utilities for 3D Gaussian splatting."""

from __future__ import annotations

import torch
import torch.nn.functional as F_nn


def rodrigues(axis_angle: torch.Tensor) -> torch.Tensor:
    """Exact Rodrigues rotation matrix for (..., 3) axis-angle vectors with small-angle guard."""
    theta2 = (axis_angle * axis_angle).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-8
    a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))
    wx, wy, wz = axis_angle.unbind(-1)
    z = torch.zeros_like(wx)
    K = torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )
    I = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).expand_as(K)
    return I + a[..., None] * K + b[..., None] * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Closed-form logarithm SO(3) -> so(3) axis-angle (..., 3) via atan2."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    vee = (
        torch.stack(
            [
                R[..., 2, 1] - R[..., 1, 2],
                R[..., 0, 2] - R[..., 2, 0],
                R[..., 1, 0] - R[..., 0, 1],
            ],
            dim=-1,
        )
        * 0.5
    )
    sin_sq = (vee * vee).sum(dim=-1)
    sin_t = torch.sqrt(sin_sq + 1e-12)
    cos_t = (trace - 1.0) * 0.5
    theta = torch.atan2(sin_t, cos_t.clamp(-1.0, 1.0))
    scale = torch.where(sin_sq < 1e-7, 1.0 + sin_sq / 6.0, theta / sin_t)
    return vee * scale[..., None]


def inv_3x3_closed(M: torch.Tensor) -> torch.Tensor:
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    d, e, f = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2]
    g, h, i = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2]
    c00 = e * i - f * h
    c01 = -(d * i - f * g)
    c02 = d * h - e * g
    c10 = -(b * i - c * h)
    c11 = a * i - c * g
    c12 = -(a * h - b * g)
    c20 = b * f - c * e
    c21 = -(a * f - c * d)
    c22 = a * e - b * d
    det = a * c00 + b * c01 + c * c02
    inv_det = 1.0 / torch.where(det.abs() < 1e-7, torch.ones_like(det), det)
    adj = torch.stack(
        [
            torch.stack([c00, c10, c20], dim=-1),
            torch.stack([c01, c11, c21], dim=-1),
            torch.stack([c02, c12, c22], dim=-1),
        ],
        dim=-2,
    )
    return adj * inv_det[..., None, None]


def det_3x3_closed(M: torch.Tensor) -> torch.Tensor:
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    d, e, f = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2]
    g, h, i = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = F_nn.normalize(q, dim=-1, eps=1e-8)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)], dim=-1),
            torch.stack([2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)], dim=-1),
            torch.stack([2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)], dim=-1),
        ],
        dim=-2,
    )


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    q0 = torch.stack([1.0 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], dim=-1)
    q1 = torch.stack([m21 - m12, 1.0 + m00 - m11 - m22, m01 + m10, m02 + m20], dim=-1)
    q2 = torch.stack([m02 - m20, m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21], dim=-1)
    q3 = torch.stack([m10 - m01, m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22], dim=-1)
    qs = torch.stack([q0, q1, q2, q3], dim=-2)
    norms = (qs * qs).sum(dim=-1)
    best = norms.argmax(dim=-1)
    idx = best[..., None, None].expand(*best.shape, 1, 4)
    q = torch.gather(qs, -2, idx).squeeze(-2)
    return F_nn.normalize(q, dim=-1, eps=1e-8)


def polar_decompose_3x3(J: torch.Tensor, iters: int = 5):
    det = det_3x3_closed(J)
    bad = det <= 1e-4
    eye = torch.eye(3, device=J.device, dtype=J.dtype).expand_as(J)
    J = torch.where(bad[..., None, None], eye, J)
    U = J
    for _ in range(iters):
        U_inv_T = inv_3x3_closed(U).transpose(-1, -2)
        U = 0.5 * (U + U_inv_T)
    P_raw = U.transpose(-1, -2) @ J
    P = 0.5 * (P_raw + P_raw.transpose(-1, -2))
    return U, P
