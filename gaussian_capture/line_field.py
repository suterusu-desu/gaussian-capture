# SPDX-License-Identifier: MIT
"""Reconstruct an unoriented 3-D line field from calibrated image structure tensors."""

import torch
import torch.nn.functional as F


def line_constraints(rgb, view, intrinsics, *, noise=2 / 255):
    """Six independent entries of the weighted normal equations per pixel.

    For a pinhole image a line tangent t must satisfy g^T J R t = 0,
    where g is the image gradient and J is the projection Jacobian.
    The unknown depth multiplies the row and cancels on normalization.
    Return packed symmetric matrices in xx, xy, xz, yy, yz, zz order.
    """
    height, width = rgb.shape[:2]
    if rgb.shape != (height, width, 3) or min(width, height) < 3 or noise <= 0:
        raise ValueError("Expected an RGB image and positive noise floor")
    gray = rgb @ rgb.new_tensor([0.2126, 0.7152, 0.0722])
    kernel = rgb.new_tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]]) / 32
    grad = F.conv2d(
        F.pad(gray[None, None], (1, 1, 1, 1), mode="reflect"),
        torch.stack((kernel, kernel.T))[:, None],
    )[0]
    u, v = grad.unbind()
    # The principal direction of the local gradient tensor estimates
    # the line normal. Ignore isotropic texture and flat areas.
    a, b, c = F.avg_pool2d(torch.stack((u * u, u * v, v * v))[None], 5, 1, 2)[
        0
    ].unbind()
    gap = ((a - c).square() + 4 * b.square()).sqrt()
    weight = (gap / (a + c + noise**2)).square()
    angle = 0.5 * torch.atan2(2 * b, a - c)
    gx, gy = angle.cos(), angle.sin()
    dx = (
        torch.arange(width, device=rgb.device, dtype=rgb.dtype) + 0.5 - intrinsics[0, 2]
    )
    dy = (
        torch.arange(height, device=rgb.device, dtype=rgb.dtype)
        + 0.5
        - intrinsics[1, 2]
    )
    rows = torch.stack(
        (
            intrinsics[0, 0] * gx,
            intrinsics[1, 1] * gy + intrinsics[0, 1] * gx,
            -dx * gx - dy[:, None] * gy,
        ),
        -1,
    )
    x, y, z = F.normalize(rows @ view[:3, :3], dim=-1).unbind(-1)
    return weight[..., None] * torch.stack(
        [x * x, x * y, x * z, y * y, y * z, z * z], -1
    )


def line_solution(packed, mass):
    """Least-constrained axis and confidence, including the null-space gap.

    One pinhole view can specify a plane but never a unique world line.
    The lower two eigenvalues coincide in this case. Do not mistake
    single-view edge contrast for evidence of a 3-D tangent.
    """
    if packed.shape != (len(mass), 6) or mass.ndim != 1:
        raise ValueError("Expected one packed normal matrix and one mass per primitive")
    matrix = packed[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3)
    values, vectors = torch.linalg.eigh(matrix)
    ev = values.clamp_min(0)
    signal = ev.sum(-1)
    gap = (ev[:, 1] - ev[:, 0]) / signal.clamp_min(1e-8)
    contrast = signal / mass.clamp_min(1e-8)
    confidence = (gap * 2 * contrast.sqrt() * (mass / 3).clamp(0, 1)).clamp(0, 1)
    return vectors[:, :, 0], confidence
