# SPDX-License-Identifier: MIT
"""Sampling correction for calibrated Gaussian sheets.

This handles camera opacity only. Incident visibility, geometry, materials
and the actual optical density of the volume stay independent of the camera.
"""

import math

import torch


def _check_like(reference, *vectors):
    if reference.dtype not in (torch.float32, torch.float64) or any(
        x.dtype != reference.dtype or x.device != reference.device for x in vectors
    ):
        raise ValueError("Expected matching floating-point tensors")


def sheet_ratio(means, rotation, scales, view, intrinsics, *, variance=0.09):
    """Filtered peak at this incidence divided by its face-on value.

    Use an orthonormal rotation matrix with principal directions in
    its columns, positive activated scales and zero-skew intrinsics.
    The view transforms world points into camera coordinates. Match the
    pixel variance to the classic Gaussian rasterizer. Do not also apply
    the rasterizer's own opacity compensation.

    For a broad sheet, grazing incidence can compress one projection to
    much less than a pixel. Adding variance to the image covariance expands
    that footprint while the peak stays fixed. The projected area fraction
    cancels this growth. Divide by the fraction on the sheet's two broad
    axes, at the same distance and pixel scale, so an already calibrated
    normal view keeps the same peak. Elongated cylinders are intentionally
    exempt. An insufficiently observed site receives no correction after calibration.
    """
    n = len(means)
    if means.shape != (n, 3) or scales.shape != (n, 3) or rotation.shape != (n, 3, 3):
        raise ValueError("Expected N points, principal rotations and axis scales")
    if view.shape != (4, 4) or intrinsics.shape != (3, 3):
        raise ValueError("Expected one camera and intrinsics")
    _check_like(means, rotation, scales, view, intrinsics)
    if not math.isfinite(variance) or variance <= 0:
        raise ValueError("Expected a positive pixel variance")
    tiny = torch.finfo(means.dtype).tiny
    cam = means @ view[:3, :3].T + view[:3, 3]
    z = cam[:, 2]
    safe_z = torch.where(z > 0, z, torch.ones_like(z))
    focal = intrinsics.diagonal()[:2]
    J = (view[:2, :3] - (cam[:, :2] / safe_z[:, None])[:, :, None] * view[2, :3]) * (
        focal / safe_z[:, None]
    )[:, :, None]
    root = rotation * scales[:, None, :]
    a, b = (J @ root).unbind(1)
    # Cross product avoids catastrophic cancellation of the Gram determinant.
    area2 = torch.linalg.cross(a, b, dim=-1).square().sum(-1)
    trace = a.square().sum(-1) + b.square().sum(-1)
    ratio2 = area2.clamp_min(tiny) / (area2 + variance * (trace + variance))
    low, mid, high = scales.sort(-1).values.unbind(-1)
    pitch2 = (focal[0] * focal[1]) / safe_z.square()
    u, v = pitch2 * mid.square(), pitch2 * high.square()
    face2 = (u / (u + variance)) * (v / (v + variance))
    correction = (ratio2 / face2.clamp_min(tiny)).clamp(tiny, 1.0).sqrt()
    t = ((mid / low.clamp_min(tiny) - 3.0) / 7.8).clamp(0.0, 1.0)
    gate = t.square() * (3.0 - 2.0 * t)
    return torch.where(z > 0, 1.0 - gate * (1.0 - correction), torch.ones_like(gate))


def paired_observation(dark, photo, plate, background):
    """Transmission, normalized dark level and confidence from linear RGB.

    Supply two registered images against different backings. Estimate
    spatially varying backing colors before decoding. Backings can be
    either constant colors or images. Inconsistent pairs lose weight.
    """
    if dark.ndim != 3 or dark.shape[-1] != 3 or photo.shape != dark.shape:
        raise ValueError("Expected paired H by W RGB arrays")
    if any(v.shape not in ((3,), dark.shape) for v in (plate, background)):
        raise ValueError("Expected two backdrops, constant or per-pixel")
    _check_like(dark, photo, plate, background)
    delta = plate - background
    change = photo - dark
    trans = ((change * delta).sum(-1) / delta.square().sum(-1).clamp_min(0.05)).clamp(
        0, 1
    )
    off_axis = (change - trans[..., None] * delta).abs().mean(-1)
    trust = 1.0 / (1.0 + (off_axis / 0.033).square())
    y = dark.new_tensor([0.21, 0.72, 0.07])
    base = (dark @ y) / (delta @ y).clamp_min(0.10)
    return trans, base, trust


@torch.enable_grad()
def sample_weights(opacity, rasterize, observed):
    """Derive both weights in one backward pass per training camera.

    Call rasterize(opacity, features) using the same classic Gaussian
    compositor as display. Inputs are activated opacity and one zero
    feature per site. Return (image, alpha) without a background.
    Include all sites and select eligible entries after this call.
    Run outside inference mode.

    Sensitivity is the response to a log-peak perturbation over a
    brighter backing. Interior weight measures a site's existing
    contribution to opaque regions. It protects the original mixture
    when a site overlaps the object at one angle and sky at another.
    """
    measured, base, trust = observed
    if (
        opacity.ndim != 1
        or measured.ndim != 2
        or any(a.shape != measured.shape for a in (base, trust))
    ):
        raise ValueError("Expected one opacity per site and matching images")
    _check_like(opacity, measured, base, trust)
    peak = opacity.detach().requires_grad_(True)
    feature = torch.zeros_like(opacity[:, None], requires_grad=True)
    image, alpha = rasterize(peak, feature)
    shape = measured.shape
    if any(v.shape not in (shape, (*shape, 1)) for v in (image, alpha)):
        raise ValueError("Expected one raster feature and one opacity per pixel")
    image = image.reshape(shape)
    alpha = alpha.reshape(shape)
    with torch.no_grad():
        trans = (1.0 - alpha).clamp(0, 1)
        surface = alpha.pow(4) * (1.0 - measured).pow(4)
        response = 0.5 * trust * (trans >= 0.00012) / (trans + base + 0.00045).sqrt()
    da, dw = torch.autograd.grad((alpha, image), (peak, feature), (response, surface))
    return (da * opacity.detach()).clamp_min(0.0), dw[:, 0].clamp_min(0.0)


def coverage_moments(ratio, sensitivity, interior):
    """Sum over training views only to obtain two matrices per site.

    Return N by 2 by 3. Each symmetric 2 by 2 matrix has three entries
    (00, 01, 11) using the basis (1, log ratio). The two matrices describe
    sensitivity and existing foreground contributions, respectively.
    """
    if (
        ratio.ndim != 1
        or sensitivity.shape != ratio.shape
        or interior.shape != ratio.shape
    ):
        raise ValueError("Expected matching vectors")
    _check_like(ratio, sensitivity, interior)
    r = ratio.clamp_min(0.01).log()
    weights = torch.stack((sensitivity, interior), dim=-1)
    return (
        weights[..., None]
        * torch.stack((torch.ones_like(r), r, r.square()), dim=-1)[:, None]
    )


def _box(a, b, c, d, e, hi):
    # Minimize the quadratic on its four faces if the stationary point
    # is infeasible. Clipping the coordinates separately misses the effect
    # of the off-diagonal coefficient.
    det = (a * c - b.square()).clamp_min(torch.finfo(a.dtype).tiny)
    x, y = (c * d - b * e) / det, (a * e - b * d) / det
    lo = torch.full_like(hi, -1.22)
    left = ((e - b * lo) / c).clamp(0.0, 1.0)
    right = ((e - b * hi) / c).clamp(0.0, 1.0)
    bottom = (d / a).clamp(lo, hi)
    top = ((d - b) / a).clamp(lo, hi)
    u = torch.stack([x.clamp(lo, hi), lo, hi, bottom, top], dim=1)
    v = torch.stack(
        [y.clamp(0.0, 1.0), left, right, torch.zeros_like(y), torch.ones_like(y)], dim=1
    )
    value = (
        a[:, None] * u.square()
        + 2.0 * b[:, None] * u * v
        + c[:, None] * v.square()
        - 2.0 * (d[:, None] * u + e[:, None] * v)
    )
    j = value.argmin(1, keepdim=True)
    return torch.cat([u.gather(1, j), v.gather(1, j)], dim=1)


def fit_sheet_density(opacity, moments, *, protection=0.042):
    """Fit log-peak offset and correction strength for each calibrated site.

    The exterior objective targets a conserved projected footprint. The
    interior objective limits first-order change of the original mixture.
    The result is used for camera draws only. It must not change material
    parameters, geometry, or light-space shadows.
    """
    if opacity.ndim != 1 or moments.shape != (len(opacity), 2, 3):
        raise ValueError("Expected one peak and two packed matrices per site")
    _check_like(opacity, moments)
    if not math.isfinite(protection) or protection < 0.0:
        raise ValueError("Expected nonnegative foreground protection")
    m, b, c = moments[:, 0].unbind(-1)
    w, u, v = moments[:, 1].unbind(-1)
    # Center the unit filter response over the observed angles. Ridge
    # terms stabilize ill-conditioned and poorly sampled directions.
    offset = -b / (m + 0.45)
    p = 0.27 * m + 0.007
    q = 0.27 * b
    r = 0.27 * c + 0.004
    d = p * offset + q
    e = q * offset + r
    ridge = 0.002 * (m + 0.12)
    hi = (0.99995 / opacity.clamp_min(1.0e-6)).log().clamp_min(0.0)
    fit = _box(
        p + ridge + protection * w,
        q + protection * u,
        r + 0.055 * ridge + protection * v,
        d,
        e,
        hi,
    )
    valid = (m >= 0.11) & (c >= 0.0001) & (opacity > 1.0 / 255)
    return torch.where(valid[:, None], fit, 0.0)


def sample_sheet_density(opacity, ratio, fit):
    """Apply calibrated sampling to a single camera projection."""
    if (
        opacity.ndim != 1
        or ratio.shape != opacity.shape
        or fit.shape != (len(opacity), 2)
    ):
        raise ValueError("Expected matching opacity, ratio and calibration")
    _check_like(opacity, ratio, fit)
    return (
        opacity * (fit[:, 0] + fit[:, 1] * ratio.clamp_min(1.0e-7).log()).exp()
    ).clamp(0.0, 1.0)
