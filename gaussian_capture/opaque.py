"""Regularize the directional colour of opaque subjects at moving outlines.

On an inconsistent silhouette one lobe can explain a patch of background
in one view and be many times brighter than the measured foreground in
another. Measure which primitives actually composite there, then estimate
their colour from the opaque interiors in *other* views of the same volume.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def diffuse_fit(gram, rhs):
    """Fit RGB = mean + gradient dot (direction - mean direction).

    Ridge on the slopes keeps unobserved angles from extrapolating wildly.
    The constant is unpenalized. Encode the three slopes in real SH order.
    """
    mass = gram[:, :1, :1].clamp_min(1e-8)
    direction = gram[:, 1:, :1] / mass
    mean = rhs[:, :1] / mass
    covariance = gram[:, 1:, 1:] / mass - direction @ direction.mT
    cross = rhs[:, 1:] / mass - direction @ mean
    slope = torch.linalg.solve(
        covariance + 0.05 * torch.eye(3, device=gram.device, dtype=gram.dtype), cross
    )
    color = (mean - direction.mT @ slope).squeeze(1)
    harmonics = torch.stack((-slope[:, 1], slope[:, 2], -slope[:, 0]), 1)
    return color.clamp(0, 1), harmonics / 0.4886025119029199


def edge_statistics(field, pair, cameras, lenses, target, background, rasterize):
    """Accumulate visible area and directional moments in training views."""
    x, q, s, o = field[:4]
    gram = x.new_zeros(len(x), 4, 4)
    rhs = x.new_zeros(len(x), 4, 3)
    area = x.new_zeros(len(x), 2)
    probe = x.new_zeros(len(x), 6, requires_grad=True)
    for j in pair.indices:
        w = cameras[j]
        photo = pair.frames[pair.indices[j]].float() / 255
        h, width = photo.shape[:2]
        coverage, trust = pair.matte(j, target(j), background)
        with torch.enable_grad():
            render, alpha, _ = rasterize(
                x,
                q,
                s,
                o,
                probe,
                w[None],
                lenses[j : j + 1],
                width,
                h,
                packed=False,
                eps2d=0.15,
                near_plane=1.0,
                far_plane=5000.0,
            )
            # An ignored backdrop ray still tells us this is an unstable edge.
            # Only the eroded, opaque region supplies foreground RGB.
            thin = torch.minimum(coverage, alpha[0].detach()) < 0.60
            edge = F.max_pool2d(thin.permute(2, 0, 1).float(), 5, 1, 2).permute(1, 2, 0)
            solid = trust * (1 - edge) * (coverage > 0.97)
            sample = torch.cat((torch.ones_like(edge), edge, solid, solid * photo), -1)
            hit = torch.autograd.grad(render[0], probe, grad_outputs=sample)[0]
        area += hit[:, :2]
        ray = F.normalize(x + w[:3, 3] @ w[:3, :3], dim=1)
        basis = torch.cat((torch.ones_like(ray[:, :1]), ray), 1)
        gram += (basis * hit[:, 2:3])[:, :, None] * basis[:, None, :]
        rhs += basis[:, :, None] * hit[:, None, 3:]
    return area, gram, rhs


@torch.no_grad()
def opaque_rim(field, pair, cameras, lenses, target, background):
    """Replace only exposed, observed colour. Positions and coverage are fixed."""
    from .raster import ensure_gsplat

    area, gram, rhs = edge_statistics(
        field, pair, cameras, lenses, target, background, ensure_gsplat()[0]
    )
    fraction = area[:, 1] / area[:, 0].clamp_min(1e-8)
    blend = ((fraction - 0.025) / 0.07).clamp(0, 1)
    blend *= (gram[:, 0, 0] / 0.25).clamp(0, 1)
    if len(field) == 5:
        mean = (rhs[:, 0] / gram[:, :1, 0].clamp_min(1e-8)).clamp(0, 1)
        return [*field[:4], torch.lerp(field[4], mean, blend[:, None])]
    color, sh = diffuse_fit(gram, rhs)
    rgb = torch.lerp(field[4], color, blend[:, None])
    h = field[5]
    low = torch.zeros_like(h)
    low[:, :3] = sh
    return [*field[:4], rgb, torch.lerp(h, low, blend[:, None, None])]
