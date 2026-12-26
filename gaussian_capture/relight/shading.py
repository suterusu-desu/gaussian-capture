"""Reflection and transmission of one point, strictly linear in the light.

Surfaces are a wet coat over a rough dielectric over a diffuse body. Each layer
receives only the light that the one above lets through, on the way in and on the
way out, so the layers together never return more than they receive. Hair is a
fiber around the long axis of its splat. The same function shades splats or pixels.
"""

from __future__ import annotations

import math

import torch

COAT_F0 = 0.04
# How far light travels in skin before it falls to 1/e, in mm for red, green and
# blue (Jensen et al. 2001, measured on skin).
SCATTER_MM = (3.67, 1.37, 0.68)


def reflected(mu, alpha, f0):
    """Share of light from direction cosine `mu` that a GGX surface reflects.

    Five numbers fitted to our own quadrature of the lobe, for F0 below 0.05 and
    roughness from 0.05 to 0.9. The largest error is 0.045.
    """
    edge = (1.0 - mu).clamp(0.0, 1.0)
    rim = edge**4.75 / (1.0 + 20.0 * alpha**1.116 * edge**3.12)
    return f0 * (1.0 - 0.88 * alpha) + (1.0 - f0) * rim


def fiber_reflected(cosine, f0):
    """The same for the highlight of a fiber, `cosine` measured from its normal plane."""
    share = f0 + 0.025
    return share + (1.0 - share) * (1.0 - cosine).clamp(0.0, 1.0) ** 3.5


def widened(alpha, spread):
    """Lobe width after averaging over a round light of angular radius `spread`.

    The half vector turns half as far as the light. For a uniform disk that adds
    spread^2/16 to the slope variance alpha^2/2 of each axis.
    """
    return (alpha.square() + spread.square() / 8.0).sqrt().clamp(max=1.0)


def ggx(nl, nv, nh, vh, alpha, f0):
    """Microfacet reflection with height-correlated masking, without the cosine."""
    a2 = alpha.square()
    d = a2 / (math.pi * (nh.square() * (a2 - 1.0) + 1.0).square())
    mask = nl * (nv.square() * (1.0 - a2) + a2).sqrt()
    mask = mask + nv * (nl.square() * (1.0 - a2) + a2).sqrt()
    fresnel = f0 + (1.0 - f0) * (1.0 - vh).clamp(0.0, 1.0) ** 5
    return 0.5 * d * fresnel / mask.clamp_min(1e-6)


def softened(cosine, reach):
    """Cosine that light scattered inside the tissue carries past the terminator.

    It integrates to pi for every `reach`, so it moves light and adds none.
    """
    return (cosine + reach).clamp_min(0.0) / (1.0 + reach) ** 2


def along(directions, vectors):
    """Cosines (N, K) between K directions, shared or per point, and one vector each."""
    if len(directions) == 1:
        return vectors @ directions[0].T
    return torch.einsum("nkc,nc->nk", directions, vectors)


def strand(m, axis, view, toward, spread):
    """Fiber reflection times the cosine: a colored body lobe and one highlight.

    Splats do not know root from tip, so the highlight sits at the mirror cone
    without the tilt of the hair scales.
    """
    sin_i = along(toward, axis).clamp(-1.0, 1.0)
    sin_o = (view * axis).sum(-1, keepdim=True).clamp(-1.0, 1.0)
    cos_i = (1.0 - sin_i.square()).clamp_min(1e-6).sqrt()
    cos_o = (1.0 - sin_o.square()).clamp_min(1e-6).sqrt()
    cos_vl = along(toward, view)
    cos_phi = ((cos_vl - sin_i * sin_o) / (cos_i * cos_o)).clamp(-1.0, 1.0)
    half_phi = (0.5 * (1.0 + cos_phi)).clamp_min(0.0).sqrt()
    theta_i, theta_o = torch.asin(sin_i), torch.asin(sin_o)
    middle, cos_d = 0.5 * (theta_i + theta_o), torch.cos(0.5 * (theta_i - theta_o))
    # The same roughness as on a surface: alpha over root two is the slope deviation.
    variance = 0.5 * widened(m.roughness.square()[:, None], spread).square()
    lobe = torch.exp(-0.5 * middle.square() / variance)
    lobe = lobe / (2.0 * math.pi * variance).sqrt()
    f0 = m.specular[:, None]
    fresnel = f0 + (1.0 - f0) * (1.0 - cos_d * half_phi).clamp(0.0, 1.0) ** 5
    highlight = 0.125 * fresnel * lobe * half_phi / cos_d.square().clamp_min(1e-3)
    left = (1.0 - fiber_reflected(cos_i, f0)) * (1.0 - fiber_reflected(cos_o, f0))
    body = left / math.pi**2
    return highlight * cos_i, body * cos_i


def half_vector(nl, nv, vl, spread):
    """Signed half-vector cosine and projected radius for a finite source.

    Normalizing L + V maps one tangent of a circular light to half
    its radius, the perpendicular tangent to 1/(2 V.H) of the radius.
    Match their product with a circular footprint before calling widened,
    which already accounts for the first factor of two. This is an
    area approximation. Resolve large, partially occluded lights with
    multiple samples. A point source has zero footprint at all angles.

    Use the signed dot products even on the silhouette. Clamping one
    before forming N.H can manufacture perfect mirror alignment for a
    direction that actually lies behind the surface.
    """
    length = (2.0 + 2.0 * vl).clamp_min(1e-6).sqrt()
    nh = ((nl + nv) / length).clamp(0.0, 1.0)
    vh = (0.5 * length).clamp_max(1.0)
    return nh, vh, spread * vh.rsqrt()


def surface(m, normal, view, toward, spread):
    """Lobes times the cosine: highlight, body per color, and light from behind."""
    nl = along(toward, normal)
    nv = (view * normal).sum(-1, keepdim=True)
    # The far wall of the head can show from the inside through a gap. It returns no
    # light there. Bent normals cross that line at the outline, so fade it out.
    outside, inner = (1.0 + 20.0 * nv).clamp(0.0, 1.0), (1.0 + 2.0 * nv).clamp(0.0, 1.0)
    nh, vh, spread = half_vector(nl, nv, along(toward, view), spread)
    nv = nv.clamp(1e-3, 1.0)
    lit = nl.clamp(0.0, 1.0)

    base, film = m.roughness.square()[:, None], m.coat_roughness.square()[:, None]
    f0, wet = m.specular[:, None], m.coat[:, None]
    film_f0 = torch.full_like(f0, COAT_F0)
    enter = 1.0 - wet * reflected(lit, film, film_f0)
    leave = 1.0 - wet * reflected(nv, film, film_f0)
    under = ggx(lit, nv, nh, vh, widened(base, spread), f0)
    over = ggx(lit, nv, nh, vh, widened(film, spread), film_f0)
    highlight = (wet * over + enter * leave * under) * lit * outside

    out = inner * leave * (1.0 - reflected(nv, base, f0)) / math.pi
    body = []
    for c in range(3):
        soft = softened(nl, m.scatter[:, c, None])
        into = (1.0 - reflected(soft, base, f0)) * (
            1.0 - wet * reflected(soft, film, film_f0)
        )
        body.append(soft * into * out)
    return highlight, body, (-nl).clamp_min(0.0) * out


def gather(weights, power):
    """Sum over the K samples of a weight, one for all colors or one for each."""
    if torch.is_tensor(weights):
        weights = [weights] * 3
    return torch.stack([(w * power[..., c]).sum(1) for c, w in enumerate(weights)], 1)


def projected_bias(raw, albedo, *, maximum=0.52, budget=0.85):
    """Bound a first moment of the diffuse response in the material frame.

    On the positive hemisphere ||w - 2n/3|| <= sqrt(13)/3. The bound
    limits both amplification and attenuation, and leaves an energy
    budget above the brightest diffuse channel. It never adds power.
    """
    if not (0 <= maximum < 1 and 0 < budget <= 1):
        raise ValueError("expected a subunit contrast and positive reflectance budget")
    peak = albedo.amax(-1, keepdim=True).clamp_min(1e-6)
    contrast = (budget / peak - 1.0).clamp(0.0, maximum)
    return (3.0 / math.sqrt(13)) * contrast * raw / (
        1.0 + raw.square().sum(-1, keepdim=True)
    ).sqrt()


def diffuse_moment(normal, bias, view, toward):
    """Reciprocal material modulation for a broad directional diffuse lobe.

    With g(w) = 1 + bias dot (w - 2 n / 3), the projected hemispherical
    mean of g is exactly one. Multiply the diffuse BRDF by g(wi) g(wo).
    Integrated over outgoing directions on a Lambert substrate, the
    reflectance is therefore albedo * g(wi). Use projected_bias to keep
    this bounded. The clamp applies outside the physical hemisphere, e.g.
    when evaluating a wrapped diffuse model for subsurface transport.
    """
    off = 1.0 - (2.0 / 3.0) * (bias * normal).sum(-1, keepdim=True)
    outgoing = off + (view * bias).sum(-1, keepdim=True)
    incoming = off + along(toward, bias)
    return outgoing.clamp_min(0.0) * incoming.clamp_min(0.0)


def shade(m, normal, axis, view, light, *, parts=False, multi_lobe=False, bias=None):
    """Radiance (N, 3) toward the unit direction `view` under the rays of `light`.

    With `parts` the body, highlight and transmitted light come separately.
    """
    body, highlight, through = (normal.new_zeros(len(normal), 3) for _ in range(3))
    strands, flesh = (torch.nonzero(use)[:, 0] for use in (m.hair, ~m.hair))
    if len(strands):
        q, rays = m[strands], light[strands]
        if multi_lobe:
            from .filament import filament

            t, v = axis[strands], view[strands]
            lobe, flat = filament(
                along(rays.toward, t).clamp(-1., 1.),
                (t*v).sum(-1, keepdim=True).clamp(-1., 1.),
                along(rays.toward, v),
                q.roughness[:, None].square(), q.specular[:, None], rays.spread,
            )
        else:
            lobe, flat = strand(q, axis[strands], view[strands], rays.toward, rays.spread)
        seen = q.albedo * gather(flat * rays.shade, rays.power)
        body = body.index_add(0, strands, seen)
        seen = gather(lobe * rays.shade, rays.power)
        highlight = highlight.index_add(0, strands, seen)
    if len(flesh):
        q, rays = m[flesh], light[flesh]
        lobe, flat, behind = surface(
            q, normal[flesh], view[flesh], rays.toward, rays.spread
        )
        if bias is not None:
            gain = diffuse_moment(normal[flesh], bias[flesh], view[flesh], rays.toward)
            flat = [w * gain for w in flat]
        seen = q.albedo * gather([w * rays.shade for w in flat], rays.power)
        body = body.index_add(0, flesh, seen)
        seen = gather(lobe * rays.shade, rays.power)
        highlight = highlight.index_add(0, flesh, seen)
        left = [behind * rays.veil * torch.exp(-rays.depth / mm) for mm in SCATTER_MM]
        through = through.index_add(0, flesh, q.scatter * gather(left, rays.power))
    if parts:
        return {"body": body, "highlight": highlight, "through": through}
    return body + highlight + through
