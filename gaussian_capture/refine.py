# SPDX-License-Identifier: MIT
"""Resolve fine structure at fixed camera calibration on a saved splat-bundle.

The two independent passes are useful when a free reconstruction is correct
at capture resolution but exposes broad supports at profile incidence.
Split long footprints and redistribute capacity by tomographic error first.
With paired photographic/composited RGB, disambiguate transmittance from
pigment and penalize unsupported planar material in the second pass.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .backing import PhotographicBacking, local_plate
from .bundle import read_bundle, validate_bundle, write_bundle
from .carve import below_cut
from .directional import choose_axes
from .error_volume import ErrorGuide, ErrorVolume, relocate_splats
from .freespace import _draw_freespace
from .geometry import quat_to_rotmat
from .losses import at_rate, hold_views, make_optimizer, sobel_edge_loss, ssim_map
from .sampling import bundle_weights, draw_epoch
from .surface import Surface
from .surface_hold import SurfaceHold
from .transmission import constrain
from .visibility import fingerprint, observation_ids


def pixel_scale(bundle):
    """World units per reference pixel. Exclude every reserved view."""
    ids = observation_ids(bundle)
    centre = np.median(bundle.splats["x"], axis=0)
    w = bundle.W[ids]
    depth = w[:, 2, :3] @ centre + w[:, 2, 3]
    focal = bundle.K[ids, 0, 0]
    if not np.isfinite(np.r_[depth, focal]).all() or min(depth.min(), focal.min()) <= 0:
        raise ValueError("Invalid training camera or volume behind camera")
    return float(np.median(depth / focal)), float(np.median(depth))


def _logit(x):
    return torch.logit(x.clamp(0.00001, 0.99999))


@torch.no_grad()
def bisect(field, ids, axes, distance=0.77):
    """Split a Gaussian along a principal axis, preserving first and second
    spatial moments and integrated density before nonlinear compositing.
    """
    if not 0 < distance < np.sqrt(0.75):
        raise ValueError("Cannot preserve child opacity at this separation")
    original, q, scale, opacity, *extra = field
    centre = original[ids]
    seq = torch.arange(len(ids), device=ids.device)
    offset = distance * quat_to_rotmat(q[ids])[seq, :, axes] * scale[ids, axes, None]
    changes = np.sqrt(1.0 - distance**2)
    x = original.clone()
    s = scale.clone()
    o = opacity.clone()
    s[ids, axes] *= changes
    o[ids] *= 0.5 / changes
    x[ids] = centre - offset
    return [torch.cat((x, centre + offset))] + [
        torch.cat((a, a[ids])) for a in [q, s, o, *extra]
    ]


def _long_axes(field, pixel, budget):
    for i, fraction in enumerate((0.26, 0.35, 0.39)):
        sizes, axes = field[2].sort(1, descending=True)
        ids = torch.where(
            (sizes[:, 0] > pixel * (8 - 0.75 * i))
            & (sizes[:, 1] > pixel * 1.05)
            & (field[3] > 0.025)
        )[0]
        count = (
            round(budget * fraction)
            if i < 2
            else budget - round(budget * 0.26) - round(budget * 0.35)
        )
        if not count or not len(ids):
            continue
        if len(ids) > count:
            rank = sizes[ids, 0] * field[3][ids].sqrt()
            ids = ids[rank.topk(count).indices]
        field = bisect(field, ids, axes[ids, 0])
    return field


def _sh_gate(harmonics, ratio, mass=None):
    strength = harmonics.flatten(1).norm(dim=-1)
    if mass is not None:
        strength *= mass / (mass + 25.0)
    count = int(len(strength) * ratio)
    mask = torch.zeros_like(strength, dtype=torch.bool)
    mask[strength.topk(count).indices] = True
    mask &= strength > 0
    harmonics[~mask] = 0.0
    return mask


@torch.no_grad()
def exterior_votes(x, pair, cameras, intrinsics, target, bg, closed, ignored=None):
    """Agreement of calibrated empty-space rays at primitive centres.

    A ray through a cut boundary need not be empty in a new pose. Count only
    measured rays, separately at point support and across a 5x5 footprint.
    `ignored(j)` marks pixels of a view that tell nothing about its rays.
    """
    count = x.new_zeros(len(x))
    total = count.clone()
    point = count.clone()
    for j in pair.indices:
        coverage, trust = pair.matte(j, target(j), bg)
        empty = (coverage < 0.081) & (trust > 0.72)
        if not closed:
            obj = (coverage[..., 0] > 0.24).cpu().numpy()
            cut = torch.as_tensor(below_cut(obj, jump=9), device=x.device)
            empty &= ~cut[..., None]
        skip = None if ignored is None else ignored(j)
        if skip is not None:
            empty &= ~skip[..., None]
        border = F.max_pool2d((~empty).float().permute(2, 0, 1), 5, 1, 2)[0]
        p = x @ cameras[j, :3, :3].T + cameras[j, :3, 3]
        uv = p @ intrinsics[j].T
        a = uv[:, :2] / uv[:, 2:].clamp_min(1.0e-4)
        ij = a.long()
        height, width = empty.shape[:2]
        valid = (
            (a[:, 0] >= 3)
            & (a[:, 1] >= 3)
            & (a[:, 0] < width - 3)
            & (a[:, 1] < height - 3)
            & (p[:, 2] > 1)
        )
        col, row = ij[:, 0].clamp(0, width - 1), ij[:, 1].clamp(0, height - 1)
        point += valid * empty[row, col, 0]
        count += valid * (1 - border[row, col])
        total += valid
    return count / total.clamp_min(1), point / total.clamp_min(1)


def footprint_support(scale, pixel, empty, point):
    """Reject repeated contradictions, with more caution for narrow filaments."""
    axes = scale.sort(1).values
    sheet = ((axes[:, 1] / axes[:, 0] - 2.0) / 4.5).clamp(0, 1)
    sheet *= ((axes[:, 2] / pixel - 1.0) / 1.3).clamp(0, 1)
    penalty = 0.38 * empty + (0.45 * point + 0.95 * empty) * sheet
    risk = ((point + 0.7 * empty - 0.009) / 0.058).clamp(0, 1)
    t = ((penalty - 0.06) / 0.15).clamp(0, 1)
    return (1 - t.square() * (3 - 2 * t)).clamp(0, 1), risk


def limit_scale(log_scale, pixel, risk):
    """Clamp thickness, then aspect ratios, preserving the rotation frame."""
    v, order = log_scale.sort(1)
    thin = v[:, 0].maximum((pixel * (0.095 + 0.065 * risk)).log())
    mid = (thin + (20.0 - 14.0 * risk).log()).clamp_min(np.log(pixel))
    # Keep the length of supported filaments while thickening a subpixel
    # minor axis. A wide sheet is still bounded in both long directions.
    linear = (2.0 - (v[:, 1] - v[:, 0]).exp()).clamp(0, 1)
    aspect = 30.0 - 15.0 * risk + 6.0 * linear * (1.0 - risk)
    high = (thin + aspect.log()).clamp_min(np.log(1.9 * pixel))
    goal = torch.stack([thin, v[:, 1].minimum(mid), v[:, 2].minimum(high)], dim=1)
    return goal.scatter(1, order, goal)


def _paired_error(pair, j, target, bg, image, alpha, transmission=False, ignored=None):
    coverage, trust = pair.matte(j, target, bg)
    if ignored is not None:
        trust = trust * ~ignored[..., None]
        coverage = torch.where(ignored[..., None], alpha.detach(), coverage)
    photo = pair.frames[pair.indices[j]].float() / 255.0
    plate = local_plate(target, photo, pair.colors[pair.indices[j]], bg)
    residual = image + (1 - alpha) * (plate - bg) - photo
    if ignored is not None:
        residual = residual * ~ignored[..., None]
    edge = F.max_pool2d((1 - coverage).permute(2, 0, 1), 17, 1, 8).permute(1, 2, 0)
    trust = trust * (0.04 + 0.96 * (edge * 9).clamp(0.0, 1.0))
    coverage_loss = (((alpha - coverage).square() + 0.0001).sqrt() * trust).mean()
    photo_loss = ((residual.square() + 0.00006).sqrt() * trust).mean()
    if transmission:
        # Lift the weak derivative of opacity through saturated stacks.
        tau = -torch.log((1 - alpha).clamp_min(2.0e-5))
        bound = -torch.log((1 - coverage).clamp_min(1.0e-3))
        barrier = (tau - bound - 0.48).clamp_min(0.0) * trust * (coverage < 0.6)
        edge_alpha = sobel_edge_loss(
            alpha.expand(-1, -1, 3), coverage.expand(-1, -1, 3)
        )
        return (
            0.38 * coverage_loss
            + photo_loss
            + 4 * (residual.square() * trust).mean()
            + 0.23 * sobel_edge_loss(photo + residual, photo)
            + 0.058 * barrier.mean()
            + 0.085 * edge_alpha
        )
    return (
        0.86 * coverage_loss
        + 1.1 * photo_loss
        + 5.0 * (residual.square() * trust).mean()
    )


class _Allocator:
    """Accumulate two complete passes of evidence before any relocation."""

    def __init__(self, x, labels, frames, budget, pixel, depth, seed):
        vol = ErrorVolume(
            x.detach().cpu().numpy(),
            budget,
            pixel=2.5 * pixel,
            distance=depth,
            steps=frames * 2,
            seed=seed,
            device=x.device,
        )
        self.guide = ErrorGuide(vol, len(x), warmup=frames, seed=seed)
        self.votes = x.new_zeros((len(np.unique(labels)), len(x), 3))
        self.pull = x.new_zeros((len(x), 2))

    def observe(self, means, field, w, k, image, target, take):
        g = means.absgrad[0].norm(dim=-1)
        self.pull += torch.stack((g, (g > 0).float()), 1)
        self.guide.observe(*field[:4], w, k, image, target, votes=self.votes[take])

    @torch.no_grad()
    def apply(self, params, opt, pixel, ref, glossy, first, limit, record=None):
        idle = self.guide.redundant(torch.ones_like(glossy), share=0.12, floor=0.018)
        span = first.exp().amax(1)
        good = (
            (~idle)
            & (self.guide.weight > 1)
            & (span > 0.36 * pixel)
            & (span < 4 * pixel)
        )
        rank = self.pull[:, 0] / self.pull[:, 1].clamp_min(1.0)
        sources = self.guide.sources(rank, int(idle.sum()), good)
        if record is None and not len(sources):
            return
        dest = torch.where(idle)[0][: len(sources)]
        sizes, axes = params[2][sources].exp().sort(descending=True)
        choice = choose_axes(axes, sizes, self.votes[:, sources])[:, 0]
        if record is not None:
            record(self.guide, self.votes, rank, good, idle, sources, dest, choice)
        if not len(sources):
            return
        relocate_splats(params, opt, sources, dest, axis=choice)
        ref[dest] = params[0][dest]
        ref[sources] = params[0][sources]
        limit[dest] = limit[sources]
        first[dest] = first[sources]
        glossy[dest] &= glossy[sources]
        if len(params) > 5:
            params[5][~glossy] = 0.0
        print(
            "reallocated",
            len(sources),
            "off principal axis",
            int((choice != axes[:, 0]).sum()),
        )


def refine_cloud(
    bundle,
    targets,
    *,
    background,
    photos=None,
    epochs=12,
    extra=0,
    error_budget=0,
    crossing=None,
    elevation=None,
    view_ratio=1.0,
    strength=1.0,
    transmission=False,
    opaque_edges=False,
    seed=101,
    hold=None,
    device="cuda",
    _evidence=None,
):
    """Optimize native RGB; paired mode accepts aligned original RGB photographs.

    Each stage only reads pixels at the training indices. The optional
    tomographic pass changes material locations, so run it before measuring
    free-space contradictions from photographic plates. A `hold` keeps splats
    on a measured surface, see `surface_hold`.
    """
    b = bundle
    w, h = b.resolution
    if targets.shape != (b.num_views, h, w, 3) or targets.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 targets in calibration order")
    if b.sh_degree not in {0, 3} or not all(
        np.isfinite(b.splats[k]).all() for k in b.splats
    ):
        raise ValueError("Expected finite DC or degree-three splats")
    if (
        epochs < 1
        or min(extra, error_budget) < 0
        or not 0 <= view_ratio <= 1
        or not np.isfinite(strength)
        or strength < 0
    ):
        raise ValueError("Invalid refinement settings")
    if transmission and photos is None:
        raise ValueError("Transmission requires aligned photographs")
    if transmission and opaque_edges:
        raise ValueError("Choose either opaque outlines or strand transmission")
    if opaque_edges and photos is None:
        raise ValueError("Opaque edges require paired photographs")
    if error_budget and (photos is not None or epochs < 3):
        raise ValueError(
            "Redistribution needs at least three epochs without paired plates"
        )
    if np.shape(background) != (3,) or not np.all(
        (np.asarray(background) >= 0) & (np.asarray(background) <= 1)
    ):
        raise ValueError("Expected RGB background in [0,1]")
    ids = observation_ids(b)
    meta = b.manifest.get("metadata", {})
    _, labels = np.unique(b.take_ids, return_inverse=True)
    coverage = bundle_weights(b, ids, crossing=crossing, elevation=elevation)
    pixel, depth = pixel_scale(b)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    def cast(x):
        return torch.tensor(x, device=device, dtype=torch.float32)

    cameras, k, bg = cast(b.W), cast(b.K), cast(background)

    def target(j):
        return cast(targets[j]) / 255.0

    names = "xqsoc" + ("H" if b.sh_degree else "")
    initial = _long_axes([cast(b.splats[key]) for key in names], pixel, extra)
    pair = None
    if photos is not None:
        pair = PhotographicBacking(photos, targets.shape, ids, device)
    if opaque_edges:
        from .opaque import opaque_rim

        initial = opaque_rim(initial, pair, cameras, k, target, bg)
    x, q, scale, opacity, rgb = initial[:5]
    s = scale.log()
    o, c = _logit(opacity), _logit(rgb)
    params = [x, q, s, o, c, *initial[5:]]
    glossy = (
        _sh_gate(params[5], view_ratio)
        if len(params) > 5
        else torch.zeros_like(o, dtype=torch.bool)
    )
    first = s.clone()
    ref = x.clone()
    span = scale.amax(1)
    if photos is not None:
        closed = meta.get("closed_subject", False)
        if transmission:
            opacity, ceiling_o, supported = constrain(
                initial, pair, cameras, k, target, bg, closed, _draw_freespace,
                None if hold is None else hold.ignored,
            )  # fmt: skip
            o.copy_(_logit(opacity))
            gate = supported.to(o)
            max_log = _logit(ceiling_o)
            limit = 0.95 * pixel + 0.64 * span.clamp(0.35 * pixel, 3 * pixel)
        else:
            empty, point = exterior_votes(
                x, pair, cameras, k, target, bg, closed, None if hold is None else hold.ignored
            )
            gate, risk = footprint_support(scale, pixel, empty, point)
            if opaque_edges:
                # A small number of shifted outlines must not carve off good
                # material. Repeated clear rays outside the whole footprint
                # are evidence even at a cut that moves between views.
                clear, _ = exterior_votes(x, pair, cameras, k, target, bg, True)
                gate *= (1 - ((clear - 0.15) / 0.09).clamp(0, 1))
                risk = torch.maximum(risk, ((clear - 0.01) / 0.055).clamp(0, 1))
                glossy &= risk < 0.5
            limit = 1.23 * pixel + span.clamp(0.3 * pixel, 2.6 * pixel) * 0.6
        probs = 0.73 * coverage + 0.27 / len(ids)
        rates = [0.018 * pixel, 0.001, 0.007, 0.046, 0.022, 0.001]
        if transmission:
            rates = [0.016 * pixel, 0.0033, 0.007, 0.058, 0.023, 0.0011]
    else:
        gate = torch.ones_like(o)
        limit = (0.4 * pixel + 1.3 * span).clamp(0.4 * pixel, 2.3 * pixel)
        probs = 0.6 * coverage + 0.4 / len(ids)
        rates = [0.012 * pixel, 0.0014, 0.005, 0.028, 0.022, 0.0015]
    opt = make_optimizer(list(zip(params, rates)))

    def field():
        return [
            x,
            F.normalize(q, dim=1),
            s.exp().clamp(0.035 * pixel, 24.0 * pixel),
            o.sigmoid() * gate,
            c.sigmoid(),
            *params[5:],
        ]

    def record(guide, *decision):
        from .error_evidence import snapshot

        _evidence.update(snapshot(guide, field()[:4], *decision))

    allocator = (
        _Allocator(x, labels, len(ids), error_budget, pixel, depth, seed)
        if error_budget
        else None
    )
    step = 0
    for ep in range(epochs):
        for j in draw_epoch(ids, rng, None if pair is None and ep < 2 else probs):
            j = int(j)
            t = step / (epochs * len(ids))
            tail = min(1.0, (1 - t) * 1.55)
            rate = (
                0.08 + 0.92 * tail**1.2
                if pair
                else 0.055 + 0.945 * min(1.0, (1 - t) * 1.4) ** 1.45
            )
            at_rate(opt, rate)
            opt.zero_grad(set_to_none=True)
            f = field()
            result = _draw_freespace(
                f,
                cameras[j],
                k[j],
                bg,
                res=(w, h),
                with_alpha=pair is not None,
                absgrad=allocator is not None,
            )
            image = result[0] if allocator or pair else result
            shown = target(j)
            goal = shown if hold is None else hold.fair(j, image, shown)
            err = image - goal
            loss = (
                0.65 * (err.square() + 0.00004).sqrt().mean()
                + 3.4 * err.square().mean()
            )
            loss = (
                loss
                + 0.26 * (1 - ssim_map(image, goal).mean())
                + 0.24 * sobel_edge_loss(image, goal)
            )
            if pair:
                weight = 0.58 + 0.42 * tail if transmission else 0.16 + 0.84 * tail
                loss = loss + strength * weight * _paired_error(
                    pair, j, shown, bg, image, result[1], transmission,
                    None if hold is None else hold.ignored(j),
                )  # fmt: skip
                if opaque_edges:
                    coverage_j, trust_j = pair.matte(j, shown, bg)
                    loss = loss + (trust_j * (result[1] - coverage_j).abs()).mean()
            loss.backward()
            if allocator:
                allocator.observe(
                    result[1], f, cameras[j], k[j], image, goal, labels[j]
                )
            if len(params) > 5:
                hold_views(params[5], glossy)
            opt.step()
            with torch.no_grad():
                delta = x - ref
                x.copy_(
                    ref
                    + delta
                    * (limit / delta.norm(dim=-1).clamp_min(1e-6)).clamp_max(1.0)[
                        :, None
                    ]
                )
                if transmission:
                    o.copy_(torch.minimum(o, max_log))
                    s.copy_(first + (s - first).clamp(-0.47, 0.35))
                elif pair:
                    s.copy_(limit_scale(s, pixel, risk).clamp_max(np.log(5.75 * pixel)))
                else:
                    ceiling = np.log(5.75 * pixel)
                    high = first.clamp_min(ceiling)
                    high = high + (ceiling - high) * min(1.0, 2.4 * t)
                    s.copy_(torch.minimum(high, s.clamp_min(np.log(0.155 * pixel))))
                if hold is not None:
                    hold.apply(x, q, s, o)
                if opaque_edges:
                    floor = min(0.26 * pixel, hold.thickness) if hold is not None else 0.26 * pixel
                    s.clamp_min_(float(np.log(floor)))
                    c.copy_(_logit(torch.lerp(c.sigmoid(), rgb, 0.06 * risk[:, None])))
            step += 1
        print(
            "epoch",
            ep + 1,
            "count",
            len(x),
            "loss",
            round(float(loss.detach()), 6),
            flush=True,
        )
        if allocator and ep == 1:
            allocator.apply(
                params, opt, pixel, ref, glossy, first, limit,
                record if _evidence is not None else None,
            )
            allocator = None
            if hold is not None:
                hold.forget()
    valid = gate >= 0.002
    if not valid.any():
        raise ValueError("No supported primitives")
    result = {key: v.detach()[valid].cpu().numpy() for key, v in zip(names, field())}
    if not all(np.isfinite(a).all() for a in result.values()):
        raise FloatingPointError("Diverged refinement")
    return result


def refine_bundle(
    source,
    targets,
    out,
    *,
    photos=None,
    export_ply=True,
    surface=None,
    surface_band=0.3,
    save_error_evidence=False,
    **kwargs,
):
    b = read_bundle(source)
    if Path(out).exists() and (not Path(out).is_dir() or any(Path(out).iterdir())):
        raise FileExistsError("Refine into a new directory")
    if save_error_evidence and not kwargs.get("error_budget"):
        raise ValueError("Saving error evidence requires a positive error budget")

    def stack(p):
        return np.load(p, allow_pickle=False, mmap_mode="r")

    hold = None
    if surface is not None:
        device = kwargs.get("device", "cuda")
        hold = SurfaceHold(Surface.load(surface), band=surface_band, device=device)
        hold.witness(b.W, b.K, stack(targets), kwargs["background"], ids=observation_ids(b))
    evidence = {} if save_error_evidence else None
    frames = stack(targets)
    splats = refine_cloud(
        b,
        frames,
        photos=None if photos is None else stack(photos),
        hold=hold,
        _evidence=evidence,
        **kwargs,
    )
    meta = dict(b.manifest.get("metadata", {}))
    stage = {key: v for key, v in kwargs.items() if key != "device"}
    stage.update(geometry=fingerprint(b), paired=photos is not None)
    if hold is not None:
        stage["surface_band"] = surface_band
    if save_error_evidence:
        from .error_evidence import save_evidence

        stage["error_evidence"] = save_evidence(out, b, frames, splats, stage, evidence)
    meta["refinements"] = [*meta.get("refinements", []), stage]
    if kwargs.get("elevation") is not None:
        meta["elevation_weight"] = kwargs["elevation"]
    if kwargs.get("crossing") is not None:
        meta["crossing"] = kwargs["crossing"]
    return write_refinement(b, out, splats, meta, export_ply)


def write_refinement(b, out, splats, meta, export_ply):
    """Retain the calibrated sensors, world orientation and untouched splits."""
    dest = write_bundle(
        out,
        W=b.W,
        K=b.K,
        splats=splats,
        resolution=b.resolution,
        units=b.manifest["units"],
        axes=b.manifest["axes"],
        world_up=b.world_up,
        points_mm=b.points_mm,
        colors_u8=b.colors_u8,
        frame_paths=[p.resolve() for p in b.frame_paths],
        matte_paths=[p.resolve() for p in b.matte_paths],
        stills=b.stills,
        metadata=meta,
        splits=b.splits,
        export_ply=export_ply,
    )
    issues = validate_bundle(dest)
    if issues:
        raise RuntimeError(", ".join(issues))
    return dest
