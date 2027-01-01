"""Add the fine detail of a few large photographs to a trained splat field.

An orbit video fixes shape and color all round, but one of its pixels may cover
half a millimeter. A handful of stills from other cameras resolve pores and
stubble. They were taken at another moment, or generated on their own, so they
never match the field exactly.

Each still is registered as a whole first. A smooth flow then takes care of the
last millimeter. Only what is finer than the video comes from the still. Shape,
shading and the color of larger parts stay as the video has them. Every place
takes its detail from the one still that sees it best, since the pores of two
separate pictures would blur each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .placing import blurred, drawer, place_still, slope
from .surface import facing


@dataclass
class Closeup:
    """One prepared still: its camera, the wanted picture and where it counts."""

    name: str
    W: torch.Tensor
    K: torch.Tensor
    target: torch.Tensor  # uint8 (H, W, 3)
    weight: torch.Tensor  # uint8 (H, W)


def _even(image, mask, sigma, floor=0.04):
    """Local contrast of gray (N, 1, H, W), nearly the same for any exposure.

    What is well below `floor` counts little. Faint grain of bare skin would
    otherwise pull as strongly as a lid or a lip.
    """
    mass = blurred(mask, sigma).clamp_min(1e-3)
    flat = (image - blurred(image * mask, sigma) / mass) * mask
    size = (blurred(flat.square(), 2 * sigma) / blurred(mask, 2 * sigma).clamp_min(1e-3)).sqrt()
    return flat / (size + floor)


def warped(image, flow):
    """Look up (N, C, H, W) at each pixel plus its flow (N, 2, H, W)."""
    h, w = image.shape[-2:]
    v, u = torch.meshgrid(
        torch.arange(h, device=image.device) + 0.5,
        torch.arange(w, device=image.device) + 0.5,
        indexing="ij",
    )
    grid = torch.stack(((u + flow[:, 0]) / w * 2 - 1, (v + flow[:, 1]) / h * 2 - 1), -1)
    return F.grid_sample(image, grid, mode="bicubic", padding_mode="border", align_corners=False)


def follow(a, b, mask, *, levels=(16, 8, 4), window=8.0, rounds=6, stiff=0.02):
    """Smooth flow from pixels of gray `a` to the same places in `b`.

    Both are (1, 1, H, W). `window` is the reach of the smoothing in pixels of
    each level. The finest level must stay wider than a pore, or grain of the
    field bends the pores of the still. A larger `stiff` keeps bare areas closer to the coarser level.
    """
    flow = torch.zeros(1, 2, *a.shape[-2:], device=a.device)
    for level in levels:
        small = [F.avg_pool2d(x, level) for x in (a, b, mask)]
        m = (small[2] > 0.95).to(a)
        x, y = _even(small[0], m, window), _even(small[1], m, window)
        f = F.interpolate(flow, x.shape[-2:], mode="bilinear", align_corners=False) / level
        for _ in range(rounds):
            moved = warped(y, f)
            ax, ay = slope(x)
            bx, by = slope(moved)
            gx, gy, r = 0.5 * (ax + bx), 0.5 * (ay + by), (moved - x).clamp(-2, 2)
            terms = torch.cat((gx * gx, gx * gy, gy * gy, gx * r, gy * r), 1) * m
            xx, xy, yy, xr, yr = blurred(terms, window)[0]
            extra = stiff * blurred(m, window)[0, 0] + 1e-6
            xx, yy = xx + extra, yy + extra
            det = xx * yy - xy * xy
            step = torch.stack((xy * yr - yy * xr, xy * xr - xx * yr)) / det
            f = f + step.clamp(-1.5, 1.5)[None]
        f = blurred(f * m, 0.5 * window) / blurred(m, 0.5 * window).clamp_min(1e-2)
        flow = F.interpolate(f, flow.shape[-2:], mode="bilinear", align_corners=False) * level
    return flow


def strained(flow):
    """How much a flow (1, 2, H, W) stretches or turns its surroundings."""
    across, down = slope(flow)
    return (across.square() + down.square()).sum(1, keepdim=True).sqrt()


def finer(shown, photo, mask, sigma):
    """The field's picture with everything finer than `sigma` from the photograph."""
    mass = blurred(mask, sigma).clamp_min(1e-3)
    low, own = (blurred(x * mask, sigma) / mass for x in (shown, photo))
    # The same pore is a smaller step of color on darker skin.
    gain = ((low + 0.05) / (own + 0.05)).clamp(0.6, 1.6)
    return (low + (photo - own) * gain).clamp(0, 1), (low - own).abs().amax(1, keepdim=True)


def share(quality, depth, W, K, *, reach=3.0, soft=0.02):
    """How far each view owns what it sees, from 0 to 1.

    `quality` and `depth` are lists of (H, W). A view loses a place to another
    one that also sees it, at a better quality.
    """
    result = []
    for i, (q, z) in enumerate(zip(quality, depth, strict=True)):
        h, w = z.shape
        v, u = torch.meshgrid(
            torch.arange(h, device=z.device) + 0.5,
            torch.arange(w, device=z.device) + 0.5,
            indexing="ij",
        )
        k = K[i]
        p = torch.stack(((u - k[0, 2]) / k[0, 0] * z, (v - k[1, 2]) / k[1, 1] * z, z), -1)
        p = (p - W[i][:3, 3]) @ W[i][:3, :3]
        best = torch.zeros_like(q)
        for j, (other, far) in enumerate(zip(quality, depth, strict=True)):
            if i == j:
                continue
            y = p @ W[j][:3, :3].T + W[j][:3, 3]
            grid = torch.stack(
                (
                    (y[..., 0] / y[..., 2] * K[j][0, 0] + K[j][0, 2]) / far.shape[1] * 2 - 1,
                    (y[..., 1] / y[..., 2] * K[j][1, 1] + K[j][1, 2]) / far.shape[0] * 2 - 1,
                ),
                -1,
            )[None]
            there = F.grid_sample(
                torch.stack((other, far))[None], grid, mode="nearest", align_corners=False
            )[0]
            best = torch.maximum(best, there[0] * ((there[1] - y[..., 2]).abs() < reach))
        own = ((q - best) / soft * 0.5 + 0.5).clamp(0, 1)
        result.append(own * (q > 0))
    return result


def _gray(image):
    return (image * image.new_tensor([0.3, 0.6, 0.1]).view(1, 3, 1, 1)).sum(1, keepdim=True)


@torch.no_grad()
def prepare(
    draw, photos, W, K, center, unit, *, priority=None, side=1024, coarse=2.0, say=lambda *text: None,
    color_views=(),
):  # fmt: skip
    """Register stills on a field and make the pictures it should show.

    `draw(W, K, size)` returns color, alpha and depth, (N, C, H, W), on a flat
    backdrop. `photos` holds uint8 (H, W, 3) arrays, `unit` the world units per
    millimeter and `coarse` the size in mm below which the detail of the still
    replaces that of the field. The cameras only need to be roughly right. Of
    two stills that see a place equally well, the one of higher `priority` has it.
    """
    ready = []
    device = W.device
    for i, photo in enumerate(photos):
        full = torch.as_tensor(np.array(photo), device=device).permute(2, 0, 1)[None].float() / 255
        h, w = full.shape[-2:]
        pose, k, error, cover = place_still(draw, full, W[i : i + 1], K[i : i + 1], center, side=side)
        half = k.clone()
        half[:, :2] /= 2
        shown, alpha, depth = draw(pose, half, (h // 2, w // 2))
        b = F.avg_pool2d(full, 2)
        mask = (alpha > 0.97).float()
        flow = follow(_gray(shown), _gray(b), mask)
        size_mm = 2 * depth[0, 0] / k[0, 0, 0] * 1.0 / unit
        inside = mask[0, 0] > 0
        gone = (flow[0].norm(dim=0) * size_mm)[inside]
        typical = float(size_mm[inside].median())
        full_shown = F.interpolate(shown, (h, w), mode="bilinear", align_corners=False)
        big = F.interpolate(flow, (h, w), mode="bilinear", align_corners=False) * 2
        whole = F.interpolate(mask, (h, w), mode="nearest")
        aligned = warped(full, big).clamp(0, 1)
        target, off = finer(full_shown, aligned, whole, 2 * coarse / typical)
        if i in color_views:
            # An angle missing from the video can have unreliable low-frequency
            # shading too. Keep the same correspondence and visibility checks.
            target = aligned
        # Pinholes and the grain of single splats do not decide who sees a place.
        r = max(1, round(1.0 / typical))
        solid = -F.max_pool2d(-F.max_pool2d(mask, 2 * r + 1, 1, r), 2 * r + 1, 1, r)
        sigma = 1.5 / typical
        even = blurred(depth * mask, sigma) / blurred(mask, sigma).clamp_min(1e-3)
        cosine = blurred(facing(even[0, 0], half[0])[0].nan_to_num()[None, None], sigma)[0, 0]
        r = max(1, round(1.5 / typical))
        photo = warped(F.interpolate(cover, b.shape[-2:], mode="bilinear", align_corners=False), flow)
        near = F.max_pool2d(torch.maximum(1 - solid, (photo < 0.97).float()), 2 * r + 1, 1, r)
        agree = torch.exp(-((blurred(F.avg_pool2d(off, 2), sigma) / 0.3) ** 2))
        # Pores that had to be bent a lot to fit would show as swirls.
        agree = agree * torch.exp(-((blurred(strained(flow), sigma) / 0.2) ** 2))
        quality = ((cosine - 0.25) / 0.75).clamp(0, 1) * agree[0, 0]
        # Large connected parts from one still, not a patchwork of equals.
        sigma = 6.0 / typical
        quality = blurred(quality[None, None] * solid, sigma) / blurred(solid, sigma).clamp_min(1e-3)
        quality = quality[0, 0] * (near[0, 0] == 0) * (cosine > 0.25)
        quality = quality * (1.0 if priority is None else priority[i])
        say(
            f"still {i + 1}: pattern off by {100 * error:.1f} %,"
            f" last flow {float(gone.median()):.2f} mm median, {float(gone.quantile(0.95)):.2f} at 95 %,"
            f" {typical / 2:.3f} mm per pixel"
        )
        ready.append((pose[0], k[0], half[0], (target[0].permute(1, 2, 0) * 255).round().byte().cpu(),
                      quality, even[0, 0] * solid[0, 0]))  # fmt: skip
    own = share(
        [r[4].float() for r in ready], [r[5].float() for r in ready],
        [r[0].float() for r in ready], [r[2].float() for r in ready],
    )  # fmt: skip
    result = []
    for i, (r, weight) in enumerate(zip(ready, own, strict=True)):
        weight = F.interpolate(
            blurred(weight[None, None], 3.0) * (r[4] > 0), r[3].shape[:2], mode="bilinear", align_corners=False
        )
        result.append(
            Closeup(str(i), r[0], r[1], r[3], (weight[0, 0].clamp(0, 1) * 255).round().byte().cpu())
        )
    return result


def tiles(weight, size, *, least=0.05):
    """Corners of half-overlapping squares with enough weight in them."""
    h, w = weight.shape
    spots = []
    for y in sorted({*range(0, max(h - size, 0) + 1, size // 2), max(h - size, 0)}):
        for x in sorted({*range(0, max(w - size, 0) + 1, size // 2), max(w - size, 0)}):
            if float(weight[y : y + size, x : x + size].float().mean()) > 255 * least:
                spots.append((y, x))
    return spots


def finest(field, weight, sigma, budget):
    """Split the splats that carry detail until they are about `sigma` wide."""
    from .refine import bisect

    carry = weight > 0.1
    for _ in range(12):
        size, axis = field[2].max(1)
        ids = torch.where(carry & (size > 1.3 * sigma) & (field[3] > 0.02))[0]
        room = budget - len(size)
        if not len(ids) or room <= 0:
            break
        if len(ids) > room:
            ids = ids[size[ids].topk(room).indices]
        field = bisect(field, ids, axis[ids])
        carry = torch.cat((carry, carry[ids]))
    return field


def seen(points, views, *, reach):
    """The largest weight of any still at each point that it sees."""
    best = torch.zeros(len(points), device=points.device)
    for view, depth in views:
        w, k = view.W.float(), view.K.float()
        p = points @ w[:3, :3].T + w[:3, 3]
        h, wide = view.weight.shape
        at = torch.stack(
            ((p[:, 0] / p[:, 2] * k[0, 0] + k[0, 2]) / wide, (p[:, 1] / p[:, 2] * k[1, 1] + k[1, 2]) / h), -1
        )
        grid = (at * 2 - 1)[None, None]
        there = F.grid_sample(depth[None, None], grid, mode="nearest", align_corners=False)[0, 0, 0]
        weight = view.weight.to(points.device).float()[None, None] / 255
        value = F.grid_sample(weight, grid, mode="bilinear", align_corners=False)[0, 0, 0]
        best = torch.maximum(best, value * ((there - p[:, 2]).abs() < reach) * (p[:, 2] > 0))
    return best


def _interior(backing, j, goal, plate, through, hold):
    """Only replace the inherited coverage on well-supported opaque interiors."""
    from .infill import foreground

    measured, trust = backing.matte(j, goal, plate)
    solid = foreground(measured, trust)
    if hold is not None:
        ignored = hold.ignored(j)
        if ignored is not None:
            solid = solid & ~ignored[..., None]
    return torch.where(solid, torch.maximum(measured, through), through), solid * trust


def etch(
    field, W, K, frames, ids, chances, views, *, bg, unit=1.0, detail=0.25, budget=1_800_000,
    steps=12000, size=1024, hold=None, seed=7, say=lambda *text: None,
    color_views=(), backing=None,
):  # fmt: skip
    """Train a field on tiles of prepared stills and on the video at once.

    `detail` is the wanted distance of splats in mm. The harmonics stay fixed
    except where the selected colour stills see the surface.
    Each video frame is compared on another backdrop. A paired photographic
    backing supplies opaque interior evidence even where the old field leaks.
    At uncertain edges retain the prior coverage.
    """
    from .freespace import _draw_freespace
    from .losses import (
        at_rate,
        freespace_crit,
        make_optimizer,
        matte_loss,
        over_backdrop,
    )

    device = field[0].device
    h, w = frames.shape[1:3]
    draw = drawer(field, bg)
    depths = []
    for view in views:
        k = view.K.clone()
        k[:2] /= 4
        a, b = view.weight.shape
        _, alpha, z = draw(view.W[None], k[None], (a // 4, b // 4))
        depths.append((view, torch.where(alpha > 0.9, z, 0)[0, 0]))
    before, start = len(field[0]), field
    field = finest(field, seen(field[0], depths, reach=2 * unit), 0.6 * detail * unit, budget)
    say(f"{before} splats, {len(field[0])} after splitting those that carry detail")
    x, q, s, o, c, *rest = (a.clone() for a in field)
    s, o, c = s.log(), torch.logit(o.clamp(1e-5, 1 - 1e-5)), torch.logit(c.clamp(1e-5, 1 - 1e-5))
    rates = [(x, 0.006 * unit), (q, 0.0015), (s, 0.006), (o, 0.025), (c, 0.05)]
    angular = None
    if color_views and rest:
        # Permit directional changes only on the visible layer of colour stills.
        # Its angular fit is supervised by the regular orbit in the same step.
        angular = seen(x, [depths[i] for i in color_views], reach=2 * unit) > 0.1
        rates.append((rest[0], 0.0015))
    opt = make_optimizer(rates)
    spots = [(i, y, u) for i, v in enumerate(views) for y, u in tiles(v.weight, size)]
    if not spots:
        raise ValueError("No still adds anything to this field")
    rng = np.random.default_rng(seed)
    plate = torch.as_tensor(bg, dtype=torch.float32, device=device).expand(3)
    cameras, lenses = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in (W, K))
    top = float(np.log(4.0 * unit))
    order, sums = [], np.zeros(2)
    for step in range(steps):
        at_rate(opt, 0.05 + 0.95 * (0.5 + 0.5 * np.cos(np.pi * step / steps)))
        opt.zero_grad(set_to_none=True)
        now = [x, F.normalize(q, dim=1), s.exp(), o.sigmoid(), c.sigmoid(), *rest]
        if not order:
            order = rng.permutation(len(spots)).tolist()
        i, y, u = spots[order.pop()]
        view = views[i]
        k = view.K.float().clone()
        k[0, 2] -= u
        k[1, 2] -= y
        part = (slice(y, y + size), slice(u, u + size))
        goal = view.target[part].to(device).float() / 255
        weight = view.weight[part].to(device).float()[..., None] / 255
        image = _draw_freespace(now, view.W.float(), k, plate, res=(goal.shape[1], goal.shape[0]))
        # Where the still does not count, the field is its own goal.
        near = freespace_crit(image, torch.lerp(image.detach(), goal, weight))
        j = int(rng.choice(ids, p=chances))
        view = (cameras[j], lenses[j], plate)
        image, alpha = _draw_freespace(now, *view, res=(w, h), with_alpha=True)
        with torch.no_grad():
            through = _draw_freespace(start, *view, res=(w, h), with_alpha=True)[1]
        goal = torch.as_tensor(np.array(frames[j]), device=device).float() / 255
        density = 0.0
        if backing is not None:
            through, trust = _interior(backing, j, goal, plate, through, hold)
            density = matte_loss(alpha, through, trust)
        new = torch.as_tensor(rng.random(3), dtype=torch.float32, device=device)
        image, goal = over_backdrop(image, alpha, plate, new), over_backdrop(goal, through, plate, new)
        far = density + freespace_crit(image, goal if hold is None else hold.fair(j, image, goal))
        (near + far).backward()
        if angular is not None:
            rest[0].grad.mul_(angular[:, None, None])
        opt.step()
        with torch.no_grad():
            s.clamp_(float(np.log(0.03 * unit)), top)
            if hold is not None:
                hold.apply(x, q, s, o)
        sums += [float(near.detach()), float(far.detach())] if step % 10 == 0 else [0, 0]
        if (step + 1) % 1000 == 0:
            say(f"step {step + 1}: stills {sums[0] / 100:.4f}, video {sums[1] / 100:.4f}")
            sums[:] = 0
    with torch.no_grad():
        done = [x, F.normalize(q, dim=1), s.exp(), o.sigmoid(), c.sigmoid(), *rest]
        return [a.detach() for a in done]


def etch_bundle(
    source, targets, stills, out, *, background, surface=None, surface_band=0.3, unit=1.0,
    coarse=2.0, detail=0.25, budget=1_800_000, steps=12000, preview=None, device="cuda",
    say=lambda *text: None, color_still=(), photos=None,
):  # fmt: skip
    """Write a bundle whose skin also holds the detail of roughly placed stills."""
    from pathlib import Path

    from PIL import Image

    from .bundle import read_bundle, validate_bundle, write_bundle
    from .sampling import bundle_weights
    from .stills import read_stills
    from .surface import Surface
    from .surface_hold import SurfaceHold
    from .visibility import observation_ids

    b = read_bundle(source)
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("Write the detailed field into a new directory")
    frames = np.load(targets, allow_pickle=False, mmap_mode="r")
    width, height = b.resolution
    if frames.shape != (b.num_views, height, width, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 frames in calibration order")
    ids = observation_ids(b)
    backing = None
    if photos is not None:
        from .backing import PhotographicBacking

        raw = np.load(photos, allow_pickle=False, mmap_mode="r")
        backing = PhotographicBacking(raw, frames.shape, ids, device)
    names = [n for n in "xqsocH" if n in b.splats]
    field = [torch.as_tensor(b.splats[n], dtype=torch.float32, device=device) for n in names]
    records = read_stills(stills)
    color_views = [i for i, r in enumerate(records) if r.id in color_still]
    if len(color_views) != len(color_still):
        raise ValueError("Expected distinct colour still IDs in the supplied list")
    photos = [Image.open(r.image).convert("RGB") for r in records]
    views = prepare(
        drawer(field, background), photos,
        torch.as_tensor(np.stack([r.W for r in records]), device=device).double(),
        torch.as_tensor(np.stack([r.K for r in records]), device=device).double(),
        np.median(b.splats["x"], 0), unit, priority=[r.weight for r in records], coarse=coarse, say=say,
        color_views=color_views,
    )  # fmt: skip
    for view, record in zip(views, records, strict=True):
        view.name = record.id
    if preview is not None:
        Path(preview).mkdir(parents=True, exist_ok=True)
        for view in views:
            Image.fromarray(view.target.numpy()).save(Path(preview) / f"{view.name}-goal.png")
            Image.fromarray(view.weight.numpy()).save(Path(preview) / f"{view.name}-weight.png")
    hold = None
    if surface is not None:
        hold = SurfaceHold(Surface.load(surface), band=surface_band, device=device)
        hold.witness(b.W, b.K, frames, background, ids=ids)
    chances = bundle_weights(b, ids)
    done = etch(
        field, b.W, b.K, frames, ids, chances / chances.sum(), views, bg=background, unit=unit,
        detail=detail, budget=budget, steps=steps, hold=hold, say=say, color_views=color_views, backing=backing,
    )  # fmt: skip
    meta = dict(b.manifest.get("metadata", {}))
    meta["closeup"] = {"stills": [r.id for r in records], "detail": detail, "coarse": coarse}
    meta["closeup"].update(color_stills=list(color_still), steps=steps, budget=budget)
    if backing is not None:
        meta["closeup"]["paired_interior"] = True
    kept = [
        type(r)(r.id, r.image, r.resolution, v.W.cpu().numpy(), v.K.cpu().numpy(), r.tags, r.matte, r.weight)
        for r, v in zip(records, views, strict=True)
    ]
    dest = write_bundle(
        out, W=b.W, K=b.K, resolution=b.resolution, units=b.manifest["units"], axes=b.manifest["axes"],
        splats={n: a.cpu().numpy() for n, a in zip(names, done, strict=True)},
        points_mm=b.points_mm, colors_u8=b.colors_u8, frame_paths=[p.resolve() for p in b.frame_paths],
        matte_paths=[p.resolve() for p in b.matte_paths], stills=kept, metadata=meta, splits=b.splits,
    )  # fmt: skip
    issues = validate_bundle(dest)
    if issues:
        raise RuntimeError(", ".join(issues))
    return dest
