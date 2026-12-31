"""Free-space multiview 3DGS reconstruction, EViL error-volume relocation, SH3 upgrade, and triangle-simplex projection."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .backing import PhotographicBacking
from .data import DEFAULT_NEUTRAL_CHECK
from .directional import choose_axes
from .error_volume import ErrorGuide, ErrorVolume, relocate_splats, subject_mask
from .growth import grow_cloud
from .losses import (
    PLAIN,
    FeatureLoss,
    Refinement,
    ViewGate,
    at_rate,
    freespace_crit,
    hold_views,
    make_optimizer,
    matte_loss,
    over_backdrop,
    random_backdrop,
)
from .orbits import WORLD_UP
from .raster import C0, T, ensure_gsplat
from .sampling import angular_weights, draw_epoch
from .surface_hold import SurfaceHold


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(1e-8, np.linalg.norm(v, axis=-1, keepdims=True))


def _mesh_frames(tri: np.ndarray) -> np.ndarray:
    e1 = _unit(tri[:, 1] - tri[:, 0])
    n = _unit(np.cross(e1, tri[:, 2] - tri[:, 0]))
    e2 = np.cross(n, e1)
    return np.stack([e1, e2, n], axis=-1).astype(np.float32)


def usable_points(
    points_mm: np.ndarray,
    *,
    max_spacing: float = 9.0,
    max_radius: float | None = 225.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Spacing of the points, and which of them are dense and within the capture bound.

    `max_radius=225.0` matches bust-scale captures in millimetres; pass `None` or a
    larger radius for full bodies or larger subjects.
    """
    spacing = cKDTree(points_mm).query(points_mm, 4)[0][:, 1:].mean(1)
    keep = spacing < max_spacing
    if max_radius is not None:
        keep &= np.linalg.norm(points_mm, axis=1) < max_radius
    return spacing, keep


def _draw_freespace(
    data: list[torch.Tensor],
    W: torch.Tensor,
    K: torch.Tensor,
    bg: torch.Tensor,
    res: int | tuple[int, int] = 720,
    eps: float = 0.15,
    *,
    with_alpha: bool = False,
    absgrad: bool = False,
    filter_sheets: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    rasterization, _ = ensure_gsplat()
    x, q, s, o, c = data[:5]
    width, height = (res, res) if isinstance(res, int) else res
    covars = None
    if filter_sheets:
        from .footprint import sheet_footprint

        covars, o = sheet_footprint(x, q, s, o, W, K, eps2d=eps)
        q = s = None
    degree = None
    if len(data) > 5:
        degree = 3
        c = torch.cat([((c - 0.5) / C0)[:, None], data[5]], 1)
    rgb, a, info = rasterization(
        x, q, s, o, c, W[None], K[None], width, height, covars=covars,
        packed=False, eps2d=eps, near_plane=1.0, far_plane=5000.0, sh_degree=degree, absgrad=absgrad,
    )
    image = rgb[0] + (1.0 - a[0]) * bg
    if absgrad:
        return image, info["means2d"]
    return (image, a[0]) if with_alpha else image


def train_freespace_3dgs(
    W_np: np.ndarray,
    K_np: np.ndarray,
    images_u8: np.ndarray,
    points_mm: np.ndarray,
    colors_u8: np.ndarray,
    *,
    init_cloud: dict[str, np.ndarray] | None = None,
    holdout: tuple[int, ...] = DEFAULT_NEUTRAL_CHECK[:6],
    epochs: int = 10,
    bg_value: float = 0.8,
    device: str = "cuda",
    seed: int = 57,
    error_budget: int = 40_000,
    refine: tuple[int, int, int] = (300, 1800, 400),
    room: int | None = None,
    outside: Callable[[torch.Tensor], torch.Tensor] | None = None,
    max_spacing: float = 9.0,
    max_radius: float | None = 225.0,
    growth_steps: int = 0,
    takes: np.ndarray | None = None,
    crossing: float | None = None,
    elevation: float = 0.0,
    up=WORLD_UP,
    directional: bool = False,
    hold: SurfaceHold | None = None,
) -> dict[str, np.ndarray]:
    """Optimize a free-space multiview 3DGS field directly in capture-space millimeters.

    With a nonzero `error_budget`, splats too faint to change any pixel move to
    where a tomographic error volume finds the remaining error, over the
    `refine` range of iterations. The number of splats stays fixed.
    Splats that `outside` marks move as well. At most `room` points are added,
    those farthest from their neighbors first. With `hold`, splats near the
    measured surface stay on it.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 36)
    dev = torch.device(device)

    train_ids = [i for i in range(len(W_np)) if i not in holdout]
    labels = np.zeros(len(W_np), dtype=int) if takes is None else np.asarray(takes)
    weights = None
    if crossing is not None or elevation != 0:
        weights = angular_weights(
            W_np,
            train_ids,
            labels,
            crossing=0.0 if crossing is None else crossing,
            elevation=elevation,
            up=up,
        )
    if growth_steps < 0 or (growth_steps and init_cloud is not None):
        raise ValueError("Use a nonnegative growth budget or an existing initial cloud")
    if growth_steps:
        init_cloud = grow_cloud(
            W_np, K_np, points_mm, colors_u8, images_u8, steps=growth_steps,
            bg=bg_value, holdout=holdout, outside=outside, device=device,
            max_radius=max_radius, max_spacing=max_spacing, weights=weights, seed=seed,
        )
        torch.manual_seed(seed)

    W = T(W_np, device=dev)
    K = T(K_np, device=dev)
    src = torch.as_tensor(images_u8, dtype=torch.uint8, device=dev)
    bg = torch.full((3,), bg_value, dtype=torch.float32, device=dev)

    if hold is not None:
        if init_cloud is not None:
            init_cloud = hold.resurface(init_cloud)
        else:
            init_cloud = hold.cloud()
        free = hold.free(points_mm)
        points_mm, colors_u8 = points_mm[free], colors_u8[free]
    rad, keep = usable_points(
        points_mm, max_spacing=max_spacing, max_radius=max_radius
    )
    if room is not None and keep.sum() > room:
        keep[np.argsort(np.where(keep, -rad, np.inf), kind="stable")[room:]] = False

    if init_cloud is not None:
        x = T(np.vstack((init_cloud["x"], points_mm[keep])), device=dev)
        q = F.normalize(torch.cat((T(init_cloud["q"], device=dev), torch.randn(int(keep.sum()), 4, device=dev)), dim=0), dim=1)
        s = T(np.vstack((init_cloud["s"], rad[keep, None].clip(0.48, 3.2) * [0.92, 0.92, 0.6])), device=dev).log()
        o = torch.logit(T(np.r_[init_cloud["o"], np.full(int(keep.sum()), 0.23)], device=dev).clamp(0.006, 0.994))
        c = torch.logit(T(np.vstack((init_cloud["c"], colors_u8[keep] / 255.0)), device=dev).clamp(0.006, 0.994))
    else:
        x = T(points_mm[keep], device=dev)
        q = F.normalize(torch.randn(int(keep.sum()), 4, device=dev), dim=1)
        s = T(rad[keep, None].clip(0.48, 3.2) * [0.92, 0.92, 0.6], device=dev).log()
        o = torch.logit(torch.full((int(keep.sum()),), 0.23, device=dev))
        c = torch.logit(T(colors_u8[keep] / 255.0, device=dev).clamp(0.006, 0.994))

    opt = make_optimizer([(x, 0.065), (q, 0.002), (s, 0.009), (o, 0.025), (c, 0.028)])

    def field():
        return [x, F.normalize(q, dim=1), s.exp().clamp(0.017, 12.0), o.sigmoid(), c.sigmoid()]

    res = (int(images_u8.shape[2]), int(images_u8.shape[1]))
    votes = None
    if directional and error_budget:
        takes_used, groups = np.unique(labels[train_ids], return_inverse=True)
        by_view = dict(zip(train_ids, groups, strict=True))
        votes = x.new_zeros((len(takes_used), len(x), 3))
    guide, step = None, 0
    if error_budget:
        distance = float(W[train_ids, 2, 3].median())
        volume = ErrorVolume(x.detach().cpu().numpy(), error_budget, pixel=3.0 * distance / float(K[train_ids, 0, 0].median()),
                             distance=distance, steps=refine[1], seed=seed, device=dev)
        guide = ErrorGuide(volume, len(x), warmup=refine[0], seed=seed)
        pull = x.new_zeros((len(x), 2))
    for ep in range(epochs):
        if ep in (5, 8):
            for g in opt.param_groups:
                g["lr"] *= 0.52
        for j in draw_epoch(train_ids, rng, weights):
            step += 1
            opt.zero_grad(set_to_none=True)
            a = field()
            watch = guide is not None and step <= refine[1]
            pred = _draw_freespace(a, W[j], K[j], bg, res=res, absgrad=watch)
            if watch:
                pred, means = pred
            target = src[j].float() / 255.0
            if hold is not None:
                target = hold.fair(j, pred, target)
            loss = freespace_crit(pred, target) + 0.0015 * torch.relu(a[2].amax(1) - 4.0).mean()
            loss.backward()
            opt.step()
            if hold is not None:
                hold.apply(x, q, s, o)
            if watch:
                grad = means.absgrad[0].norm(dim=-1)
                pull += torch.stack((grad, (grad > 0).float()), 1)
                guide.observe(
                    *a[:4], W[j], K[j], pred, target, weight=subject_mask(target, bg_value),
                    votes=votes[by_view[j]] if votes is not None else None,
                )
                if step >= refine[0] and step % refine[2] == 0:
                    everything = torch.ones(len(x), dtype=torch.bool, device=dev)
                    idle = guide.redundant(everything)
                    if outside is not None:
                        idle |= outside(x)
                    sources = guide.sources(pull[:, 0] / pull[:, 1].clamp_min(1.0), int(idle.sum()), ~idle)
                    axis = None
                    if votes is not None:
                        sizes, axes = s.detach()[sources].exp().sort(descending=True)
                        chosen = choose_axes(axes, sizes, votes[:, sources])
                        axis = chosen[:, 0]
                        print("Changed split direction", int((axis != axes[:, 0]).sum()), flush=True)
                        votes.zero_()
                    relocate_splats(
                        [x, q, s, o, c], opt, sources, torch.where(idle)[0][:len(sources)], axis=axis
                    )
                    guide.volume.relocate()
                    if hold is not None:
                        hold.forget()
                    if step < refine[0] + refine[2] or step + refine[2] > refine[1]:
                        print("Relocated", len(sources), "of", len(x), "splats at", step, flush=True)
                    guide.reset(len(x))
                    pull.zero_()

    with torch.no_grad():
        a = field()
        return {k: t.detach().cpu().numpy() for k, t in zip(("x", "q", "s", "o", "c"), a)}


def upgrade_freespace_sh3(
    cloud: dict[str, np.ndarray],
    W_np: np.ndarray,
    K_np: np.ndarray,
    rgba_u8: np.ndarray,
    bg_rgb: tuple[float, float, float] = (0.16, 0.17, 0.19),
    *,
    holdout: tuple[int, ...] = DEFAULT_NEUTRAL_CHECK,
    epochs: int = 8,
    sh_degree: int = 3,
    original_u8: np.ndarray | None = None,
    device: str = "cuda",
    seed: int = 57,
    refinement: Refinement = PLAIN,
    takes: np.ndarray | None = None,
    crossing: float | None = None,
    elevation: float = 0.0,
    up=WORLD_UP,
    hold: SurfaceHold | None = None,
) -> dict[str, np.ndarray]:
    """Refine a free-space 3DGS field with degree-3 spherical harmonics against matted multiview photos.

    A view ratio below one spends the first epoch finding the splats that need
    harmonics. Random backdrops need the original photographs beside the mattes.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 36)
    dev = torch.device(device)

    W = T(W_np, device=dev)
    K = T(K_np, device=dev)
    src = torch.as_tensor(rgba_u8, dtype=torch.uint8, device=dev)
    bg = T(bg_rgb, device=dev)

    x = T(cloud["x"], device=dev)
    q = T(cloud["q"], device=dev)
    S = T(cloud["s"], device=dev).log()
    O = torch.logit(T(cloud["o"], device=dev).clamp(1e-6, 1.0 - 1e-6))
    C = torch.logit(T(cloud["c"], device=dev).clamp(1e-6, 1.0 - 1e-6))
    rates = [(x, 0.023), (q, 0.0016), (S, 0.0065), (O, 0.042), (C, 0.023)]
    H = None
    if sh_degree > 0:
        H = torch.zeros((len(x), 15, 3), device=dev)
        rates.append((H, 0.00135))
    opt = make_optimizer(rates)

    def current_cloud():
        base = [x, F.normalize(q, dim=1), S.exp().clamp(0.017, 12.0), O.sigmoid(), C.sigmoid()]
        return base + ([H] if H is not None else [])

    def goal(j: int) -> torch.Tensor:
        im = src[j].float() / 255.0
        if im.shape[-1] == 4:
            return im[:, :, :3] * im[:, :, 3:] + bg * (1.0 - im[:, :, 3:])
        return im

    schedule = [1.0, 0.93, 0.80, 0.63, 0.50, 0.34, 0.22, 0.13, 0.085, 0.05]
    train_ids = [i for i in range(len(W)) if i not in holdout]
    labels = np.zeros(len(W_np), dtype=int) if takes is None else np.asarray(takes)
    weights = None
    if crossing is not None or elevation != 0:
        weights = angular_weights(
            W_np,
            train_ids,
            labels,
            crossing=0.0 if crossing is None else crossing,
            elevation=elevation,
            up=up,
        )
    res = (int(rgba_u8.shape[2]), int(rgba_u8.shape[1]))
    pair = PhotographicBacking(original_u8, rgba_u8.shape, train_ids, dev) if original_u8 is not None else None
    if refinement.backdrop and pair is None:
        raise ValueError("Random backdrops need the original photographs beside the mattes")
    features = FeatureLoss.load(dev) if refinement.perceptual else None
    gate = ViewGate(H, refinement.view_ratio) if H is not None and refinement.view_ratio < 1.0 else None
    glossy, late, step = None, 0.75 * epochs * len(train_ids), 0

    for ep in range(epochs):
        at_rate(opt, schedule[min(ep, len(schedule) - 1)])
        if gate is not None and ep == 1:
            glossy = gate.close(H)
        # Probe the SH gradient once per distinct training frame before oversampling.
        for j in draw_epoch(train_ids, rng, None if gate is not None and ep == 0 else weights):
            step += 1
            opt.zero_grad(set_to_none=True)
            pred, alpha = _draw_freespace(current_cloud(), W[j], K[j], bg, res=res, with_alpha=True)
            target = goal(j)
            ignored = None if hold is None else hold.ignored(j)
            loss = pair.loss(j, pred, alpha, target, bg, ignored) if pair is not None else 0.0
            if refinement.backdrop:
                coverage, trust = pair.matte(j, target, bg)
                if ignored is not None:
                    trust = trust * ~ignored[..., None]
                loss = loss + refinement.backdrop * matte_loss(alpha, coverage, trust)
                # Keep the known backdrop where the photographs disagree about coverage.
                new = random_backdrop(bg, trust)
                pred, target = over_backdrop(pred, alpha, bg, new), over_backdrop(target, coverage, bg, new)
            if hold is not None:
                target = hold.fair(j, pred, target)
            loss = loss + freespace_crit(pred, target)
            if features is not None and step > late:
                loss = loss + refinement.perceptual * features(pred, target)
            loss.backward()
            if gate is not None and ep == 0:
                gate.observe(H)
            if glossy is not None:
                hold_views(H, glossy)
            opt.step()
            if hold is not None:
                hold.apply(x, q, S, O)

    with torch.no_grad():
        keys = ("x", "q", "s", "o", "c", "H") if H is not None else ("x", "q", "s", "o", "c")
        return {k: t.detach().cpu().numpy() for k, t in zip(keys, current_cloud())}


def snap_to_triangles(p: np.ndarray, V: np.ndarray, F_idx: np.ndarray, faces: np.ndarray):
    """Exact closest points in each candidate triangle simplex including all three edges."""
    x, y, z = V[F_idx[faces]].transpose(2, 0, 1, 3)
    b = y - x
    c = z - x
    h = p[:, None] - x
    dp = lambda q, r: (q * r).sum(-1)
    a, d, e = dp(b, b), dp(b, c), dp(c, c)
    u, v = dp(b, h), dp(c, h)
    denom = np.maximum(1e-10, a * e - d * d)
    j = (u * e - v * d) / denom
    k = (v * a - u * d) / denom
    best = np.where((j >= 0) & (k >= 0) & (j + k <= 1), np.linalg.norm(h - b * j[..., None] - c * k[..., None], axis=-1), np.inf)
    w = np.stack([1 - j - k, j, k], -1)
    for q, r, l, m in [(x, y, 0, 1), (x, z, 0, 2), (y, z, 1, 2)]:
        t = (dp(p[:, None] - q, r - q) / np.maximum(dp(r - q, r - q), 1e-9)).clip(0, 1)
        length = np.linalg.norm(p[:, None] - q - t[..., None] * (r - q), axis=-1)
        test = length < best
        w[test] = 0
        w[:, :, l][test] = 1 - t[test]
        w[:, :, m][test] = t[test]
        best = np.minimum(best, length)
    return best, w
