"""Place single photographs on a trained field.

A field is drawn from about the right camera and compared with a photograph.
The camera moves until pattern and outline of both fall on each other. The
pattern counts without exposure and wide highlights, so the photograph may come
from another moment or another light.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from .cutout import coverage
from .dense_bundle import exponential


def blurred(image, sigma):
    """Gaussian blur of (N, C, H, W)."""
    reach = max(1, int(np.ceil(3 * sigma)))
    t = torch.arange(-reach, reach + 1, device=image.device, dtype=image.dtype)
    g = torch.exp(-0.5 * (t / sigma) ** 2)
    g = (g / g.sum()).expand(image.shape[1], 1, -1)
    image = F.pad(image, (reach, reach, reach, reach), mode="replicate")
    image = F.conv2d(image, g[:, :, None], groups=len(g))
    return F.conv2d(image, g[:, :, :, None], groups=len(g))


def slope(image):
    dx, dy = torch.zeros_like(image), torch.zeros_like(image)
    dx[..., 1:-1] = 0.5 * (image[..., 2:] - image[..., :-2])
    dy[..., 1:-1, :] = 0.5 * (image[..., 2:, :] - image[..., :-2, :])
    return dx, dy


def agreed(cover, alpha, thick, around):
    """Where photograph and model do not differ by something thicker than `thick` pixels.

    A bust may end in another place in every photograph, or a collar may move.
    That is no error of the camera.
    """
    half = max(1, round(thick / 2))
    size = 2 * half + 1
    other = ((cover - alpha).abs() > 0.5).float()
    core = -F.max_pool2d(-other, size, 1, half)
    around += half
    return F.max_pool2d(core, 2 * around + 1, 1, around) == 0


def equations(photo, inside, drawn, alpha, depth, W, K, center, sigma, *, outline=2.0):
    """Least squares for the motion that brings the model onto the photograph.

    Images are (N, C, H, W). The seven unknowns are a turn about `center` and a
    shift, in camera axes, and the log focal length. Returns the matrices, the
    right sides and the typical difference in pattern of each view.

    `inside` is the coverage of the subject in the photograph. The pattern alone
    cannot tell a turn from a shift where the skin that it shows faces the
    camera. The outline lies much deeper and settles that, so it is a term of
    its own, `outline` times as strong as the pattern.
    """
    n, _, h, w = photo.shape
    # Depth has no value beside the subject, but the outline moves with its rim.
    mass = blurred(alpha, 2 * sigma).clamp_min(1e-4)
    z = blurred(depth * alpha, 2 * sigma) / mass
    z = torch.where(alpha > 0.5, depth, z)[:, 0].clamp_min(1e-3)
    v, u = torch.meshgrid(
        torch.arange(h, device=photo.device) + 0.5,
        torch.arange(w, device=photo.device) + 0.5,
        indexing="ij",
    )
    f = K[:, 0, 0].view(n, 1, 1)
    px, py = u - K[:, 0, 2].view(n, 1, 1), v - K[:, 1, 2].view(n, 1, 1)
    x, y = px * z / f, py * z / f
    c = (torch.einsum("nij,j->ni", W[:, :3, :3], center) + W[:, :3, 3]).view(n, 3, 1, 1)
    rx, ry, rz = x - c[:, 0], y - c[:, 1], z - c[:, 2]
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    motions = (
        (zero, -rz, ry),
        (rz, zero, -rx),
        (-ry, rx, zero),
        (one, zero, zero),
        (zero, one, zero),
        (zero, zero, one),
    )
    flow = [
        (f / z * (dx - x / z * dz), f / z * (dy - y / z * dz)) for dx, dy, dz in motions
    ]
    flow.append((px, py))

    def rows(ours, theirs, weight):
        ax, ay = slope(ours)
        bx, by = slope(theirs)
        ix, iy = 0.5 * (ax + bx), 0.5 * (ay + by)
        J = -torch.stack([ix * du[:, None] + iy * dv[:, None] for du, dv in flow], -1)
        J = (J * weight.sqrt()[..., None]).reshape(n, -1, 7).double()
        r = ((theirs - ours) * weight.sqrt()).reshape(n, -1).double()
        H, g = J.mT @ J, (J.mT @ r[..., None])[..., 0]
        size = (H[:, 3, 3] + H[:, 4, 4]).clamp_min(1e-12)
        return H / size[:, None, None], g / size[:, None]

    m, cover = blurred(alpha, sigma), blurred(inside, sigma)

    def pattern(image, mask):
        """What is left without exposure, shading and wide highlights."""
        fine, wide = (
            blurred(image * mask, r) / blurred(mask, r).clamp_min(1e-3)
            for r in (sigma, 4 * sigma)
        )
        return fine / wide.clamp_min(0.02) - 1

    a, b = pattern(drawn, alpha), pattern(photo, inside)
    solid = ((m > 0.9) & (cover > 0.9)).to(a)
    size = (b - a).abs().amax(1, keepdim=True)
    scale = torch.stack(
        [
            s[k > 0].median() if (k > 0).any() else s.new_tensor(1.0)
            for s, k in zip(size, solid, strict=True)
        ]
    ).clamp_min(2e-3)
    weight = solid / (1 + (size / (2.5 * scale.view(n, 1, 1, 1))) ** 2)
    H, g = rows(a, b, weight.expand_as(a))
    # An ear or a lash may be off, but not most of the outline. A bust may end elsewhere.
    thick = max(max(h, w) / 45, 4 * sigma)
    same = agreed(inside, alpha, thick, round(2 * sigma)).to(m)
    weight = same / (1 + ((cover - m) / 0.5) ** 2)
    more = rows(m, cover, weight)
    return H + outline * more[0], g + outline * more[1], scale


def moved(W, K, step, center):
    """Apply steps in camera axes about the center."""
    turn = step[:, :3]
    c = torch.einsum("nij,j->ni", W[:, :3, :3], center) + W[:, :3, 3]
    E = exponential(torch.cat((turn, torch.zeros_like(turn)), 1))
    W, K = W.clone(), K.clone()
    W[:, :3, :3] = E[:, :3, :3] @ W[:, :3, :3]
    W[:, :3, 3] = c + step[:, 3:6] - torch.einsum("nij,j->ni", W[:, :3, :3], center)
    K[:, 0, 0] *= step[:, 6].exp()
    K[:, 1, 1] *= step[:, 6].exp()
    return W, K


@torch.no_grad()
def place(draw: Callable, photo, inside, W, K, center, *, blurs, reach=6.0, lens=False):
    """Move one camera until its photograph falls on what `draw(W, K, size)` shows.

    `photo` is RGB (1, 3, H, W) from 0 to 1 and `inside` its coverage (1, 1, H, W).
    `draw` returns RGB on any flat backdrop, alpha and depth. No step moves the
    center by more than `reach`. One photograph hardly tells a longer lens from
    a larger distance, so its lens stays as given unless `lens` is set. Returns the camera, its lens, and the typical
    difference in pattern before the last step.
    """
    center = torch.as_tensor(np.asarray(center), dtype=W.dtype, device=W.device)
    for sigma in blurs:
        # A blurred comparison needs no full resolution.
        less = 2 if sigma >= 2 and not (photo.shape[2] % 2 or photo.shape[3] % 2) else 1
        k = K.clone()
        k[:, :2] /= less
        a, b = (F.avg_pool2d(x, less) for x in (photo, inside))
        shown = draw(W, k, tuple(a.shape[-2:]))
        H, g, error = equations(a, b, *shown, W, k, center, sigma / less)
        if not lens:
            H[:, 6], H[:, :, 6], H[:, 6, 6], g[:, 6] = 0, 0, 1, 0
        H = H + 1e-3 * torch.diag_embed(H.diagonal(dim1=1, dim2=2)) + 1e-9 * torch.eye(7).to(H)
        step = torch.linalg.solve(H, g[..., None])[..., 0]
        far = step[:, 3:5].norm(dim=1, keepdim=True)
        step[:, 3:5] *= (reach / far.clamp_min(1e-9)).clamp_max(1)
        step[:, :3] = step[:, :3].clamp(-0.05, 0.05)
        W, K = moved(W, K, step.to(W), center)
    return W, K, float(error)


# From a camera that is off by a quarter of the head down to a pixel or two.
COARSE_TO_FINE = (40.0, 40.0, 40.0, 24.0, 24.0, 12.0, 12.0, 8.0, 8.0, 5.0, 5.0, 3.0, 3.0, 2.0, 2.0, 2.0)


def place_still(draw, full, W, K, center, *, side=1024):
    """Place one large still, RGB (1, 3, H, W) from 0 to 1, from a rough camera.

    Works on a copy with about `side` pixels. Returns the camera, its lens, the
    difference in pattern and the coverage of the subject in the copy.
    """
    factor = max(1, round(max(full.shape[-2:]) / side))
    small = F.avg_pool2d(full, factor)
    k = K.clone()
    k[:, :2] /= factor
    plain = (small[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
    cover = torch.as_tensor(coverage(plain)[0], device=W.device).float()[None, None]
    W, k, error = place(draw, small, cover, W, k, center, reach=20.0, blurs=COARSE_TO_FINE)
    k[:, :2] *= factor
    return W, k, error, cover


def place_stills(source, stills, out, *, background, device="cuda", say=lambda *text: None):
    """Write a copy of a bundle that also holds the stills, placed on its splats.

    Stills of the bundle stay, unless a new one has the same id.
    """
    from pathlib import Path

    from PIL import Image

    from .bundle import read_bundle, validate_bundle, write_bundle
    from .stills import read_stills

    b, out = read_bundle(source), Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("Write the bundle into a new directory")
    field = [
        torch.as_tensor(b.splats[n], dtype=torch.float32, device=device) for n in "xqsocH" if n in b.splats
    ]
    draw, center = drawer(field, background), np.median(b.splats["x"], 0)
    placed = {s.id: s for s in b.stills}
    for still in read_stills(stills):
        with Image.open(still.image) as photo:
            full = torch.as_tensor(np.array(photo.convert("RGB")), device=device)
        full = full.permute(2, 0, 1)[None].float() / 255
        W, K = (torch.as_tensor(np.array(a), device=device).double()[None] for a in (still.W, still.K))
        W, K, error, cover = place_still(draw, full, W, K, center)
        k = K.clone()
        k[:, :2] *= cover.shape[-1] / full.shape[-1]
        alpha = draw(W, k, tuple(cover.shape[-2:]))[1]
        fit = float(torch.minimum(alpha, cover).sum() / torch.maximum(alpha, cover).sum())
        say(f"{still.id}: pattern off by {100 * error:.1f} %, outlines overlap by {100 * fit:.1f} %")
        placed[still.id] = replace(still, W=W[0].cpu().numpy(), K=K[0].cpu().numpy())
    dest = write_bundle(
        out, W=b.W, K=b.K, resolution=b.resolution, units=b.manifest["units"], axes=b.manifest["axes"],
        splats=b.splats, points_mm=b.points_mm, colors_u8=b.colors_u8,
        frame_paths=[p.resolve() for p in b.frame_paths], matte_paths=[p.resolve() for p in b.matte_paths],
        stills=list(placed.values()), metadata=dict(b.manifest.get("metadata", {})), splits=b.splits,
        export_ply=False,
    )  # fmt: skip
    issues = validate_bundle(dest)
    if issues:
        raise RuntimeError(", ".join(issues))
    return dest


def drawer(field, bg):
    """A function that shows splats as color, alpha and depth, (N, C, H, W)."""
    from .raster import C0, ensure_gsplat

    rasterization, _ = ensure_gsplat()
    x, q, s, o, c, *rest = field
    degree = None
    if rest:
        degree, c = 3, torch.cat((((c - 0.5) / C0)[:, None], rest[0]), 1)
    backdrop = torch.as_tensor(bg, dtype=x.dtype, device=x.device).expand(3).view(1, 3, 1, 1)

    @torch.no_grad()
    def draw(W, K, size):
        image, alpha, _ = rasterization(
            x, q, s, o, c, W.float(), K.float(), size[1], size[0], packed=False,
            eps2d=0.15, near_plane=1.0, far_plane=1.0e5, sh_degree=degree, render_mode="RGB+ED",
        )  # fmt: skip
        image, alpha = image.permute(0, 3, 1, 2), alpha.permute(0, 3, 1, 2)
        return image[:, :3] + (1 - alpha) * backdrop, alpha, image[:, 3:]

    return draw
