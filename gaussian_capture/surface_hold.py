"""Keep the splats of a capture on its measured surface while they train.

Photographs alone let skin turn into a deep fog of faint splats, which looks
right and has no surface. Here the training starts from opaque sheets on the
measured points and lets them slide, turn, grow and change color, but only a
fraction of a millimeter in or out. Everything else stays free, such as eyes
or the inside of an ear. Hair is no surface, so leave it out of the points.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .surface import Surface


def facing(normal: np.ndarray) -> np.ndarray:
    """Rotations, w first, that turn the third axis of a splat to a normal."""
    n = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    q = np.stack((1 + n[:, 2], -n[:, 1], n[:, 0], np.zeros(len(n))), 1)
    q[n[:, 2] < -0.9999] = [0, 1, 0, 0]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def third_axis(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(1)
    return torch.stack(
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), 1
    )


def turned(q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The least further rotation that brings the third axis to the target."""
    axis = third_axis(q)
    target = torch.where((axis * target).sum(1, keepdim=True) < 0, -target, target)
    half = torch.cat(
        (1 + (axis * target).sum(1, keepdim=True), torch.linalg.cross(axis, target)), 1
    )
    half = F.normalize(half, dim=1)
    w, v = half[:, :1], half[:, 1:]
    a, b = q[:, :1], q[:, 1:]
    return torch.cat(
        (
            w * a - (v * b).sum(1, keepdim=True),
            w * b + a * v + torch.linalg.cross(v, b),
        ),
        1,
    )


def sheet(surface, *, size=0.6, thickness=0.05, device="cuda"):
    """Draw measured points as small opaque scales, `draw(W, K, (h, w))` to alpha and depth."""
    from .raster import ensure_gsplat

    rasterization, _ = ensure_gsplat()
    cast = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    x, q = cast(surface.position), cast(facing(surface.normal))
    s = cast([size, size, thickness]).expand(len(x), 3)
    o, c = torch.full((len(x),), 0.98, device=device), torch.zeros(len(x), 3, device=device)

    @torch.no_grad()
    def draw(W, K, shape):
        image, alpha, _ = rasterization(
            x, q, s, o, c, W.float(), K.float(), shape[1], shape[0], packed=False,
            near_plane=1.0, far_plane=1.0e5, render_mode="RGB+ED",
        )  # fmt: skip
        return alpha.permute(0, 3, 1, 2), image[..., 3:].permute(0, 3, 1, 2)

    return draw


class SurfaceHold:
    """`apply` after each step of the optimizer puts strays back in place.

    A splat within `reach` of a sure point may lie at most `band` off the
    surface around it, faces along its normal and is at most `thickness` deep.
    A splat further under that surface cannot be seen in any photograph. It
    would only shine through gaps, so it stays invisible.
    Distances are in the units of the capture.
    """

    def __init__(
        self,
        surface: Surface,
        *,
        band: float = 0.3,
        thickness: float = 0.12,
        reach: float = 3.0,
        spread: float = 1.6,
        every: int = 100,
        device: str = "cuda",
    ):
        if not 0 <= band < reach or thickness <= 0 or spread <= 0 or every < 1:
            raise ValueError("Invalid limits for the measured surface")
        seen = surface.views[surface.views > 0]
        if not len(seen):
            raise ValueError("No measured points in this surface")
        sure = (surface.views > 0.4 * np.median(seen)) & (surface.spread < spread)
        self.whole, self.surface = surface, surface.take(sure)
        if len(self.surface) < 16:
            raise ValueError("The surface is too uncertain to hold splats")
        self.band, self.thickness, self.reach = band, thickness, reach
        self.every, self.device = every, torch.device(device)
        self.tree = cKDTree(self.surface.position)
        # The points are uneven, so their density decides how far apart they are.
        far = self.tree.query(self.surface.position, k=9, workers=-1)[0][:, -1]
        self.pitch = far * np.sqrt(np.pi / 8)
        self.width = float(np.median(self.pitch))
        self.count = 0
        self.tied = None
        self.disputed = None

    @torch.no_grad()
    def witness(self, W, K, targets, background, *, edge: int = 3, ids=None):
        """Find where a photograph shows backdrop although the surface is there.

        `targets` are uint8 RGB frames on one flat `background`. A generated head
        is a little higher in some frames, and its bust ends elsewhere in each.
        The surface is what most frames agree on. So such a pixel tells nothing,
        and `fair` leaves it out. Otherwise skin there would fade away or take
        the color of the backdrop.
        """
        draw = sheet(self.whole, device=self.device)
        plate = 255 * torch.as_tensor(np.asarray(background, "f4"), device=self.device)
        shape = targets.shape[1:3]

        def grown(mask, r):
            return F.max_pool2d(mask, 2 * r + 1, 1, r)

        ids = np.arange(len(targets)) if ids is None else np.asarray(ids)
        found = torch.zeros((len(targets), *shape), dtype=torch.bool, device=self.device)
        for i in range(0, len(ids), 8):
            part = ids[i : i + 8]
            there = [
                torch.as_tensor(np.asarray(a[part]), dtype=torch.float32, device=self.device)
                for a in (W, K)
            ]
            claimed = draw(*there, shape)[0] > 0.5
            frame = torch.as_tensor(np.array(targets[part]), device=self.device).float()
            solid = ((frame - plate).abs().amax(-1) > 3).float()[:, None]
            # Only what is open over some width, and not where an outline fits.
            missed = claimed & (grown(1 - grown(solid, 2), 2) > 0)
            missed = grown(1 - grown((~missed).float(), 1), 1 + edge) > 0
            found[torch.as_tensor(part, device=self.device)] = (claimed & missed)[:, 0]
        self.disputed = found
        return self

    def ignored(self, j: int):
        return None if self.disputed is None else self.disputed[int(j)]

    def fair(self, j: int, image: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """The goal without what this frame cannot tell, for images (H, W, 3)."""
        if self.disputed is None:
            return goal
        return torch.where(self.disputed[int(j)][..., None], image.detach(), goal)

    def plane(self, points: np.ndarray, count: int = 16):
        """The smoothed surface next to each point: a place, a normal, a verdict."""
        s = self.surface
        distance, index = self.tree.query(points, k=count, workers=-1)
        near = s.normal[index[:, 0]]
        # The other side of a thin part is not the same surface.
        alike = (s.normal[index] * near[:, None]).sum(2) > 0.5
        past = np.maximum(distance - distance[:, :1], 0) / (1.5 * self.width)
        weight = np.exp(-0.5 * past**2) * alike * (1 / (0.3 + s.spread[index]) ** 2)
        weight = (weight / weight.sum(1, keepdims=True))[..., None]
        place = (s.position[index] * weight).sum(1)
        normal = (s.normal[index] * weight).sum(1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
        offset = points - place
        out = (offset * normal).sum(1)
        beside = np.sqrt(np.maximum((offset**2).sum(1) - out**2, 0))
        # On a curve the points around lie too deep and their own planes pass
        # too high by the same amount.
        above = ((points[:, None] - s.position[index]) * s.normal[index]).sum(2)
        above = (above * weight[..., 0]).sum(1)
        lift = 0.5 * (out - above)
        out, place = out - lift, place + lift[:, None] * normal
        return place, normal, out, beside

    def buried(self, out: np.ndarray, beside: np.ndarray) -> np.ndarray:
        """Under sure skin, not in a gap of it such as an eye.

        Farther in, a splat may belong to the other side of the subject, like
        hair at the back of a head whose face was measured.
        """
        return (out < -self.reach) & (out > -4 * self.reach) & (beside < -out)

    def free(self, points: np.ndarray) -> np.ndarray:
        """Points that belong to something else than the sure surface."""
        _, _, out, beside = self.plane(points)
        return (np.hypot(out, beside) > self.reach) & ~self.buried(out, beside)

    def cloud(self) -> dict[str, np.ndarray]:
        """Opaque sheets that cover the sure surface without gaps."""
        s = self.surface
        _, normal, out, _ = self.plane(s.position)
        side = 0.6 * self.pitch.clip(0.5 * self.width, 3 * self.width)
        return {
            "x": (s.position - out[:, None] * normal).astype("f4"),
            "q": facing(normal).astype("f4"),
            "s": np.stack((side, side, np.full(len(s), self.thickness / 2)), 1).astype(
                "f4"
            ),
            "o": np.full(len(s), 0.8, "f4"),
            "c": s.color.clip(0.01, 0.99).astype("f4"),
        }

    def resurface(self, cloud: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Put sheets in place of all splats on or under the sure surface."""
        keep, sheets = self.free(cloud["x"]), self.cloud()
        return {k: np.concatenate((v, cloud[k][keep])) for k, v in sheets.items()}

    def _tie(self, x: torch.Tensor):
        # Limit the working set of neighbourhood queries on dense detail runs.
        points = x.detach().cpu().numpy()
        blocks = [self.plane(points[i : i + 250000]) for i in range(0, len(points), 250000)]
        place, normal, out, beside = (np.concatenate(a) for a in zip(*blocks, strict=True))
        good = (beside < 2.5 * self.width) & (abs(out) <= self.reach)

        def tensor(value, dtype=x.dtype):
            return torch.as_tensor(value, dtype=dtype, device=x.device)

        self.tied = (
            tensor(np.flatnonzero(good), torch.long),
            tensor(place[good]),
            tensor(normal[good]),
            tensor(np.flatnonzero(self.buried(out, beside)), torch.long),
        )

    @torch.no_grad()
    def apply(self, x: torch.Tensor, q: torch.Tensor, log_s: torch.Tensor, logit_o):
        """Move, turn and flatten the tied splats, and hide the buried ones."""
        if self.tied is None or self.count % self.every == 0:
            self._tie(x)
        self.count += 1
        index, place, normal, buried = self.tied
        out = ((x[index] - place) * normal).sum(1, keepdim=True)
        x[index] += (out.clamp(-self.band, self.band) - out) * normal
        q[index] = turned(F.normalize(q[index], dim=1), normal)
        log_s[index, 2] = log_s[index, 2].clamp(max=float(np.log(self.thickness)))
        logit_o[buried] = -6.0

    def forget(self):
        """Look for the surface again after splats changed places."""
        self.tied = None
