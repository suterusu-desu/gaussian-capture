"""CPU pixel inspection for conventional front-to-back Gaussian compositing.

Use identical activated parameters, projection and render settings. Compare a
reconstructed pixel with the captured renderer output before attributing an
error. Tile culling, depth ties, clipping, different filtering, or downstream
tone mapping may change the result. This diagnostic assumes a pinhole camera,
no radius cutoff and no per-pixel postprocessing. Classic opacity is the default.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import lpmv


def _matrix(value, shape, name):
    data = np.asarray(value, dtype=np.float32)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"Expected finite {name} with shape {shape}")
    return data


def _real_harmonics(ray: np.ndarray, degree: int) -> np.ndarray:
    """Orthonormal real basis for degrees 1..degree, negative orders first."""
    length = np.linalg.norm(ray, axis=1)
    azimuth = np.arctan2(ray[:, 1], ray[:, 0])
    z = np.clip(ray[:, 2] / length, -1.0, 1.0)
    columns = []
    for ell in range(1, degree + 1):
        for order in range(-ell, ell + 1):
            m = abs(order)
            norm = (
                (2 * ell + 1)
                / (4 * np.pi)
                * math.factorial(ell - m)
                / math.factorial(ell + m)
            )
            amplitude = np.sqrt(norm if not m else 2 * norm) * lpmv(m, ell, z)
            if order < 0:
                amplitude *= np.sin(m * azimuth)
            elif order > 0:
                amplitude *= np.cos(m * azimuth)
            columns.append(amplitude)
    return np.stack(columns, axis=-1)


@dataclass(frozen=True)
class PixelContributions:
    """Visible primitive IDs in depth order with opacity before and after occlusion.

    All arrays except the input primitive count are sparse. The first weight
    equals the first local alpha. Later weights include the transmittance of
    every preceding contributor.
    """

    indices: np.ndarray
    alpha: np.ndarray
    weights: np.ndarray
    rays: np.ndarray
    count: int

    @property
    def opacity(self) -> float:
        return float(self.weights.sum())

    def _combine(self, values, background):
        b = np.asarray(background, dtype=np.float64)
        if b.shape not in ((), values.shape[1:]) or not np.isfinite(b).all():
            raise ValueError("Background must be a finite scalar or match the channels")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite visible features")
        return b + self.weights @ (values - b)

    def composite(self, features, background=0.0):
        """Composite an aligned N or N×C array of already shaded attributes."""
        features = np.asarray(features)
        if features.ndim not in (1, 2) or len(features) != self.count:
            raise ValueError(
                "Expected one scalar or feature vector per input primitive"
            )
        return self._combine(features[self.indices], background)

    def shaded_rgb(self, rgb, harmonics):
        """Evaluate the visible RGB values in the order of indices.

        rgb holds each primitive's constant RGB contribution, already including
        the 0.5 bias, as in the capture bundle. harmonics contains the remaining
        3, 8, or 15 real coefficients for degrees one through three.
        """
        rgb = np.asarray(rgb)
        harmonics = np.asarray(harmonics)
        if (
            rgb.shape != (self.count, 3)
            or harmonics.ndim != 3
            or harmonics.shape[::2] != (self.count, 3)
            or harmonics.shape[1] not in (3, 8, 15)
        ):
            raise ValueError("Expected N×3 RGB and N×{3,8,15}×3 higher-order harmonics")
        degree = math.isqrt(1 + harmonics.shape[1]) - 1
        basis = _real_harmonics(self.rays, degree)
        colour = rgb[self.indices] + np.einsum(
            "nk,nkc->nc", basis, harmonics[self.indices]
        )
        return np.maximum(colour, 0.0)

    def composite_sh(self, rgb, harmonics, background=0.0):
        """Reconstruct the observed RGB before display clipping."""
        return self._combine(self.shaded_rgb(rgb, harmonics), background)


class PinholeTrace:
    """Project once and inspect selected pixels of a fixed camera on CPU.

    Supply physical principal-axis scales, real-first quaternions (w,x,y,z),
    scalar opacity in [0,1], a world-to-camera matrix, and pixel intrinsics.
    Match eps2d, near_plane and far_plane to the source render. No special
    renderer or GPU dependencies are needed. Set antialiased=True to apply
    projected determinant compensation before the local alpha cutoff.
    """

    def __init__(
        self,
        means,
        quats,
        scales,
        opacities,
        view,
        intrinsics,
        *,
        eps2d: float,
        near_plane: float = 0.01,
        far_plane: float = 1e10,
        antialiased: bool = False,
    ):
        means = np.asarray(means, dtype=np.float32)
        if means.ndim != 2 or means.shape[1] != 3:
            raise ValueError("Expected N×3 means")
        self.count = n = len(means)
        means = _matrix(means, (n, 3), "means")
        q = _matrix(quats, (n, 4), "quaternions")
        s = _matrix(scales, (n, 3), "scales")
        o = np.asarray(opacities)
        if o.shape == (n, 1):
            o = o[:, 0]
        o = _matrix(o, (n,), "opacities")
        v = _matrix(view, (4, 4), "view matrix")
        k = _matrix(intrinsics, (3, 3), "intrinsics")
        if not np.isfinite([eps2d, near_plane, far_plane]).all() or not (
            eps2d > 0 and 0 <= near_plane < far_plane
        ):
            raise ValueError("Invalid filter variance or clipping planes")
        if (
            np.any(s <= 0)
            or np.any((o < 0) | (o > 1))
            or np.any(np.linalg.norm(q, axis=1) == 0)
        ):
            raise ValueError(
                "Use positive scales, nonzero quaternions and opacity in [0,1]"
            )
        if not np.allclose(v[3], [0, 0, 0, 1]) or not np.allclose(
            v[:3, :3] @ v[:3, :3].T, np.eye(3), atol=1e-4
        ):
            raise ValueError("Expected a rigid world-to-camera transform")
        if (
            k[0, 0] <= 0
            or k[1, 1] <= 0
            or k[0, 1] != 0
            or k[1, 0] != 0
            or not np.allclose(k[2], [0, 0, 1])
        ):
            raise ValueError("Expected positive focal lengths and skew-free intrinsics")

        p = means @ v[:3, :3].T + v[:3, 3]
        inside = (p[:, 2] > near_plane) & (p[:, 2] < far_plane) & (o >= 1 / 255)
        self._ids = np.flatnonzero(inside)
        self._opacity = o[inside]
        self._rays = means[inside] + v[:3, 3] @ v[:3, :3]
        p = p[inside]
        self._depth = p[:, 2]
        self._uv = (p @ k.T)[:, :2] / p[:, 2:]
        if not len(p):
            return

        # J = d(pixel)/d(world). Apply the full camera depth derivative to
        # both rows before projecting each oriented principal axis.
        jac = (v[None, :2, :3] - p[:, :2, None] / p[:, 2:, None] * v[2, :3]) / p[
            :, 2:, None
        ]
        rotation = (
            Rotation.from_quat(q[inside][:, [1, 2, 3, 0]]).as_matrix().astype("f")
        )
        axes = rotation * s[inside, None, :]
        basis = k[None, :2, :2] @ jac @ axes
        cov = basis @ basis.transpose(0, 2, 1)
        xx = cov[:, 0, 0] + eps2d
        yy = cov[:, 1, 1] + eps2d
        xy = cov[:, 0, 1]
        det = xx * yy - xy * xy
        if not np.isfinite(det).all() or np.any(det <= 0):
            raise ValueError("Ill-conditioned projected footprint")
        if antialiased:
            original = cov[:, 0, 0] * cov[:, 1, 1] - xy * xy
            self._opacity *= np.sqrt(np.clip(original / det, 0, 1))
        self._conic = yy / det, -xy / det, xx / det
        # Conservative bounds for the 1/255 local alpha threshold.
        radius = math.sqrt(2 * math.log(255)) + 1e-3
        self._bound = radius * np.sqrt(xx), radius * np.sqrt(yy)

    def _scan_fields(self, features):
        """The same projection, clipping and stable order for all attributes."""
        return (
            self._depth,
            self._uv,
            np.column_stack(self._conic).astype(np.float64),
            self._opacity,
            features[self._ids],
            np.argsort(self._depth, kind="stable"),
        )

    def composite_image(self, features, width: int, height: int) -> np.ndarray:
        """Sum T × alpha × signed N×C features into a float32 H×W×C image.

        Use intrinsics relative to the top left of this window. This is the
        forward operation of pixel(x, y).composite(features) on black, with
        no shading, clipping of attributes or division by opacity. Keep all
        occluders in the trace, including those with zero features. An all-ones
        column returns visible opacity. Install the align extra for CPU JIT.
        """
        from ._observations import _kernel

        width, height = operator.index(width), operator.index(height)
        if min(width, height) <= 0:
            raise ValueError("Image dimensions must be positive")
        data = np.asarray(features)
        if (
            data.ndim != 2
            or data.shape[0] != self.count
            or data.shape[1] < 1
            or data.dtype.kind not in "fiub"
        ):
            raise ValueError("Expected one real feature vector per input primitive")
        with np.errstate(over="ignore"):
            data = data.astype(np.float32, copy=False)
        if not np.isfinite(data).all():
            raise ValueError("Features must be finite in float32")
        if not len(self._ids):
            return np.zeros((height, width, data.shape[1]), np.float32)
        probes = np.empty((height, width, 0), np.float32)
        image, _, _, _ = _kernel()(*self._scan_fields(data), probes, None, None)
        return image[..., :-1]

    def pixel_operator(self, mask: np.ndarray):
        """Sparse front-to-back weights for selected pixels in row-major order.

        Returns a SciPy CSR matrix with one column per input primitive. Raw
        row sums give visible opacity. Empty rays remain empty. Use @ for
        signed feature images and .T @ for their exact fixed-view adjoint.
        The mask selects output rays only. Every occluder remains in the scan.
        """
        from scipy.sparse import csr_matrix

        from ._observations import _kernel

        mask = np.asarray(mask)
        if mask.ndim != 2 or mask.dtype != bool or not mask.size:
            raise ValueError("Expected a nonempty 2D boolean pixel mask")
        rows = np.count_nonzero(mask)
        shape = (rows, self.count)
        if not rows or not len(self._ids):
            return csr_matrix(shape, dtype=np.float32)
        selected = np.full(mask.shape, -1, np.int64)
        selected[mask] = np.arange(rows)
        args = self._scan_fields(np.empty((self.count, 0), np.float32))
        probes = np.empty((*mask.shape, 0), np.float32)
        # Two identical scans bound storage by the actual selected footprint.
        # Share clipping, depth ties and early termination with composite_image.
        ptr = np.zeros(rows + 1, np.int64)
        scan = _kernel()
        scan(*args, probes, None, None, selected, ptr[1:])
        np.cumsum(ptr, out=ptr)
        cursor = ptr[:-1].copy()
        ids = np.empty(ptr[-1], np.int64)
        weights = np.empty(ptr[-1], np.float32)
        scan(*args, probes, None, None, selected, cursor, ids, weights)
        if not np.array_equal(cursor, ptr[1:]):
            raise RuntimeError("Inconsistent contribution scan")
        return csr_matrix((weights, self._ids[ids], ptr), shape=shape)

    def pixel(self, x: int, y: int) -> PixelContributions:
        """Return the contributing primitives at zero-based integer pixel (x,y)."""
        x, y = operator.index(x), operator.index(y)
        if x < 0 or y < 0:
            raise ValueError("Pixel indices must be nonnegative")
        if not len(self._ids):
            empty = np.empty(0, dtype=float)
            return PixelContributions(
                self._ids.copy(), empty, empty, np.empty((0, 3)), self.count
            )
        dx = self._uv[:, 0] - (x + 0.5)
        dy = self._uv[:, 1] - (y + 0.5)
        bx, by = self._bound
        candidates = np.flatnonzero((np.abs(dx) < bx) & (np.abs(dy) < by))
        a, b, c = self._conic
        u, v = dx[candidates], dy[candidates]
        d2 = u * u * a[candidates] + 2 * u * v * b[candidates] + v * v * c[candidates]
        alpha = self._opacity[candidates] * np.exp(-0.5 * d2)
        valid = (d2 >= 0) & (alpha >= 1 / 255)
        candidates = candidates[valid]
        order = np.argsort(self._depth[candidates], kind="stable")
        candidates = candidates[order]
        alpha = np.minimum(alpha[valid][order].astype(float), 0.999)
        transmittance = np.cumprod(1.0 - alpha)
        # The rasterizer stops before adding the sample crossing the threshold.
        count = np.searchsorted(-transmittance, -1e-4, side="right")
        selected = candidates[:count]
        weights = alpha[:count] * np.r_[1.0, transmittance][:count]
        return PixelContributions(
            self._ids[selected],
            alpha[:count],
            weights,
            self._rays[selected].astype(float),
            self.count,
        )
