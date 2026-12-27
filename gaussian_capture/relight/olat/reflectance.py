# SPDX-License-Identifier: MIT
"""Transfer identified intrinsic quantities along explicit surface correspondence.

No proximity search. A compact material archive carries no camera evidence
and cannot be replayed as a second set of geometry observations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np

from .solve import FORMAT as SOLUTION
from .solve import Evidence
from .surface import finite

FORMAT = "gaussian-capture.reflectance/1"
LUMA = np.array([0.2126, 0.7152, 0.0722])


def scale(reference, measured, confidence):
    """One robust power ratio, without adjusting individual colour channels."""
    x, y, w = [np.asarray(p, float) for p in (reference, measured, confidence)]
    if (
        w.ndim != 1
        or x.shape != (len(w), 3)
        or y.shape != x.shape
        or not all(np.isfinite(v).all() for v in (x, y, w))
        or min(w.min(initial=0), x.min(initial=0), y.min(initial=0)) < 0
    ):
        raise ValueError("Invalid linear calibration data")
    a, b = x @ LUMA, y @ LUMA
    ok = (w > 0.0) & (a > 0.005) & (b > 0.005) & (a < 0.95) & (b < 0.95)
    if ok.sum() < 8:
        raise ValueError("Too few shared observations for reflectance calibration")
    q = np.log(a[ok] / b[ok])
    weight = w[ok]
    # Weighted median followed by a redescending influence function.
    order = np.argsort(q)
    mid = np.searchsorted(np.cumsum(weight[order]), 0.5 * weight.sum())
    shift = q[order[mid]]
    for _ in range(5):
        shift = np.average(q, weights=weight / (1 + ((q - shift) / 0.16) ** 2))
    return float(np.exp(shift))


@dataclass(frozen=True)
class Samples:
    normals: np.ndarray
    confidence: np.ndarray
    albedo: np.ndarray
    specular: np.ndarray
    roughness: np.ndarray
    material_confidence: np.ndarray


@dataclass(frozen=True)
class Reflectance(Samples):
    """Dimensionless material estimates on a registered vertex subset."""

    indices: np.ndarray
    points: np.ndarray

    def __post_init__(self):
        # Share the exact format and range checks of the original solution.
        n = np.asarray(self.normals, float)
        if n.ndim != 2 or n.shape[1] != 3:
            raise ValueError("Invalid normal array")
        verified = Evidence(
            **{f.name: getattr(self, f.name) for f in fields(self)},
            tensor=n[:, :, None] * n[:, None, :],
        )
        for f in fields(self):
            object.__setattr__(self, f.name, getattr(verified, f.name))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            fmt = a["format"].item() if "format" in a else None
            if fmt == FORMAT:
                return cls(**{f.name: a[f.name] for f in fields(cls)})
            if fmt != SOLUTION:
                raise ValueError("Expected an OLAT solution or material transfer")
        e = Evidence.load(path)
        return cls(**{f.name: getattr(e, f.name) for f in fields(cls)})

    def save(self, path):
        with open(path, "xb") as f:
            np.savez_compressed(f, format=FORMAT, **asdict(self))

    def verify(self, vertices, *, atol=1.0e-4):
        v = np.asarray(vertices, float)
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not np.isfinite(v).all()
            or not 0 <= atol < np.inf
            or self.indices.max() >= len(v)
            or not np.allclose(v[self.indices], self.points, rtol=0, atol=atol)
        ):
            raise ValueError(
                "Photometric locations do not match the registered surface"
            )

    def on_vertices(self, vertices, *, minimum=0.1):
        self.verify(vertices)
        if not 0 < minimum <= 1:
            raise ValueError("Expected a positive confidence threshold in (0,1]")
        values = {}
        for f in fields(Samples):
            v = getattr(self, f.name)
            c = (
                self.confidence
                if f.name in ("normals", "confidence")
                else self.material_confidence
            )
            keep = c >= minimum
            full = np.zeros((len(vertices), *v.shape[1:]), dtype=float)
            full[self.indices[keep]] = v[keep]
            values[f.name] = full
        return Samples(**values)

    def sample(self, vertices, tri, bary, *, minimum=0.1):
        """Interpolate with missing-data weights inside each attached triangle."""
        values = self.on_vertices(vertices, minimum=minimum)
        t = np.asarray(tri)
        if (
            t.dtype.kind not in "iu"
            or t.ndim != 2
            or t.shape[1] != 3
            or t.min(initial=0) < 0
            or t.max(initial=0) >= len(vertices)
        ):
            raise ValueError("Invalid surface triangle")
        b = finite(bary, t.shape, "barycentric coordinates")
        if (b < -1.0e-5).any() or not np.allclose(b.sum(1), 1, rtol=0, atol=1.0e-5):
            raise ValueError("Expected barycentric weights in a triangle")
        out = {}
        for key, names in (
            ("confidence", ("normals",)),
            ("material_confidence", ("albedo", "roughness", "specular")),
        ):
            w = getattr(values, key)[t] * b.clip(0, 1)
            total = w.sum(1)
            good = total >= minimum
            w = np.divide(w, total[:, None], where=good[:, None], out=np.zeros_like(w))
            out[key] = np.where(good, total, 0.0)
            for name in names:
                out[name] = np.einsum("ij,ij...->i...", w, getattr(values, name)[t])
        length = np.linalg.norm(out["normals"], axis=1)
        out["confidence"][length < 0.5] = 0.0
        out["normals"] = np.divide(
            out["normals"],
            length[:, None],
            out=np.zeros_like(out["normals"]),
            where=(length >= 0.5)[:, None],
        )
        return Samples(**out)
