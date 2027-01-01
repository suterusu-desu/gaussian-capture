"""Source-ray evidence preserved by dense registration and consumed by audit.

Independent implementation of DMap (arXiv:2612.35478), Eq. 3 and the beta=1
noise scaling in Appendix B. These are local linearized estimates with
fixed cameras. Agreement with the fitted model is not independent validation.
"""

import hashlib

import numpy as np

from .rays import TriangleRays

RAY = np.dtype(
    [
        ("source", "<i4"),
        ("pixel", "<f4", (2,)),
        ("depth", "<f4"),
        ("relative_sigma", "<f4"),
        ("error_px", "<f4"),
        ("observations", "<i4"),
        ("noise_sigma", "<f4"),
    ]
)
KEYS = ("dense_rays", "seed_ray", "dense_digest")
_INPUTS = ("W", "K", "resolution", "names", "p", "dense_rays", "seed_ray")


def _digest(scene):
    h = hashlib.sha256()
    for key in _INPUTS:
        a = np.ascontiguousarray(scene[key])
        h.update(str((key, a.dtype, a.shape)).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def record(scene, valid, pixels, xyz, W, i, j, sigma, error, count, energy, *, source_ids=None):
    """Keep all subject rays before reliability filtering and random subsampling."""
    v, k = valid.nonzero(as_tuple=True)
    rays = np.empty(len(v), dtype=RAY)
    rays["source"] = v.cpu().numpy()
    if source_ids is not None:
        ids = np.asarray(source_ids)
        if (
            ids.shape != (len(valid),) or ids.dtype.kind not in "iu"
            or np.any(ids < 0) or np.any(ids >= len(scene["W"]))
            or np.any(ids[1:] <= ids[:-1])
            or not np.array_equal(W[:len(ids)].cpu().numpy(), scene["W"][ids])
        ):
            raise ValueError("Expected ordered source IDs matching the measured cameras")
        rays["source"] = ids[rays["source"]]
    rays["pixel"] = pixels[v, k].cpu().numpy()
    depth = (xyz[v, k] * W[v, 2, :3]).sum(-1) + W[v, 2, 3]
    rays["depth"] = depth.cpu().numpy()
    rays["relative_sigma"] = sigma[v, k].cpu().numpy()
    rays["error_px"] = error[v, k].cpu().numpy()
    rays["observations"] = n = count[v, k].cpu().numpy()
    b = energy[v, k].double().cpu().numpy()
    used = n > 0
    kappa = b[used].sum() / max(1, (2 * n[used] - 1).sum())
    rays["noise_sigma"] = rays["relative_sigma"] * np.sqrt(
        (2 * kappa + b) / (2 * n + 1)
    )
    # nonzero() is row-major. Seed order follows the actual random pick.
    lookup = valid.long().flatten().cumsum(0)
    scene["seed_ray"] = (lookup[i * valid.shape[1] + j] - 1).cpu().numpy()
    scene["dense_rays"] = rays
    scene["dense_digest"] = np.asarray(_digest(scene))


def read(scene):
    """Load the registration evidence, or None for a plain scene without it."""
    keys = set(scene)
    if not keys.intersection(KEYS):
        return None
    if not keys.issuperset((*_INPUTS, "dense_digest")):
        raise ValueError("Incomplete dense ray evidence")
    # NPZ lookup decompresses on every access. Read large arrays just once.
    scene = {key: scene[key] for key in (*_INPUTS, "dense_digest")}
    rays, seed = scene["dense_rays"], scene["seed_ray"]
    if (
        rays.dtype != RAY
        or rays.ndim != 1
        or not len(rays)
        or seed.dtype.kind not in "iu"
        or seed.shape != (len(scene["p"]),)
        or np.any(seed < 0)
        or np.any(seed >= len(rays))
        or np.any(rays["source"] < 0)
        or np.any(rays["source"] >= len(scene["W"]))
        or np.any(np.diff(rays["source"]) < 0)
        or np.any(rays["pixel"] < 0)
        or np.any(rays["pixel"] >= scene["resolution"])
        or np.any(rays["depth"] <= 0)
        or any(
            not np.isfinite(rays[key]).all() or (rays[key] < 0).any()
            for key in RAY.names
        )
    ):
        raise ValueError("Invalid dense ray measurements or seed indices")
    if str(scene["dense_digest"]) != _digest(scene):
        raise ValueError("Dense ray evidence no longer matches cameras or seeds")
    return rays


def compare_depth(rays, depth):
    """Compare candidate camera Z at the exact continuous source pixels.

    Positive infinity denotes a miss. Positive signed differences are farther
    from the camera. The 3-sigma screen assumes exact candidate geometry.
    """
    depth = np.asarray(depth, dtype=float)
    if depth.shape != rays.shape or np.isnan(depth).any() or (depth <= 0).any():
        raise ValueError("Expected positive depth per ray or infinity for a miss")
    supported = (rays["observations"] >= 3) & (rays["error_px"] < 2.4)
    valid = supported & np.isfinite(depth) & (rays["noise_sigma"] > 0)
    delta = depth - rays["depth"]
    outside = valid & (np.abs(np.log(depth / rays["depth"])) > 3 * rays["noise_sigma"])
    return delta, valid, outside


def audit(scene, ids, vertices, faces, backend):
    """Group evidence by the original source camera, without mixing splits."""
    rays = read(scene)
    if rays is None:
        return None
    tester = TriangleRays(vertices, faces, backend) if faces is not None else None
    W, K = scene["W"].astype(float), scene["K"].astype(float)
    summary = []
    for i in ids:
        start, stop = np.searchsorted(rays["source"], [i, i + 1])
        part = rays[start:stop]
        ordinary = part[part["observations"] > 0]
        row = {"source": int(i), "rays": len(part), "observed": len(ordinary)}
        summary.append(row)
        if not len(ordinary):
            continue
        for name in ("relative_sigma", "error_px", "observations", "noise_sigma"):
            row["median_" + name] = float(np.median(ordinary[name]))
        if tester is None:
            continue
        origin = -W[i, :3, :3].T @ W[i, :3, 3]
        uv1 = np.column_stack((ordinary["pixel"], np.ones(len(ordinary))))
        dirs = uv1 @ np.linalg.inv(K[i]).T @ W[i, :3, :3]
        _, distance = tester.first_hit(origin, dirs)
        depth = distance / np.linalg.norm(dirs, axis=1)
        delta, valid, outside = compare_depth(ordinary, depth)
        row.update(
            missed=int(np.isinf(depth).sum()),
            compared=int(valid.sum()),
            beyond_3sigma=int(outside.sum()),
        )
        if valid.any():
            row["median_signed_depth"] = float(np.median(delta[valid]))
            row["median_absolute_depth"] = float(np.median(np.abs(delta[valid])))
    return summary
