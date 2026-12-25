"""Subject-agnostic 3D Gaussian Splatting export for engines and ray tracers.

Provides:
- Standard binary 3DGS PLY export/import compatible with 3DGRUT and external viewers.
- Generic Khronos KHR_gaussian_splatting binary glTF 2.0 (GLB) export/import.
- Frame, covariance, and capture-to-glTF axis conversion helpers shared by downstream
  head, hair, and body packages.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SPLATS = "KHR_gaussian_splatting"
FLIP = np.array([1.0, -1.0, -1.0], "f")  # capture (+Y down, -Z frontal) to glTF axes
C0 = 0.28209479177387814
# Sign of each real harmonic, degrees 0 to 3, when y and z change sign.
MIRROR = np.array([1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1], "f")
TYPES = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}
CODES = {"f4": 5126, "u2": 5123, "u1": 5121}


def triangle_frames(vertices, faces):
    """Centroid, orthonormal axes and size of every triangle."""
    a, b, c = (vertices[faces[:, i]].astype(float) for i in range(3))
    e, f = b - a, c - a
    cross = np.cross(e, f)
    area, edge = (np.linalg.norm(v, axis=1).clip(1e-12) for v in (cross, e))
    x, n = e / edge[:, None], cross / area[:, None]
    axes = np.stack((x, np.cross(n, x), n), -1)
    return (a + b + c) / 3.0, axes, 0.5 * (edge + area / edge)


def mesh_frames(vertices, faces, corners, weights):
    """Normal and tangent of a surface frame on a neutral or posed carrier mesh."""
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)
    vertices, corners = np.asarray(vertices, float), np.asarray(corners, int)
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    around = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(around, faces[:, i], np.cross(b - a, c - a))
    normal = unit((unit(around)[corners] * weights[..., None]).sum(1))
    edge = vertices[corners[:, 1]] - vertices[corners[:, 0]]
    return normal, unit(edge - normal * (normal * edge).sum(1, keepdims=True))


def covariance(rotation, scale):
    """3x3 covariance from xyzw quaternions and standard deviations."""
    half = Rotation.from_quat(rotation).as_matrix() * scale[:, None]
    return half @ half.transpose(0, 2, 1)


def flip_rotation(wxyz):
    """Rotate capture orientations into glTF axes. Returns xyzw with a positive real part."""
    turn = Rotation.from_matrix(np.diag(FLIP).astype(float))
    q = (turn * Rotation.from_quat(np.roll(wxyz, -1, axis=1))).as_quat()
    return np.where(q[:, 3:] < 0, -q, q)


def frames(rotation, scale, outward):
    """Normal along the thinnest axis, turned outward, and tangent along the longest."""
    axes = Rotation.from_quat(rotation).as_matrix()
    order = np.argsort(scale, axis=1, kind="stable")
    pick = lambda k: np.take_along_axis(axes, order[:, None, k : k + 1], 2)[..., 0]
    normal, tangent = pick(0), pick(2)
    normal = np.where((normal * outward).sum(1, keepdims=True) < 0, -normal, normal)
    return normal, np.c_[tangent, np.ones(len(tangent))]


def cloud_to_gltf_attributes(
    cloud: dict[str, np.ndarray],
    *,
    scale_to_meters: float = 0.001,
    flip_axes: bool = True,
) -> dict[str, np.ndarray]:
    """Convert a free-space splat cloud dict (x, q, s, o, c, optional H) into glTF KHR_gaussian_splatting attributes."""
    x = np.asarray(cloud["x"], np.float32) * scale_to_meters
    s = np.asarray(cloud["s"], np.float32) * scale_to_meters
    q_wxyz = np.asarray(cloud["q"], np.float32)
    if flip_axes:
        x = x * FLIP
        rotation = flip_rotation(q_wxyz).astype(np.float32)
    else:
        q_xyzw = np.roll(q_wxyz, -1, axis=1)
        q_xyzw = q_xyzw / np.linalg.norm(q_xyzw, axis=1, keepdims=True).clip(1e-12)
        rotation = np.where(q_xyzw[:, 3:] < 0, -q_xyzw, q_xyzw).astype(np.float32)
    opacity = np.asarray(cloud["o"], np.float32).reshape(-1)
    c = np.asarray(cloud["c"], np.float32)
    sh0 = ((c - 0.5) / C0)[:, None, :]
    if "H" in cloud and cloud["H"] is not None:
        sh = np.concatenate([sh0, np.asarray(cloud["H"], np.float32)], axis=1)
    else:
        sh = sh0
    if flip_axes:
        sh = sh * MIRROR[: sh.shape[1], None]
    outward = x - x.mean(axis=0, keepdims=True)
    normal, tangent = frames(rotation, s, outward)
    attrs: dict[str, np.ndarray] = {
        "POSITION": x.astype(np.float32),
        "NORMAL": normal.astype(np.float32),
        "TANGENT": tangent.astype(np.float32),
        f"{SPLATS}:ROTATION": rotation.astype(np.float32),
        f"{SPLATS}:SCALE": s.astype(np.float32),
        f"{SPLATS}:OPACITY": opacity.astype(np.float32),
    }
    first = 0
    for degree in range(int(np.sqrt(sh.shape[1]))):
        for k in range(2 * degree + 1):
            attrs[f"{SPLATS}:SH_DEGREE_{degree}_COEF_{k}"] = sh[:, first + k].astype(np.float32)
        first += 2 * degree + 1
    return attrs


def write_ply(path: str | Path, attributes: dict[str, np.ndarray]) -> Path:
    """Write splats in the standard binary 3DGS PLY layout (3DGRUT-compatible)."""
    sh = [v for k, v in attributes.items() if ":SH_DEGREE_" in k]
    rest = np.stack(sh[1:], 2).reshape(len(sh[0]), -1) if len(sh) > 1 else None
    opacity = attributes[f"{SPLATS}:OPACITY"].astype(float).clip(1e-6, 1 - 1e-6)
    columns = {
        ("x", "y", "z"): attributes["POSITION"],
        ("nx", "ny", "nz"): attributes.get("NORMAL", np.zeros_like(attributes["POSITION"])),
        tuple(f"f_dc_{i}" for i in range(3)): sh[0],
    }
    if rest is not None:
        columns[tuple(f"f_rest_{i}" for i in range(rest.shape[1]))] = rest
    columns[("opacity",)] = np.log(opacity / (1 - opacity))[:, None]
    columns[tuple(f"scale_{i}" for i in range(3))] = np.log(
        np.asarray(attributes[f"{SPLATS}:SCALE"], float).clip(1e-12)
    )
    columns[tuple(f"rot_{i}" for i in range(4))] = np.roll(
        attributes[f"{SPLATS}:ROTATION"], 1, 1
    )
    names = [name for group in columns for name in group]
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {len(opacity)}"]
    lines += [f"property float {name}" for name in names] + ["end_header", ""]
    table = np.concatenate([np.asarray(v, "<f4") for v in columns.values()], 1)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes("\n".join(lines).encode() + table.tobytes())
    return out


def read_ply(path: str | Path) -> dict[str, np.ndarray]:
    """Read a binary little-endian 3DGS PLY file written by `write_ply`."""
    raw = Path(path).read_bytes()
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        raise ValueError("Invalid PLY header: missing end_header")
    header = raw[:idx].decode("ascii").splitlines()
    count = 0
    props: list[str] = []
    for line in header:
        parts = line.split()
        if len(parts) == 3 and parts[0] == "element" and parts[1] == "vertex":
            count = int(parts[2])
        elif len(parts) == 3 and parts[0] == "property" and parts[1] == "float":
            props.append(parts[2])
    body = raw[idx + len(marker) :]
    arr = np.frombuffer(body, dtype="<f4", count=count * len(props)).reshape(count, len(props))
    cols = {name: arr[:, i] for i, name in enumerate(props)}
    pos = np.stack([cols["x"], cols["y"], cols["z"]], axis=1).copy()
    nrm = (
        np.stack([cols["nx"], cols["ny"], cols["nz"]], axis=1).copy()
        if "nx" in cols
        else np.zeros_like(pos)
    )
    dc = np.stack([cols["f_dc_0"], cols["f_dc_1"], cols["f_dc_2"]], axis=1).copy()
    opacity = (1.0 / (1.0 + np.exp(-cols["opacity"].astype(np.float64)))).astype(np.float32)
    scale = np.exp(np.stack([cols["scale_0"], cols["scale_1"], cols["scale_2"]], axis=1)).astype(np.float32)
    rot_wxyz = np.stack([cols["rot_0"], cols["rot_1"], cols["rot_2"], cols["rot_3"]], axis=1).copy()
    rot_xyzw = np.roll(rot_wxyz, -1, axis=1)
    out: dict[str, np.ndarray] = {
        "POSITION": pos,
        "NORMAL": nrm,
        f"{SPLATS}:SCALE": scale,
        f"{SPLATS}:OPACITY": opacity,
        f"{SPLATS}:ROTATION": rot_xyzw,
        f"{SPLATS}:SH_DEGREE_0_COEF_0": dc,
    }
    rest_names = sorted(
        (k for k in cols if k.startswith("f_rest_")),
        key=lambda s: int(s.split("_")[-1]),
    )
    if rest_names:
        rest_flat = np.stack([cols[k] for k in rest_names], axis=1)
        n_rest = rest_flat.shape[1] // 3
        rest = rest_flat.reshape(count, 3, n_rest).transpose(0, 2, 1).copy()
        total = n_rest + 1
        max_deg = int(round(np.sqrt(total))) - 1
        idx_c = 0
        for deg in range(1, max_deg + 1):
            for k in range(2 * deg + 1):
                out[f"{SPLATS}:SH_DEGREE_{deg}_COEF_{k}"] = rest[:, idx_c]
                idx_c += 1
    return out


def write_splat_glb(
    path: str | Path,
    attributes: dict[str, np.ndarray],
    *,
    extras: dict | None = None,
    generator: str = "gaussian-capture",
    color: str = "srgb_rec709_display",
) -> Path:
    """Write a standalone KHR_gaussian_splatting binary glTF 2.0 (GLB) point primitive."""
    blob, views, accessors = bytearray(), [], []

    def add(value: np.ndarray, *, bounds: bool = False) -> int:
        value = np.asarray(value)
        if value.dtype.kind == "f":
            value = value.astype("<f4")
        flat = np.ascontiguousarray(value.reshape(len(value), -1))
        kind = value.dtype.str[1:]
        width = flat.shape[1] * flat.itemsize
        stride = -(-width // 4) * 4
        view = {"buffer": 0, "byteOffset": len(blob), "target": 34962, "byteStride": stride}
        rows = np.zeros((len(flat), stride), "u1")
        rows[:, :width] = flat.view("u1").reshape(len(flat), width)
        blob.extend(rows.tobytes())
        view["byteLength"] = len(blob) - view["byteOffset"]
        blob.extend(bytes(-len(blob) % 4))
        views.append(view)
        entry = {
            "bufferView": len(views) - 1,
            "componentType": CODES[kind],
            "count": len(flat),
            "type": TYPES[flat.shape[1]],
        }
        if bounds:
            entry |= {"min": flat.min(0).tolist(), "max": flat.max(0).tolist()}
        accessors.append(entry)
        return len(accessors) - 1

    named = {k: add(v, bounds=k == "POSITION") for k, v in attributes.items()}
    primitive = {
        "attributes": named,
        "mode": 0,
        "extensions": {SPLATS: {"kernel": "ellipse", "colorSpace": color}},
    }
    asset = {"version": "2.0", "generator": generator}
    if extras:
        asset["extras"] = extras
    document = {
        "asset": asset,
        "extensionsUsed": [SPLATS],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "splats", "mesh": 0}],
        "meshes": [{"primitives": [primitive]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    head = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    head += b" " * (-len(head) % 4)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial")
    with open(partial, "wb") as file:
        file.write(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob)))
        file.write(struct.pack("<I4s", len(head), b"JSON") + head)
        file.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    partial.replace(out)
    return out


def read_splat_glb(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    """Read a standalone KHR_gaussian_splatting GLB back as (attributes, extras)."""
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError("Not a complete binary glTF 2.0 file")
    size = struct.unpack_from("<I", data, 12)[0]
    document, blob = json.loads(data[20 : 20 + size]), memoryview(data)[28 + size :]
    kinds = {code: kind for kind, code in CODES.items()} | {5125: "u4"}

    def get(number: int) -> np.ndarray:
        entry = document["accessors"][number]
        view = document["bufferViews"][entry["bufferView"]]
        kind = np.dtype("<" + kinds[entry["componentType"]])
        width = {v: k for k, v in TYPES.items()}[entry["type"]]
        rows = np.ndarray(
            (entry["count"], width),
            kind,
            blob,
            view["byteOffset"],
            (view.get("byteStride", kind.itemsize * width), kind.itemsize),
        ).copy()
        return rows[:, 0] if width == 1 else rows

    prim = document["meshes"][0]["primitives"][0]
    attrs = {name: get(number) for name, number in prim["attributes"].items()}
    return attrs, dict(document.get("asset", {}).get("extras", {}))
