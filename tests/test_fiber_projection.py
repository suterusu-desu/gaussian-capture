# SPDX-License-Identifier: MIT
"""Analytic occlusion, ray ordering, coverage and material conditioning."""

import pytest
import torch

from gaussian_capture.relight.fiber_profile import occupancy
from gaussian_capture.relight.fiber_projection import FiberRaster, reference


def inputs():
    # All sites have the same depth. The center draw placed a regular
    # occluder first and between the two profiled sites.
    h, w = 3, 5
    index = torch.tensor([0, 2])
    tiles = [1, 2, 3, 0] * 6
    metadata = {
        "tile_size": 2,
        "flatten_ids": torch.tensor(tiles, dtype=torch.int32),
        "isect_offsets": torch.arange(0, 24, 4, dtype=torch.int32).view(1, 2, 3),
        "means2d": torch.tensor([0.5, 0.5]).expand(1, 4, 2),
        "depths": torch.ones(1, 4),
        "conics": torch.tensor([0.2, 0.0, 0.1]).expand(1, 4, 3),
        "opacities": torch.tensor([[0.6, 0.4, 0.8, 0.3]]),
    }
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    a = torch.exp(-0.1 * x.square() - 0.05 * y.square())
    m2 = 0.8 * a * (1 - 0.4 * a)
    m0 = 0.6 * a * (1 - 0.4 * a) * (1 - 0.8 * a) * (1 - 0.3 * a)
    mass = m0 + m2
    return {
        "index": index,
        "cross": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "width": torch.tensor([0.12, 0.34]),
        "view": torch.eye(4),
        "k": torch.eye(3),
        "mass": mass,
        "metadata": metadata,
    }, (m0, m2)


def test_overlapping_multitile_linear_integral():
    args, (m0, m2) = inputs()
    raster = FiberRaster.prepare(**args)
    a = torch.linspace(0.0, 1.5, 2 * 9 * 3).reshape(2, 9, 3)
    b = a.flip([0, 1])
    rgb, disagreement = reference(raster, a)
    assert disagreement < 1e-6
    assert rgb.min() > 0.0
    y, x = torch.meshgrid(torch.arange(3), torch.arange(5), indexing="ij")
    c0 = occupancy(0.2 * x, torch.tensor(1.0 / (1 - 0.2 + 0.12**2) ** 0.5))
    c2 = occupancy(0.1 * y, torch.tensor(1.0 / (1 - 0.1 + 0.34**2) ** 0.5))
    expected = (c0 @ a[0]) * m0[..., None] + (c2 @ a[1]) * m2[..., None]
    torch.testing.assert_close(rgb, expected)
    torch.testing.assert_close(
        rgb + reference(raster, b)[0], reference(raster, a + b)[0]
    )
    assert not reference(raster, a * 0.0)[0].any()
    torch.testing.assert_close(
        reference(raster, torch.ones_like(a))[0][..., 0], args["mass"]
    )


def test_opaque_stop_and_empty_tiles():
    args, _ = inputs()
    args["metadata"]["opacities"] = torch.tensor([[0.7, 0.999, 0.999, 0.8]])
    raster = FiberRaster.prepare(**args)
    rgb, disagreement = reference(raster, torch.ones(2, 9, 3))
    assert not rgb[0, 0].any()
    assert disagreement > 0.1
    args["mass"].zero_()
    args["metadata"]["isect_offsets"].zero_()
    args["metadata"]["flatten_ids"] = torch.empty(0, dtype=torch.int32)
    raster = FiberRaster.prepare(**args)
    rgb, disagreement = reference(raster, torch.ones(2, 9, 3))
    assert not rgb.any() and disagreement == 0
    with pytest.raises(ValueError, match="band"):
        reference(raster, torch.ones(2, 8, 3))


@pytest.mark.parametrize(
    "field",
    [
        "mass",
        "width",
        "index",
        "tile_size",
        "isect_offsets",
        "flatten_ids",
        "opacities",
        "conics",
    ],
)
def test_reject_corrupt_metadata(field):
    args, _ = inputs()
    if field == "mass":
        args["mass"][0, 0] = float("nan")
    elif field == "index":
        args["index"][:] = 0
    elif field == "width":
        args["width"][1] = 0
    elif field == "tile_size":
        args["metadata"]["tile_size"] = -1
    elif field in ("flatten_ids", "isect_offsets"):
        args["metadata"][field].flatten()[-1] = 55
    else:
        args["metadata"][field] = torch.zeros(3)
    with pytest.raises(ValueError):
        FiberRaster.prepare(**args)


def _threshold_raster(areas, active, target):
    n = len(areas)
    mass = torch.tensor([[target]], dtype=torch.float32)
    meta = {
        "tile_size": 16,
        "flatten_ids": torch.arange(n, dtype=torch.int32),
        "isect_offsets": torch.zeros(1, 1, 1, dtype=torch.int32),
        "depths": torch.ones(1, n),
        "means2d": torch.full((1, n, 2), 0.5),
        "conics": torch.tensor([1.0, 0.0, 1.0]).expand(1, n, 3),
        "opacities": torch.tensor([areas]),
    }
    return FiberRaster.prepare(
        torch.tensor(active),
        torch.tensor([1.0, 0.0, 0.0]).expand(len(active), 3),
        torch.full((len(active),), 0.1),
        torch.eye(4),
        torch.eye(3),
        mass,
        meta,
    )


@pytest.mark.parametrize("case", ["excluded", "included", "occluder", "wrong"])
def test_discrete_roundoff_at_the_opacity_cutoff(case):
    floor = 1.0 / 255.0
    low = float(torch.nextafter(torch.tensor(floor), torch.tensor(0.0)))
    high = float(torch.nextafter(torch.tensor(floor), torch.tensor(1.0)))
    red = torch.tensor([1.0, 0.1, 0.0])
    blue = torch.tensor([0.2, 0.0, 1.0])
    if case == "excluded":
        r = _threshold_raster([high, 0.25], [0, 1], 0.25)
        light = torch.stack((red, blue))
        expected = 0.25 * blue
    elif case == "included":
        r = _threshold_raster([low], [0], floor)
        light = red[None]
        expected = floor * red
    elif case == "occluder":
        r = _threshold_raster([low, 0.85], [1], 0.85 * (1.0 - floor))
        light = blue[None]
        expected = 0.85 * (1.0 - floor) * blue
    else:
        r = _threshold_raster([high, 0.33], [0, 1], 0.25)
        light = torch.stack((red, blue))
    light = light[:, None, :].expand(-1, 9, -1)
    z, t = reference(r, light)
    if case == "wrong":
        assert t > 0.002
    else:
        torch.testing.assert_close(z[0, 0], expected)
        assert t < 1.0e-6
