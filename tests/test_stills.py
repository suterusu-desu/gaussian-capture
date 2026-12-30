# SPDX-License-Identifier: MIT
"""Synthetic mixed-resolution exposure contracts."""

import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from gaussian_capture import (
    BUNDLE_SCHEMA,
    CalibratedStill,
    read_bundle,
    read_stills,
    validate_bundle,
    write_bundle,
)


def _base(root, stills=()):
    w = np.repeat(np.eye(4)[None], 3, axis=0)
    w[:, 2, 3] = 8
    return write_bundle(
        root,
        W=w,
        K=np.repeat(np.eye(3)[None], 3, axis=0),
        resolution=(16, 8),
        splats={
            "x": [[1, 2, 3]],
            "q": [[1, 0, 0, 0]],
            "s": [[1, 1, 1]],
            "o": [0.9],
            "c": [[0.1, 0.2, 0.3]],
        },
        stills=stills,
        splits={"train": [0, 1], "held": [2]},
        export_ply=False,
    )


def _exposure(path):
    path.mkdir(exist_ok=True)
    size = (73, 35)
    Image.new("RGB", size).save(path / "rgb.png")
    Image.new("L", size, 255).save(path / "mask.png")
    return CalibratedStill(
        "detail",
        path / "rgb.png",
        size,
        np.eye(4),
        np.array([[64, 0, 31], [0, 65, 18], [0, 0, 1]]),
        tags=("macro", "detail"),
        matte=path / "mask.png",
        weight=0.6,
    )


def test_mixed_sizes_relative_paths_and_fixed_primary_splits(tmp_path, monkeypatch):
    old = read_bundle(_base(tmp_path / "original"))
    assert "stills" not in old.manifest
    assert old.stills == ()
    path = tmp_path / "second"
    first = _exposure(path)
    external = tmp_path / "wide.png"
    Image.new("RGB", (25, 70)).save(external)
    other = replace(first, image=external, id="far", resolution=(25, 70), matte=None)
    b = read_bundle(_base(path, [first, other]))
    assert b.manifest["schema"] == BUNDLE_SCHEMA
    assert b.splits == old.splits
    np.testing.assert_array_equal(b.W, old.W)
    np.testing.assert_array_equal(b.K, old.K)
    assert b.manifest["stills"][0]["matte"] == "mask.png"
    assert b.manifest["stills"][1]["image"] == external.as_posix()
    monkeypatch.chdir(path.parent)
    parsed = read_stills("second/manifest.json")
    assert parsed[1].resolution == (25, 70)
    assert parsed[0].image == first.image
    assert parsed[0].tags == ("macro", "detail")
    assert parsed[0].weight == 0.6
    np.testing.assert_array_equal(parsed[0].K, first.K)
    np.testing.assert_array_equal(parsed[0].W, first.W)
    assert not b.stills[1].K.flags.writeable
    path.joinpath("rgb.png").unlink()
    assert any("stills" in err for err in validate_bundle(path))


@pytest.mark.parametrize(
    "bad",
    [
        {"id": ""},
        {"resolution": [35, 73]},
        {"weight": float("nan")},
        {"weight": True},
        {"W": np.diag([1, -1, 1, 1])},
        {"K": np.eye(4)},
        {"K": np.zeros((3, 3))},
        {"tags": "detail"},
        {"tags": ["x", "x"]},
    ],
)
def test_bad_records(tmp_path, bad):
    view = _exposure(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        _base(tmp_path, [replace(view, **bad)])


def test_still_validation_and_json_read(tmp_path):
    view = _exposure(tmp_path)
    with pytest.raises(ValueError, match="Duplicate still"):
        _base(tmp_path, [view, view])
    with pytest.raises(ValueError, match="single-channel"):
        _base(tmp_path, [replace(view, matte=view.image)])
    source = tmp_path / "stills.json"
    record = view.record(tmp_path)
    del record["matte"], record["weight"]
    source.write_text(json.dumps([record]), encoding="utf8")
    assert read_stills(source)[0].weight == 1
    b = _base(tmp_path, [view])
    manifest = b / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf8"))
    data["stills"] = [None]
    manifest.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="calibrated stills"):
        read_bundle(b)
