# SPDX-License-Identifier: MIT
import numpy as np
import pytest

from gaussian_capture.contributions import PinholeTrace


def trace(opacity):
    n = len(opacity)
    return PinholeTrace(
        np.column_stack((np.zeros((n, 2)), np.arange(n) + 1)),
        np.tile([1, 0, 0, 0], (n, 1)),
        np.full((n, 3), 0.08),
        opacity,
        np.eye(4),
        [[8, 0, 4.5], [0, 8, 2.5], [0, 0, 1]],
        eps2d=0.18,
    )


def test_visible_rows_and_adjoint_match_image():
    t = trace([0, 0.8, 0.7, 1, 1, 1, 0.5])
    rows = np.ones((5, 9), bool)
    rows[1:3, 3] = False
    b = t.pixel_operator(rows)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(t.count, 3))
    y = rng.normal(size=(rows.sum(), 3))
    np.testing.assert_allclose(b @ x, t.composite_image(x, 9, 5)[rows], atol=3e-7)
    np.testing.assert_allclose(np.sum((b @ x) * y), np.sum(x * (b.T @ y)), atol=1e-11)
    assert b[:, 0].nnz == 0
    for j, (v, u) in enumerate(zip(*np.nonzero(rows))):
        expected = t.pixel(u, v)
        np.testing.assert_array_equal(b.getrow(j).indices, expected.indices)
        np.testing.assert_allclose(b.getrow(j).data, expected.weights, atol=2e-7)
    # Third contribution would leave .2 * .3 * .001 < 1e-4 transmittance.
    assert t.pixel(4, 2).indices.tolist() == [1, 2]
    np.testing.assert_allclose(b[rows[:2].sum() + 3].sum(), 0.94, atol=2e-7)


def test_empty_visibility_and_invalid_rows():
    assert trace([0]).pixel_operator(np.ones((3, 2), bool)).nnz == 0
    assert trace([1]).pixel_operator(np.zeros((3, 2), bool)).shape == (0, 1)
    for mask in [np.ones(3, bool), np.zeros((0, 2), bool), [[1]]]:
        with pytest.raises(ValueError):
            trace([1]).pixel_operator(mask)
