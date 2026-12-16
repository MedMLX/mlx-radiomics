"""ROI reductions preserve directional cancellation and independently summed levels."""

import math

import numpy as np
import pytest

from mlxradiomics.features.texture import neighborhood_totals
from mlxradiomics.numerics.reduction import (
    compensated_masked_pair_sum_rows,
    compensated_sum_rows,
    directional_mean,
    sum_rows,
)
from mlxradiomics.numerics.runtime import array_from_bool, mx


@pytest.mark.parametrize("shape", [(0, 4), (0,), (3, 0), (3, 0, 5)])
def test_empty_row_sums_preserve_the_batch(shape: tuple[int, ...]) -> None:
    sums = sum_rows(mx.zeros(shape, dtype=mx.float32))
    assert sums.dtype == mx.float32
    np.testing.assert_array_equal(np.asarray(sums, dtype=np.float32), np.zeros(shape[0]))


@pytest.mark.parametrize("shape", [(0, 5), (3, 0), (0, 0)])
def test_empty_compensated_rows_have_zero_totals(shape: tuple[int, int]) -> None:
    values = mx.zeros(shape, dtype=mx.float32)
    mask = mx.zeros(shape, dtype=mx.bool_)
    scale = mx.ones((shape[0],), dtype=mx.float32)
    for sums in (
        compensated_sum_rows(values),
        compensated_masked_pair_sum_rows(values, values, mask, scale),
    ):
        assert sums.dtype == mx.float32
        np.testing.assert_array_equal(np.asarray(sums, dtype=np.float32), np.zeros(shape[0]))


@pytest.mark.parametrize("width", [3, 127, 129, 512, 513, 1025, 2049])
def test_masked_pair_sums_recover_scaled_tails_by_row(width: int) -> None:
    # Cancel high parts across the row. Include a masked NaN and give each
    # row different low parts, a distinct divisor and a different mask.
    high = np.ones((3, width), dtype=np.float32)
    high[:, 0], high[:, -1] = 1e8, -1e8
    low = np.broadcast_to(np.array([[0.5], [-0.25], [0.125]], dtype=np.float32), high.shape)
    mask = np.ones_like(high, dtype=np.bool_)
    mask[1, 1:-1:2] = False
    mask[2] = False
    high[~mask] = np.nan
    scale = np.array([1, 2, 4], dtype=np.float32)
    expected = np.array([
        math.fsum(float(x) for part in (high, low) for x in part[i, mask[i]]) / scale[i]
        for i in range(len(high))
    ], dtype=np.float32)
    totals = compensated_masked_pair_sum_rows(
        mx.array(high), mx.array(low), array_from_bool(mask), mx.array(scale)
    )
    np.testing.assert_array_equal(np.asarray(totals, dtype=np.float32), expected)


def test_pairwise_sum_checks_dtype_before_returning_an_empty_batch() -> None:
    with pytest.raises(ValueError, match="float32 or int32"):
        sum_rows(mx.zeros((0, 3), dtype=mx.float16))


def test_many_short_rows_sum_independently() -> None:
    rows = 2**17 + 1
    values = np.arange(2 * rows, dtype=np.int32).reshape(rows, 2)
    sums = sum_rows(mx.array(values))
    np.testing.assert_array_equal(
        np.asarray(sums, dtype=np.int32), values.sum(axis=1, dtype=np.int32)
    )


def test_pairwise_tree_keeps_row_boundaries_across_changing_widths() -> None:
    # Each chunk ends at a different column. Powers of two and adjacent widths
    # exercise the same compiled block with and without cross-row padding.
    rng = np.random.default_rng(204)
    for width in (3, 4, 513, 1024, 1025, 2049, 2048, 2**20 + 3, 1026):
        values = rng.integers(-20, 21, size=(3, width), dtype=np.int32)
        counts = sum_rows(mx.array(values))
        assert counts.dtype == mx.int32
        np.testing.assert_array_equal(
            np.asarray(counts, dtype=np.int32), values.sum(axis=1, dtype=np.int32)
        )
        floats = values.astype(np.float32)
        floats[:, 0:2] = [1e8, 1]
        floats[:, 2] = -1e8
        # The first two leaves round to 1e8 before cancellation. Compute each
        # subsequent level in NumPy with a separate output for every pair.
        expected = floats
        while expected.shape[1] > 1:
            if expected.shape[1] % 2:
                expected = np.pad(expected, ((0, 0), (0, 1)))
            expected = expected[:, ::2] + expected[:, 1::2]
        sums = sum_rows(mx.array(floats))
        assert sums.dtype == mx.float32
        np.testing.assert_array_equal(np.asarray(sums, dtype=np.float32), expected[:, 0])


@pytest.mark.parametrize("compensated", [False, True])
def test_directional_mean_retains_order_and_ignores_inactive_nan(compensated: bool) -> None:
    values = mx.array([
        [2**24, float("nan"), 1, -2**24],
        [float("inf"), float("nan"), 1, 0],
        [float("inf"), float("nan"), -float("inf"), 0],
        [1, float("nan"), 2, 6],
    ], dtype=mx.float32)
    active = mx.array([True, False, True, True])
    expected = np.array([np.float32(1 / 3) if compensated else 0, np.inf, np.nan, 3],
                        dtype=np.float32)
    np.testing.assert_array_equal(
        np.asarray(directional_mean(values, active, compensated=compensated), dtype=np.float32),
        expected,
    )
    np.testing.assert_array_equal(
        np.asarray(directional_mean(values, mx.zeros((4,), dtype=mx.bool_),
                                    compensated=compensated), dtype=np.float32),
        np.full((4,), np.nan, dtype=np.float32),
    )


@pytest.mark.parametrize("width", [65, 513, 1025, 4097])
def test_roi_ngtdm_totals_match_independent_counts_and_sums(width: int) -> None:
    # Cross reduction sizes and partial tails; an unoccupied level must stay zero.
    rng = np.random.default_rng(846)
    bins = rng.integers(1, 5, size=(1, width), dtype=np.int32)
    eligible = rng.random((1, width)) > 0.2
    difference = (rng.random((1, width)) * 4).astype(np.float32)
    selected = [eligible & (bins == level) for level in range(1, 6)]
    expected_n = [np.count_nonzero(mask) for mask in selected]
    expected_s = [math.fsum(float(value) for value in difference[mask]) for mask in selected]
    # Ineligible samples must not contribute invalid labels or NaNs to the sums.
    bins[~eligible] = 0
    difference[~eligible] = np.nan
    with mx.stream(mx.gpu):
        n, s = neighborhood_totals(
            mx.array(bins), array_from_bool(eligible), mx.array(difference), 5, queued=True,
        )
        actual_n = np.asarray(n, dtype=np.int32)[0]
        actual_s = np.asarray(s, dtype=np.float32)[0]
    np.testing.assert_array_equal(actual_n, expected_n)
    # Bound relative reduction error to two float32 epsilons without prescribing
    # an addition tree. Zero reference sums still require exact zero (atol=0).
    np.testing.assert_allclose(actual_s, expected_s, rtol=2 * np.finfo(np.float32).eps, atol=0)


@pytest.mark.parametrize("width", [1025, 2**20 + 3])
def test_compensated_sum_recovers_absorbed_units_across_tree_passes(width: int) -> None:
    # Units added beside +-1e8 round away in float32 partial sums (ulp 8) and return only
    # through the two-sum errors. Above 1024 leaves the tree spans several Metal passes;
    # 2**20 + 3 leaves need 21 levels, more than one error-accumulation link.
    rng = np.random.default_rng(width)
    values = np.zeros((2, width), dtype=np.float32)
    values[:, 0], values[:, -1] = 1e8, -1e8
    units = rng.choice(np.arange(1, width - 1), size=37, replace=False)
    values[0, units], values[1, units] = 1.0, -0.5
    expected = np.array([math.fsum(row.astype(np.float64)) for row in values], np.float32)
    observed = np.asarray(compensated_sum_rows(mx.array(values)), dtype=np.float32)
    np.testing.assert_array_equal(observed, expected)
