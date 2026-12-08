"""Run, zone and dependence features from occupied integer count cells on Metal.

The coordinates retain original gray levels and sizes. Empty lattice cells do
not enter the storage or reductions, including for gray/size nonuniformity.
"""

from collections.abc import Collection

from mlxradiomics.features.distributions import integer_variance_terms, parse_size_request
from mlxradiomics.numerics.count_statistics import count_entropy
from mlxradiomics.numerics.reduction import sum_rows
from mlxradiomics.numerics.runtime import mx


def use_sparse_size(ng: int, ns: int) -> bool:
    """Select sparse ROI storage above a 64 MiB estimated dense working lattice.

    The representation depends only on the gray and size axes, so a memory budget
    cannot change a feature's reduction order. Gray and size indices are preserved.
    Voxel neighborhoods retain their fixed dense reduction tree and are separately
    bounded by the voxel scheduler's working-memory estimate.
    """
    return ng * ns * 128 > 64 * 1024**2


_INVALID_KEY = 1 << 62


def _segmented_group_sums(
    indices: mx.array,
    weights: mx.array,
    valid: mx.array,
    *,
    sorted_already: bool,
) -> tuple[mx.array, mx.array]:
    """Sum nonnegative ``weights`` over equal ``indices`` per row without host syncs.

    Invalid entries (``~valid``) receive zero weight. When ``sorted_already`` is True,
    valid entries in each row must already appear contiguously at the front in
    nondecreasing ``indices`` order. Each unique group's total weight sits at the
    last cell of that group with its ``indices`` value; all other slots have weight 0.
    """
    batch, width = indices.shape
    if not sorted_already:
        sort_keys = mx.where(valid, indices, _INVALID_KEY)
        order = mx.argsort(sort_keys, axis=1)
        indices = mx.take_along_axis(sort_keys, order, axis=1)
        weights = mx.take_along_axis(mx.where(valid, weights, 0), order, axis=1)
        valid = indices < _INVALID_KEY
    if width == 1:
        return mx.where(valid, indices, 0), mx.where(valid, weights, 0)
    false_col = mx.zeros((batch, 1), dtype=mx.bool_)
    same_prev = valid[:, 1:] & valid[:, :-1] & (indices[:, 1:] == indices[:, :-1])
    is_first = valid & ~mx.concatenate([false_col, same_prev], axis=1)
    is_last = valid & ~mx.concatenate([same_prev, false_col], axis=1)
    prefix = mx.cumsum(mx.where(valid, weights, 0), axis=1)
    shifted_prefix = mx.concatenate([mx.zeros((batch, 1), dtype=mx.int64), prefix[:, :-1]], axis=1)
    group_base = mx.cummax(mx.where(is_first, shifted_prefix, 0), axis=1)
    return mx.where(is_last, indices, 0), mx.where(is_last, prefix - group_base, 0)


def sparse_size_statistics(
    keys: mx.array,
    counts: mx.array,
    column_count: int,
    family: str,
    selected: Collection[str] | None = None,
    *,
    voxel_count: mx.array | int | None = None,
    total_count: mx.array | None = None,
    coalesced: bool = False,
) -> dict[str, mx.array]:
    """Evaluate size-matrix features from padded ``(batch, occupied cells)`` arrays.

    Each key is ``(gray_level - 1) * column_count + size - 1``. Counts are
    nonnegative integers; padded entries have zero count. GLDZM requires an
    explicit voxel count because its distance index cannot reconstruct volume.
    All count, marginalization and feature arithmetic runs in batched Metal
    segmented operations without per-row host synchronizations.

    ``coalesced`` states that the arrays come from ``sparse_counts.coordinate_counts``
    or ``merge_counts`` (each row sorted, unique, positive counts packed at the front,
    with zero-count padding at the tail).
    """
    spec, requested, voxels = parse_size_request(family, selected, voxel_count)
    size, small, large, low, high, entropy, variance, percentage = spec
    if requested is not None and not requested:
        return {}
    batch = counts.shape[0]
    if counts.shape[1] == 0:
        keys = mx.zeros((batch, 1), dtype=mx.int64)
        counts = mx.zeros((batch, 1), dtype=mx.int32)
    exact = counts.astype(mx.int64)
    if not coalesced:
        keys, exact = _segmented_group_sums(
            keys.astype(mx.int64), exact, (counts > 0) & (keys >= 0), sorted_already=False,
        )
    totals = (
        mx.sum(exact, axis=1) if total_count is None
        else total_count.astype(mx.int64)
    )
    total_f = totals.astype(mx.float32)
    safe_total = mx.maximum(totals, 1).astype(mx.float32)
    valid = exact > 0
    # Unused cells carry 0 count; clamp indices to >= 1 so p / i^2 and p / j^2 stay 0, not NaN.
    i = mx.where(valid, keys // column_count + 1, 1)
    j = mx.where(valid, keys % column_count + 1, 1)
    p = exact.astype(mx.float32) / safe_total[:, None]
    i_squared = mx.square(i.astype(mx.float32))
    j_squared = mx.square(j.astype(mx.float32))

    def wanted(name: str) -> bool:
        return requested is None or name in requested

    # Batch all (batch, width) sum_rows reductions into a single tree dispatch.
    reduction_terms: list[mx.array] = []
    reduction_keys: list[str] = []

    def add_sum(key: str, term: mx.array) -> None:
        reduction_keys.append(key)
        reduction_terms.append(term)

    if wanted(small + "Emphasis"):
        add_sum(small + "Emphasis", p / j_squared)
    if wanted(large + "Emphasis"):
        add_sum(large + "Emphasis", p * j_squared)

    marginal_specs = (
        (i, "GrayLevel", "GrayLevelVariance", coalesced),
        (j, size, variance, False),
    )
    for indices, group, variance_name, is_sorted in marginal_specs:
        need_nu = wanted(group + "NonUniformity") or wanted(group + "NonUniformityNormalized")
        need_var = wanted(variance_name)
        if not (need_nu or need_var):
            continue
        levels, weights = _segmented_group_sums(
            indices, exact, valid, sorted_already=is_sorted,
        )
        if need_nu:
            add_sum(f"_nu_{group}", mx.square(weights.astype(mx.float32)))
        if need_var:
            add_sum(variance_name, integer_variance_terms(levels, weights, safe_total))

    if wanted(low + "Emphasis"):
        add_sum(low + "Emphasis", p / i_squared)
    if wanted(high + "Emphasis"):
        add_sum(high + "Emphasis", p * i_squared)
    if wanted(small + "LowGrayLevelEmphasis"):
        add_sum(small + "LowGrayLevelEmphasis", p / (i_squared * j_squared))
    if wanted(small + "HighGrayLevelEmphasis"):
        add_sum(small + "HighGrayLevelEmphasis", p * i_squared / j_squared)
    if wanted(large + "LowGrayLevelEmphasis"):
        add_sum(large + "LowGrayLevelEmphasis", p * j_squared / i_squared)
    if wanted(large + "HighGrayLevelEmphasis"):
        add_sum(large + "HighGrayLevelEmphasis", p * i_squared * j_squared)
    if family == "gldm" and wanted("DependenceCountEnergy"):
        add_sum("DependenceCountEnergy", mx.square(p))

    reduced: dict[str, mx.array] = {}
    if reduction_terms:
        stacked = mx.concatenate(reduction_terms, axis=0)
        sums = mx.reshape(sum_rows(stacked), (len(reduction_terms), batch))
        for idx, key in enumerate(reduction_keys):
            reduced[key] = sums[idx]

    output: dict[str, mx.array] = {}
    for name in (
        small + "Emphasis",
        large + "Emphasis",
    ):
        if wanted(name):
            output[name] = reduced[name]
    for group, variance_name in (("GrayLevel", "GrayLevelVariance"), (size, variance)):
        if wanted(group + "NonUniformity"):
            output[group + "NonUniformity"] = reduced[f"_nu_{group}"] / total_f
        if wanted(group + "NonUniformityNormalized"):
            output[group + "NonUniformityNormalized"] = reduced[f"_nu_{group}"] / mx.square(total_f)
        if wanted(variance_name):
            output[variance_name] = reduced[variance_name] / safe_total
    if wanted(entropy):
        output[entropy] = count_entropy(exact, totals, mx.float32)
    for name in (
        low + "Emphasis",
        high + "Emphasis",
        small + "LowGrayLevelEmphasis",
        small + "HighGrayLevelEmphasis",
        large + "LowGrayLevelEmphasis",
        large + "HighGrayLevelEmphasis",
    ):
        if wanted(name):
            output[name] = reduced[name]
    if family == "gldm" and wanted("DependenceCountEnergy"):
        output["DependenceCountEnergy"] = reduced["DependenceCountEnergy"]
    if family == "gldm" and wanted("DependencePercentage"):
        denominator = totals if voxels is None else voxels
        output["DependencePercentage"] = total_f / denominator.astype(mx.float32)
    if percentage is not None and wanted(percentage):
        if family == "gldzm":
            assert voxels is not None
            denominator = voxels
        else:
            denominator = mx.sum(exact * j, axis=1)
        output[percentage] = total_f / denominator.astype(mx.float32)
    if requested is not None and (unknown := requested.difference(output)):
        raise ValueError(f"unknown {family} statistics: {', '.join(sorted(unknown))}")
    return output
