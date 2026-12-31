"""Features computed from count matrices: GLDM, GLRLM, GLSZM, GLDZM and NGTDM.

Inputs have a leading batch axis (one row per ROI or per voxel center). GLDM, GLRLM,
GLSZM and GLDZM matrices hold counts; NGTDM also includes sums of neighborhood
differences, which need not be integers. Names and formulas follow the PyRadiomics
feature classes except where the mathematical definition is corrected here: NGTDM
normalizes over centers with a nonempty neighborhood and uses IEEE singular-value
semantics instead of finite sentinels, and variance features center integer indices
before converting them to float32.
"""

from collections.abc import Collection
from math import isqrt
from typing import cast

from mlxradiomics.config.settings import NGTDM
from mlxradiomics.numerics.count_statistics import count_entropy
from mlxradiomics.numerics.reduction import CompensatedTotal, sum_rows
from mlxradiomics.numerics.runtime import evaluate, mx

type _SizeSpec = tuple[str, str, str, str, str, str, str, str | None]

_SIZE_SPECS: dict[str, _SizeSpec] = {
    "gldm": ("Dependence", "SmallDependence", "LargeDependence", "LowGrayLevel",
             "HighGrayLevel", "DependenceEntropy", "DependenceVariance", None),
    "glrlm": ("RunLength", "ShortRun", "LongRun", "LowGrayLevelRun",
              "HighGrayLevelRun", "RunEntropy", "RunVariance", "RunPercentage"),
    "glszm": ("SizeZone", "SmallArea", "LargeArea", "LowGrayLevelZone",
              "HighGrayLevelZone", "ZoneEntropy", "ZoneVariance", "ZonePercentage"),
    "gldzm": ("ZoneDistance", "SmallDistance", "LargeDistance", "LowGrayLevelZone",
              "HighGrayLevelZone", "ZoneDistanceEntropy", "ZoneDistanceVariance",
              "ZonePercentage"),
}


def parse_size_request(
    family: str,
    selected: Collection[str] | None,
    voxel_count: mx.array | int | None,
) -> tuple[_SizeSpec, frozenset[str] | None, mx.array | None]:
    """Validate ``family`` and ``voxel_count`` and normalize ``selected`` and ``voxels``."""
    if family not in _SIZE_SPECS:
        raise ValueError(f"unknown size-statistics family: {family}")
    requested = None if selected is None else frozenset(selected)
    if family == "gldzm" and voxel_count is None and (requested is None or requested):
        raise ValueError("gldzm requires an explicit voxel_count")
    voxels = (
        None if voxel_count is None else
        mx.array(voxel_count, dtype=mx.int64)
        if isinstance(voxel_count, int) else voxel_count.astype(mx.int64)
    )
    return _SIZE_SPECS[family], requested, voxels


def integer_variance_terms(
    levels: mx.array, weights: mx.array, safe_total_f: mx.array,
) -> mx.array:
    """Weighted squared offsets centered in exact integer arithmetic.

    The reference is the most frequent occupied index, so the bulk of the counts
    receive small offsets. Index shifts cancel because only differences matter.
    """
    reference = mx.take_along_axis(levels, mx.argmax(weights, axis=1)[:, None], axis=1)
    offsets = levels.astype(mx.int64) - reference.astype(mx.int64)
    mean_offset = (
        mx.sum(weights.astype(mx.int64) * offsets, axis=1).astype(mx.float32)
        / safe_total_f
    )
    centered = offsets.astype(mx.float32) - mean_offset[:, None]
    # Multiplication, not Metal ``pow`` (not correctly rounded on every Apple GPU):
    # the square of an exact offset stays exact, as in the sparse path.
    return weights.astype(mx.float32) * mx.square(centered)


def size_statistics(
    counts: mx.array,
    family: str,
    selected: Collection[str] | None = None,
    *,
    voxel_count: mx.array | int | None = None,
    total_count: mx.array | None = None,
) -> dict[str, mx.array]:
    """Compute GLDM, GLRLM, GLSZM or GLDZM features from count matrices.

    Args:
        counts: Array ``(batch, Ng, Ns)``. Axis 1 is the gray level ``i = 1..Ng`` and axis
            2 the dependence size, run length, zone size or zone distance ``j = 1..Ns``.
            Gray levels keep their original indices, so absent levels stay in the matrix
            with zero counts.
        family: ``"gldm"``, ``"glrlm"``, ``"glszm"`` or ``"gldzm"``. Selects the feature
            names, for example ``SmallDependenceEmphasis``, ``ShortRunEmphasis``,
            ``SmallAreaEmphasis`` or ``SmallDistanceEmphasis``.
        selected: Statistic names without the family prefix, or ``None`` to compute every
            statistic. Only requested features are constructed.
        voxel_count: Number of voxels represented by each row, as an integer or
            ``(batch,)`` integer array. Required for ``"gldzm"`` because a distance index
            cannot reconstruct voxel count from ``distance * zone count``. For ``"gldm"``
            it supplies the explicit denominator of ``DependencePercentage``; when
            omitted, the GLDM construction guarantees ``N_s == N_v`` and the ratio is one.
        total_count: Optional exact integer sum of each count matrix, reusable by aggregation.

    Returns:
        Feature name without the family prefix mapped to a ``(batch,)`` float32 array, in
        the same order as the all-statistics result. ``RunPercentage``, ``ZonePercentage``
        and ``DependencePercentage`` are included only for the families that define them.
        Empty count matrices have undefined normalized features; callers must exclude
        inactive directions before aggregating them.

    Notes:
        Gray-level and size/distance variances select an occupied integer reference
        index, subtract it in integer arithmetic, and only then convert the offsets to
        float32. This retains a small variance when all occupied indices share a large
        common offset (for example zone sizes 524288 and 524289). Entropies evaluate
        integer counts directly through
        :func:`mlxradiomics.numerics.count_statistics.count_entropy`.

    Raises:
        ValueError: If ``family`` is unknown, ``selected`` names a statistic that
            ``family`` does not produce, or ``"gldzm"`` is requested without
            ``voxel_count``.
    """
    spec, requested, voxels = parse_size_request(family, selected, voxel_count)
    size, small, large, low, high, entropy, variance, percentage = spec
    if requested is not None and not requested:
        return {}
    counts_int = counts.astype(mx.int64)
    # Integer totals are exact and independent of reduction order. ``sum_rows`` supports
    # float32/int32 only, so integer totals use the regular reduction.
    total = (mx.sum(counts_int, axis=(1, 2)) if total_count is None
             else total_count.astype(mx.int64))
    total_f = total.astype(mx.float32)
    safe_total_f = mx.maximum(total, 1).astype(mx.float32)
    counts_f = counts_int.astype(mx.float32)
    # ``j`` is the length-Ns index vector shared by emphasis, variance, cross terms and
    # percentage.
    j = mx.arange(1, counts.shape[2] + 1, dtype=mx.float32)[None, None, :]

    def wanted(name: str) -> bool:
        return requested is None or name in requested

    marginals: dict[int, mx.array] = {}

    def marginal(axis: int) -> mx.array:
        # Nonuniformity and variance use the same exact integer marginal. Build
        # it only for a requested consumer, retaining its original reduction axis.
        if axis not in marginals:
            marginals[axis] = mx.sum(counts_int, axis=axis)
        return marginals[axis]

    def integer_variance(marginal_counts: mx.array) -> mx.array:
        levels = mx.arange(marginal_counts.shape[1], dtype=mx.int32)[None, :]
        terms = integer_variance_terms(levels, marginal_counts, safe_total_f)
        return sum_rows(terms) / safe_total_f

    # Only requested statistics are constructed; building the others would cost host
    # time for graphs that are discarded. ``selected=None`` requests every statistic.
    need_p = True if requested is None else any(name != percentage for name in requested)
    features: dict[str, mx.array] = {}
    if need_p:
        p = counts_f / safe_total_f[:, None, None]
        i = mx.arange(1, counts.shape[1] + 1, dtype=mx.float32)[None, :, None]
        i_squared, j_squared = mx.square(i), mx.square(j)
        if wanted(small + "Emphasis"):
            features[small + "Emphasis"] = sum_rows(p / j_squared)
        if wanted(large + "Emphasis"):
            features[large + "Emphasis"] = sum_rows(p * j_squared)
        if wanted("GrayLevelNonUniformity") or wanted("GrayLevelNonUniformityNormalized"):
            pg = marginal(2).astype(mx.float32)
            squared = sum_rows(mx.square(pg))
            if wanted("GrayLevelNonUniformity"):
                features["GrayLevelNonUniformity"] = squared / total_f
            if wanted("GrayLevelNonUniformityNormalized"):
                features["GrayLevelNonUniformityNormalized"] = squared / mx.square(total_f)
        if wanted(size + "NonUniformity") or wanted(size + "NonUniformityNormalized"):
            ps = marginal(1).astype(mx.float32)
            squared = sum_rows(mx.square(ps))
            if wanted(size + "NonUniformity"):
                features[size + "NonUniformity"] = squared / total_f
            if wanted(size + "NonUniformityNormalized"):
                features[size + "NonUniformityNormalized"] = squared / mx.square(total_f)
        if wanted("GrayLevelVariance"):
            features["GrayLevelVariance"] = integer_variance(marginal(2))
        if wanted(variance):
            features[variance] = integer_variance(marginal(1))
        if wanted(entropy):
            features[entropy] = count_entropy(
                mx.reshape(counts_int, (counts.shape[0], -1)), total, mx.float32
            )
        if wanted(low + "Emphasis"):
            features[low + "Emphasis"] = sum_rows(p / i_squared)
        if wanted(high + "Emphasis"):
            features[high + "Emphasis"] = sum_rows(p * i_squared)
        if wanted(small + "LowGrayLevelEmphasis"):
            features[small + "LowGrayLevelEmphasis"] = sum_rows(p / (i_squared * j_squared))
        if wanted(small + "HighGrayLevelEmphasis"):
            features[small + "HighGrayLevelEmphasis"] = sum_rows(p * i_squared / j_squared)
        if wanted(large + "LowGrayLevelEmphasis"):
            features[large + "LowGrayLevelEmphasis"] = sum_rows(p * j_squared / i_squared)
        if wanted(large + "HighGrayLevelEmphasis"):
            features[large + "HighGrayLevelEmphasis"] = sum_rows(p * i_squared * j_squared)
        if family == "gldm" and wanted("DependenceCountEnergy"):
            features["DependenceCountEnergy"] = sum_rows(mx.square(p))
    if family == "gldm" and wanted("DependencePercentage"):
        denominator = total if voxels is None else voxels
        features["DependencePercentage"] = total_f / denominator.astype(mx.float32)
    if percentage is not None and wanted(percentage):
        if family == "gldzm":
            assert voxels is not None
            features[percentage] = total_f / voxels.astype(mx.float32)
        else:
            features[percentage] = total_f / sum_rows(counts_f * j)
    if requested is not None:
        unknown = requested.difference(features)
        if unknown:
            raise ValueError(f"unknown {family} statistics: {', '.join(sorted(unknown))}")
    return features


def _large_ngtdm_pair_sums(
    n: mx.array, s: mx.array, p: mx.array, selected: Collection[str],
    total: mx.array | None = None, *, window_size: int | None = None,
) -> dict[str, mx.array]:
    """Compute occupied-level NGTDM pair sums in O(Ng) / O(Ng log Ng) and symmetric tiles.

    Zero-count columns contribute no pairs. GPU sorting/gathering removes their
    storage while keeping the original integer gray-level indices. A voxel window
    bounds the occupied count without a host read. Larger domains use the observed
    maximum to avoid looping over empty tiles.
    Contrast and Strength reduce analytically to O(Ng) centered sums, Busyness uses
    an O(Ng log Ng) sorted exact-integer gap sum, and Complexity evaluates only the
    upper triangle of bounded Metal tiles.
    """
    present = n > 0
    occupied = sum_rows(present.astype(mx.int32))
    width = (
        window_size if window_size is not None and window_size <= 1024
        else max(1, cast(int, mx.max(occupied).item()))
    )
    original = mx.arange(n.shape[1], dtype=mx.int32)[None, :]
    order = mx.argsort(mx.where(present, original, n.shape[1]), axis=1)[:, :width]
    n = mx.take_along_axis(n, order, axis=1)
    s = mx.take_along_axis(s, order, axis=1)
    p = mx.take_along_axis(p, order, axis=1)
    levels = order.astype(mx.int32) + 1

    outputs: dict[str, mx.array] = {}
    if "Contrast" in selected:
        # sum_{i,j} p_i p_j (i - j)^2 = 2 * ((sum p_i) * sum p_i c_i^2 - (sum p_i c_i)^2)
        # with integer-centered c_i = (i - ref) - mean_offset avoiding cancellation.
        row_total = sum_rows(n.astype(mx.int32)) if total is None else total
        safe_total_f = mx.maximum(row_total, 1).astype(mx.float32)
        reference = mx.take_along_axis(levels, mx.argmax(n, axis=1)[:, None], axis=1)
        offsets = (levels - reference).astype(mx.int64)
        mean_offset = (
            mx.sum(n.astype(mx.int64) * offsets, axis=1).astype(mx.float32) / safe_total_f
        )
        centered = offsets.astype(mx.float32) - mean_offset[:, None]
        sum_p = sum_rows(p)
        first_moment = sum_rows(p * centered)
        second_moment = sum_rows(p * mx.square(centered))
        outputs["Contrast"] = 2 * (sum_p * second_moment - mx.square(first_moment))
    if "Strength" in selected:
        # sum_{i,j in occ} (p_i + p_j)(i - j)^2
        # = 2 K sum p_i (i - bar_i)^2 + 2 (sum p_i) sum (j - bar_i)^2
        occ_mask = n > 0
        reference = levels[:, :1]
        offsets = mx.where(occ_mask, (levels - reference).astype(mx.int64), 0)
        safe_occ = mx.maximum(occupied, 1).astype(mx.float32)
        occ_mean = mx.sum(offsets, axis=1).astype(mx.float32) / safe_occ
        occ_centered = mx.where(occ_mask, offsets.astype(mx.float32) - occ_mean[:, None], 0.0)
        occ_sq = mx.square(occ_centered)
        outputs["Strength"] = 2 * (
            occupied.astype(mx.float32) * sum_rows(p * occ_sq)
            + sum_rows(p) * sum_rows(occ_sq)
        )
    if "Busyness" in selected:
        # Sort exact int64 products a_m = i_m * n_{i_m}; each adjacent gap d_u = a_{(u)} - a_{(u-1)}
        # separates u occupied levels on the left from (K - u) on the right.
        if width <= 1:
            outputs["Busyness"] = mx.zeros((n.shape[0],), dtype=mx.float32)
        else:
            products = mx.where(n > 0, n.astype(mx.int64) * levels.astype(mx.int64), 0)
            sorted_products = mx.sort(products, axis=1)
            diffs = sorted_products[:, 1:] - sorted_products[:, :-1]
            occ_i64 = occupied.astype(mx.int64)[:, None]
            u = mx.arange(1, width, dtype=mx.int64)[None, :] - (width - occ_i64)
            active_gap = (u > 0) & (u < occ_i64)
            weights = mx.where(
                active_gap,
                2 * u.astype(mx.float32) * (occ_i64 - u).astype(mx.float32),
                0.0,
            )
            outputs["Busyness"] = sum_rows(weights * diffs.astype(mx.float32))
    if "Complexity" in selected:
        evaluate(n, s, p, levels)
        total_complexity = CompensatedTotal(n.shape[0])
        tile = max(1, isqrt(262144 // n.shape[0]))
        for first in range(0, width, tile):
            ni = n[:, first:first + tile, None]
            pi = p[:, first:first + tile, None]
            si = s[:, first:first + tile, None]
            i = levels[:, first:first + tile, None]
            for second in range(first, width, tile):
                nj = n[:, None, second:second + tile]
                pj = p[:, None, second:second + tile]
                sj = s[:, None, second:second + tile]
                j = levels[:, None, second:second + tile]
                pairs = (ni > 0) & (nj > 0)
                if second == first:
                    ti = mx.arange(first, min(first + tile, width), dtype=mx.int32)[:, None]
                    tj = mx.arange(second, min(second + tile, width), dtype=mx.int32)[None, :]
                    pairs = pairs & (tj > ti)[None, :, :]
                difference = mx.abs((i - j).astype(mx.float32))
                denominator = mx.where(pairs, pi + pj, 1)
                tile_sum = sum_rows(mx.where(
                    pairs, difference * (pi * si + pj * sj) / denominator, 0,
                ))
                total_complexity.add(2 * tile_sum)
                evaluate(*total_complexity.arrays())
        outputs["Complexity"] = total_complexity.value()
    return outputs


def ngtdm_statistics(
    n: mx.array, s: mx.array, selected: Collection[str] | None = None, *,
    total_count: mx.array | None = None, window_size: int | None = None,
) -> dict[str, mx.array]:
    """Compute selected NGTDM features from per-gray-level neighborhood statistics.

    ``n`` is an integer ``(batch, Ng)`` array of eligible-center occurrences, and ``s``
    contains corresponding float32 absolute neighborhood-difference sums. Optional
    ``total_count`` reuses their exact row population. A caller-selected subset avoids
    constructing unrelated pair graphs. Lattices above 1,024 levels or twice the
    number of voxels in a local window use occupied-level tiles. Below that threshold
    dense pairs fit the planner's 64 bytes per level per window voxel.

    No eligible centers gives NaN. A constant eligible region has infinite Coarseness,
    zero Contrast/Complexity, and undefined Busyness/Strength; positive-over-zero ratios
    remain infinite. Profile-specific finite degenerate conventions belong to the caller.
    """
    requested = frozenset(NGTDM if selected is None else selected)
    unknown = requested.difference(NGTDM)
    if unknown:
        raise ValueError(f"unknown NGTDM statistics: {', '.join(sorted(unknown))}")
    if not requested:
        return {}
    total = (sum_rows(n.astype(mx.int32)) if total_count is None
             else total_count.astype(mx.int32))
    p = n / mx.maximum(total[:, None], 1)
    defined = total > 0
    output: dict[str, mx.array] = {}
    # These small reductions are shared; discarded lazy values launch no GPU work.
    ps = sum_rows(p * s)
    sum_s = sum_rows(s)
    if "Coarseness" in requested:
        output["Coarseness"] = mx.where(
            defined, mx.where(ps > 0, 1 / ps, float("inf")), float("nan"),
        )
    if requested - {"Coarseness"}:
        bounded_pairs = None
        if n.shape[1] > 1024 or (window_size is not None and n.shape[1] > 2 * window_size):
            bounded_pairs = _large_ngtdm_pair_sums(
                n, s, p, requested, total=total, window_size=window_size,
            )
        levels = mx.arange(1, n.shape[1] + 1, dtype=mx.float32)[None, :]
        present = n > 0
        pi, pj = p[:, :, None], p[:, None, :]
        i, j = levels[:, :, None], levels[:, None, :]
        pairs = present[:, :, None] & present[:, None, :]
        level_difference = i - j
        squared_difference = mx.square(level_difference)
        if "Contrast" in requested:
            # int64: Ng*(Ng-1) overflows int32 from 46,342 occupied gray levels.
            ng = sum_rows(present.astype(mx.int32)).astype(mx.int64)
            pair_sum = (bounded_pairs["Contrast"] if bounded_pairs is not None
                        else sum_rows(pi * pj * squared_difference))
            contrast = pair_sum * sum_s / mx.maximum(total, 1)
            output["Contrast"] = mx.where(
                defined, mx.where(ng > 1, contrast / mx.maximum(ng * (ng - 1), 1), 0),
                float("nan"),
            )
        if "Busyness" in requested:
            # Keep level products integral until subtraction, including counts >2**24.
            if bounded_pairs is not None:
                busyness = bounded_pairs["Busyness"]
            else:
                products = n.astype(mx.int64) * mx.arange(1, n.shape[1] + 1, dtype=mx.int64)
                differences = mx.abs(products[:, :, None] - products[:, None, :])
                busyness = sum_rows(mx.where(pairs, differences, 0).astype(mx.float32))
            output["Busyness"] = mx.where(
                defined,
                mx.where(busyness > 0, sum_rows(n.astype(mx.float32) * s) / busyness,
                         mx.where(ps > 0, float("inf"), float("nan"))),
                float("nan"),
            )
        if "Complexity" in requested:
            # Excluded pairs retain a harmless denominator, avoiding an unused 0/0.
            if bounded_pairs is not None:
                complexity = bounded_pairs["Complexity"]
            else:
                denominator = mx.where(pairs, pi + pj, 1)
                si, sj = s[:, :, None], s[:, None, :]
                complexity = sum_rows(mx.where(
                    pairs, mx.abs(level_difference) * (pi * si + pj * sj) / denominator, 0,
                ))
            output["Complexity"] = mx.where(
                defined, complexity / mx.maximum(total, 1), float("nan"),
            )
        if "Strength" in requested:
            strength = (bounded_pairs["Strength"] if bounded_pairs is not None
                        else sum_rows(mx.where(pairs, (pi + pj) * squared_difference, 0)))
            output["Strength"] = mx.where(
                defined,
                mx.where(sum_s > 0, strength / sum_s,
                         mx.where(strength > 0, float("inf"), float("nan"))),
                float("nan"),
            )
    return output
