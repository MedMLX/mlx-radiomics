"""Co-occurrence features from occupied cells, retaining original gray indices.

Native Metal sorting and integer scatter addition build coordinate-form counts.
Storage scales with observed voxel pairs and one-dimensional gray marginals,
rather than the square of the discretization range. Shape reads transfer only
integer sizes; all counting and feature arithmetic remain on the GPU.
"""

from typing import cast

from mlxradiomics.features.glcm import (
    cluster_shade,
    glcm_common_features,
    mutual_information_bits,
)
from mlxradiomics.numerics.count_statistics import count_entropy
from mlxradiomics.numerics.eigen import maximal_correlation
from mlxradiomics.numerics.protocols import IndexedAddition
from mlxradiomics.numerics.reduction import compensated_sum_rows, sum_rows
from mlxradiomics.numerics.runtime import mx
from mlxradiomics.numerics.sparse_counts import coalesce


def use_sparse_glcm(ng: int) -> bool:
    """Choose storage from the lattice, independently of batching and scratch settings.

    At most 512 levels keep the dense intermediates near 32 MiB per matrix.
    Larger lattices use occupied cells; this changes storage, not admissibility.
    """
    return ng > 512


def _marginal(indices: mx.array, counts: mx.array, size: int) -> mx.array:
    storage = mx.zeros((size,), dtype=mx.int32)
    return cast(IndexedAddition, storage.at[indices.astype(mx.int32)]).add(counts)


def _row_statistics(
    keys: mx.array,
    counts: mx.array,
    ng: int,
    features: tuple[str, ...],
    scratch_mib: int,
) -> dict[str, mx.array]:
    exact = counts.astype(mx.int64)
    total = mx.sum(exact)
    safe_total = mx.maximum(total, 1)
    n = safe_total.astype(mx.float32)
    i, j = keys // ng + 1, keys % ng + 1
    rows = _marginal(i - 1, counts, ng)
    columns = _marginal(j - 1, counts, ng)
    differences = _marginal(mx.abs(i - j), counts, ng)
    sums = _marginal(i + j - 2, counts, 2 * ng - 1)
    p = (counts.astype(mx.float32) / n)[None, :]
    sx, sy = mx.sum(exact * i), mx.sum(exact * j)
    dx = ((i * safe_total - sx).astype(mx.float32) / n)[None, :]
    dy = ((j * safe_total - sy).astype(mx.float32) / n)[None, :]
    cluster = (((i + j) * safe_total - sx - sy).astype(mx.float32) / n)[None, :]
    delta_integer = mx.abs(i - j)
    delta = delta_integer.astype(mx.float32)[None, :]

    def entropy(values: mx.array) -> mx.array:
        return count_entropy(values[None, :], total[None], mx.float32)

    vx, vy = sum_rows(p * mx.square(dx)), sum_rows(p * mx.square(dy))
    hx, hy = entropy(rows), entropy(columns)
    row_cells = rows[(i - 1).astype(mx.int32)].astype(mx.int64)[None, :]
    col_cells = columns[(j - 1).astype(mx.int32)].astype(mx.int64)[None, :]
    support = (counts > 0)[None, :]
    # Near independence, all cells in the product support must be occupied;
    # missing cells have ratio=-1 and therefore cannot use the Taylor series.
    full_support = mx.sum((counts > 0).astype(mx.int64)) == (
        mx.sum((rows > 0).astype(mx.int64)) * mx.sum((columns > 0).astype(mx.int64))
    )
    information = mutual_information_bits(
        exact[None, :],
        total[None],
        row_cells,
        col_cells,
        support,
        support,
        full_support,
        mx.float32,
        direct_sum=compensated_sum_rows,
    )
    singleton = (
        (mx.sum((rows > 0).astype(mx.int32)) == 1)
        | (mx.sum((columns > 0).astype(mx.int32)) == 1)
    )[None]
    common = glcm_common_features(
        p,
        i.astype(mx.float32)[None, :],
        j.astype(mx.float32)[None, :],
        delta,
        dx,
        dy,
        cluster,
        ng,
        vx,
        vy,
        singleton,
        information,
        hx,
        hy,
    )
    centered_difference = (
        (delta_integer * safe_total - mx.sum(exact * delta_integer)).astype(mx.float32) / n
    )[None, :]
    all_values = {
        **{name: value[0] for name, value in common.items()},
        "ClusterShade": cluster_shade(sums.astype(mx.int64)[None, :], total[None], mx.float32)[0],
        "DifferenceEntropy": entropy(differences)[0],
        # An eager float32 ``**`` lowers to Metal ``pow``, which is not correctly rounded
        # on every Apple GPU (0.5**2 gives 0.24999997 on M1); squaring by multiplication
        # keeps an exact centered offset's square exact.
        "DifferenceVariance": sum_rows(p * mx.square(centered_difference))[0],
        "JointAverage": sx.astype(mx.float32) / n,
        "JointEntropy": entropy(counts)[0],
        "MaximumProbability": mx.max(p),
        "SumEntropy": entropy(sums)[0],
    }
    all_values["SumVariance"] = all_values["ClusterTendency"]
    if "MCC" in features:
        occupied, _ = coalesce(
            mx.concatenate([mx.where(counts > 0, i, -1), mx.where(counts > 0, j, -1)])
        )
        size = occupied.size
        if size * size * 128 > scratch_mib * 1024**2:
            raise ValueError("MCC occupied-state eigensystem exceeds scratch_mib")
        r = mx.where(counts > 0, mx.searchsorted(occupied, i), 0).astype(mx.int32)
        c = mx.where(counts > 0, mx.searchsorted(occupied, j), 0).astype(mx.int32)
        compact = mx.reshape(_marginal(r * size + c, counts, size * size), (1, size, size))
        all_values["MCC"] = maximal_correlation(compact)[0]
    return {name: all_values[name] for name in features}


def sparse_glcm_statistics(
    keys: mx.array,
    counts: mx.array,
    ng: int,
    features: tuple[str, ...],
    scratch_mib: int,
) -> tuple[dict[str, mx.array], mx.array]:
    """Evaluate occupied-cell rows with full-lattice normalization."""
    rows = [
        _row_statistics(k, c, ng, features, scratch_mib) for k, c in zip(keys, counts, strict=True)
    ]
    return (
        {name: mx.stack([row[name] for row in rows]) for name in features},
        mx.sum(counts.astype(mx.int64), axis=1) > 0,
    )
