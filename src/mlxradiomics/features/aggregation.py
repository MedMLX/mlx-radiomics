"""IBSI texture aggregation: build, merge, evaluate, then average where specified.

Directional ``2d_average`` weights every nonempty slice/direction matrix equally;
a slice with more valid directions therefore contributes more matrices. Families
with one matrix per slice weight nonempty slices equally. Merging combines integer
matrices before nonlinear feature evaluation and retains percentage denominators.
"""

from collections.abc import Iterator
from dataclasses import replace
from math import prod

from mlxradiomics.config.settings import Settings
from mlxradiomics.features.cooccurrence import batched_roi_glcm
from mlxradiomics.features.distributions import ngtdm_statistics, size_statistics
from mlxradiomics.features.glcm import glcm_statistics
from mlxradiomics.features.matrices import (
    NeighborhoodPreparation,
    TextureMatrix,
    glcm_matrices,
    merge_matrices,
    neighborhood_matrix,
    prepare_neighborhood,
    prepare_zone_labels,
    run_matrices,
    zone_matrix,
)
from mlxradiomics.features.sparse_glcm import sparse_glcm_statistics
from mlxradiomics.features.sparse_size import sparse_size_statistics
from mlxradiomics.features.texture import run_statistics
from mlxradiomics.numerics.reduction import CompensatedTotal, directional_mean
from mlxradiomics.numerics.runtime import evaluate, mx


def resolved_aggregations(settings: Settings, ndim: int) -> dict[str, str]:
    """Resolve ``native`` aggregation per family and dimensionality into explicit modes."""
    choices = {
        "glcm": settings.glcm_aggregation,
        "glrlm": settings.glrlm_aggregation,
        "glszm": settings.glszm_aggregation,
        "gldzm": settings.gldzm_aggregation,
        "ngtdm": settings.ngtdm_aggregation,
        "gldm": settings.gldm_aggregation,
    }
    result: dict[str, str] = {}
    for family, mode in choices.items():
        if not any(name.startswith(f"{family}_") for name in settings.features):
            continue
        if mode == "native":
            if family in {"glcm", "glrlm"}:
                mode = (
                    "2d_average"
                    if ndim == 2
                    else "2.5d_direction_merge"
                    if settings.force2d_axis is not None
                    else "3d_average"
                )
            else:
                mode = (
                    "2d_average"
                    if ndim == 2
                    else "2.5d_merge"
                    if settings.force2d_axis is not None
                    else "3d"
                )
        result[family] = mode
    return result


def _domains(
    bins: mx.array,
    mask: mx.array,
    morphology: mx.array,
    shape: tuple[int, ...],
    settings: Settings,
    mode: str,
) -> Iterator[tuple[mx.array, mx.array, mx.array, tuple[int, ...], Settings]]:
    """Yield the spatial domains a texture family is computed over.

    3-D modes and 2-D inputs yield the whole array once. Slice-wise modes yield one
    flattened plane per index along the slice axis, with ``force2d_axis`` cleared
    so each plane is treated as a native 2-D image.
    """
    if len(shape) == 2 or mode.startswith("3d"):
        yield bins, mask, morphology, shape, settings
        return
    axis = settings.slice_axis if settings.force2d_axis is None else settings.force2d_axis
    # Identical morphology and sampling masks share the same slice view. Families
    # that do not consume morphology also use this pair-only domain preparation.
    same_mask = morphology is mask
    arrays = (bins, mask) if same_mask else (bins, mask, morphology)
    spatial = tuple(mx.reshape(array, (bins.shape[0], *shape)) for array in arrays)
    plane_shape = tuple(size for i, size in enumerate(shape) if i != axis)
    planar = replace(settings, force2d_axis=None)
    for index in range(shape[axis]):
        plane = tuple(
            mx.reshape(mx.take(array, index, axis=axis + 1), (bins.shape[0], -1))
            for array in spatial
        )
        yield plane[0], plane[1], plane[1] if same_mask else plane[2], plane_shape, planar


def _matrices(
    family: str,
    bins: mx.array,
    mask: mx.array,
    morphology: mx.array,
    shape: tuple[int, ...],
    ng: int,
    settings: Settings,
    method: str,
    fixed_columns: bool,
    neighborhood: NeighborhoodPreparation | None = None,
    labels: mx.array | None = None,
) -> Iterator[TextureMatrix]:
    """Yield the texture matrices of ``family`` for one spatial domain."""
    if family == "glcm":
        yield from glcm_matrices(bins, mask, shape, ng, settings, method)
    elif family == "glrlm":
        yield from run_matrices(bins, mask, shape, ng, settings)
    elif family in {"gldm", "ngtdm"}:
        yield neighborhood_matrix(
            bins, mask, shape, ng, settings, family,
            prepared=neighborhood,
        )
    else:
        yield zone_matrix(
            bins, mask, shape, ng, settings, morphology if family == "gldzm" else None,
            fixed_columns=fixed_columns,
            labels=labels,
        )


def _groups(
    family: str,
    bins: mx.array,
    mask: mx.array,
    morphology: mx.array,
    shape: tuple[int, ...],
    ng: int,
    settings: Settings,
    mode: str,
    method: str,
    fixed_columns: bool,
    neighborhood: NeighborhoodPreparation | None = None,
    labels: mx.array | None = None,
) -> Iterator[TextureMatrix]:
    """Yield the matrices of ``family`` grouped as ``mode`` aggregates them.

    Merging modes sum matrices across directions and/or slices before features are
    computed; averaging modes yield each direction or slice separately.
    """
    merged: TextureMatrix | None = None
    by_direction: list[TextureMatrix] = []
    for b, m, morph, domain_shape, effective in _domains(
        bins,
        mask,
        morphology if family == "gldzm" else mask,
        shape,
        settings,
        mode,
    ):
        slice_merged: TextureMatrix | None = None
        for direction, matrix in enumerate(
            _matrices(
                family,
                b,
                m,
                morph,
                domain_shape,
                ng,
                effective,
                method,
                fixed_columns,
                neighborhood,
                labels,
            )
        ):
            if mode in {"2d_average", "3d_average", "3d"}:
                yield matrix
            elif mode == "2d_slice_merge":
                slice_merged = (
                    matrix if slice_merged is None else merge_matrices([slice_merged, matrix])
                )
            elif mode == "2.5d_direction_merge":
                if direction == len(by_direction):
                    by_direction.append(matrix)
                else:
                    by_direction[direction] = merge_matrices([by_direction[direction], matrix])
            else:
                merged = matrix if merged is None else merge_matrices([merged, matrix])
        if slice_merged is not None:
            yield slice_merged
    if merged is not None:
        yield merged
    yield from by_direction


# Bytes of dense GLCM statistic intermediates per count cell, about 32 MiB for one
# 512-level matrix (see ``sparse_glcm.use_sparse_glcm``). GLRLM batches use the same
# allowance, which exceeds its run-length statistic intermediates.
_STATISTIC_CELL_SCRATCH = 128


def _run_statistics(
    counts: mx.array, voxels: mx.array, names: tuple[str, ...],
) -> tuple[dict[str, mx.array], mx.array]:
    """Return dense GLRLM statistics and the rows that contain runs."""
    count = mx.sum(counts.astype(mx.int64), axis=tuple(range(1, counts.ndim)))
    features = size_statistics(counts, "glrlm", names, voxel_count=voxels, total_count=count)
    return features, count > 0


def _single_row_means(
    family: str,
    names: tuple[str, ...],
    columns: list[mx.array],
    active_rows: list[mx.array],
    mcc_rows: list[mx.array],
) -> dict[str, mx.array]:
    """Average one row's per-matrix features over its matrices, as CompensatedTotal does.

    ``columns`` holds one ``(features, 1)`` column per matrix in aggregation order.
    Ordinary features average the active matrices; MCC averages those where it is also
    defined. ``directional_mean`` repeats the running two-sum additions, the final
    non-finite rule and the division by the active count, so values are unchanged.
    """
    if not columns:
        return {f"{family}_{name}": mx.full((1,), float("nan")) for name in names}
    values = mx.concatenate(columns, axis=1)
    active = mx.concatenate(active_rows)
    means = directional_mean(values, active, compensated=True)
    output = {f"{family}_{name}": means[index : index + 1] for index, name in enumerate(names)}
    if "MCC" in names:
        index = names.index("MCC")
        output[f"{family}_MCC"] = directional_mean(
            values[index : index + 1], mx.concatenate(mcc_rows), compensated=True,
        )
    return output


def _batched_results(
    family: str,
    matrices: Iterator[TextureMatrix],
    ng: int,
    names: tuple[str, ...],
    settings: Settings,
    check_count: bool,
) -> Iterator[tuple[TextureMatrix, dict[str, mx.array], mx.array, bool]]:
    """Compute GLCM or GLRLM statistics for consecutive dense matrices in shared batches.

    Consecutive dense matrices of one shape are stacked while their estimated statistic
    intermediates, ``_STATISTIC_CELL_SCRATCH`` bytes per count cell, fit
    ``scratch_mib``; a single matrix always runs. One batch pays the kernel dispatches
    of one direction. Every value equals a separate call's: the statistics reduce each
    row on its own, and GLCM MCC forms each direction's Gram matrices in a separate
    product. Each matrix's counts are evaluated as they arrive, so a batch holds count
    matrices rather than the ROI-window arrays that produced them. Sparse matrices run
    alone. Results are yielded per matrix in input order with a flag on the last
    matrix of each batch, after which the caller evaluates its totals.
    """
    budget = settings.scratch_mib * 1024**2
    pending: list[TextureMatrix] = []

    def statistics(
        counts: mx.array, voxels: mx.array, group: int | None,
    ) -> tuple[dict[str, mx.array], mx.array]:
        if family == "glcm":
            return glcm_statistics(counts, mx.float32, names, group=group)
        return _run_statistics(counts, voxels, names)

    def flush() -> Iterator[tuple[TextureMatrix, dict[str, mx.array], mx.array, bool]]:
        batch = list(pending)
        pending.clear()
        if len(batch) == 1:
            values, active = statistics(batch[0].counts, batch[0].voxels, None)
            yield batch[0], values, active, True
            return
        rows = batch[0].counts.shape[0]
        values, active = statistics(
            mx.concatenate([matrix.counts for matrix in batch]),
            mx.concatenate([matrix.voxels for matrix in batch]),
            rows,
        )
        for index, matrix in enumerate(batch):
            part = slice(index * rows, (index + 1) * rows)
            yield (
                matrix, {name: value[part] for name, value in values.items()}, active[part],
                index == len(batch) - 1,
            )

    for matrix in matrices:
        if check_count:
            count = mx.sum(
                matrix.counts.astype(mx.int64), axis=tuple(range(1, matrix.counts.ndim)),
            )
            if bool(mx.any(count >= 2**31).item()):
                raise ValueError("merged GLCM count must be below 2**31")
        if matrix.cell_keys is not None:
            if pending:
                yield from flush()
            if family == "glcm":
                values, active = sparse_glcm_statistics(
                    matrix.cell_keys, matrix.counts, ng, names, settings.scratch_mib,
                )
            else:
                assert matrix.column_count is not None
                count = mx.sum(
                    matrix.counts.astype(mx.int64), axis=tuple(range(1, matrix.counts.ndim)),
                )
                values = sparse_size_statistics(
                    matrix.cell_keys, matrix.counts, matrix.column_count, family, names,
                    voxel_count=matrix.voxels, total_count=count, coalesced=True,
                )
                active = count > 0
            yield matrix, values, active, True
            continue
        scratch = _STATISTIC_CELL_SCRATCH * matrix.counts.size
        if pending and (
            pending[0].counts.shape != matrix.counts.shape
            or pending[0].counts.dtype != matrix.counts.dtype
            or (len(pending) + 1) * scratch > budget
        ):
            yield from flush()
        if not matrix.resident:
            # Counting reads ROI-window arrays; evaluating here releases them.
            evaluate(matrix.counts, matrix.voxels)
        pending.append(matrix)
    if pending:
        yield from flush()


def _glcm_count_check_needed(shape: tuple[int, ...], settings: Settings, mode: str) -> bool:
    """Whether geometry alone fails to prove the merged GLCM population below 2**31.

    Each direction contributes at most one pair per voxel, doubled by symmetry. Averaged
    matrices and direction-wise slice merges contain at most the full image population.
    Other modes can merge directions: the complete radius cube, including unused shells
    and out-of-grid offsets, conservatively bounds their number without reading counts.
    Requests outside this proof check each matrix's count on the device.
    """
    directions_bound = 1
    if mode not in {"2d_average", "3d_average", "2.5d_direction_merge"}:
        radius = max(settings.distances)
        directions_bound = ((2 * radius + 1) ** len(shape) - 1) // 2
    symmetry = 2 if settings.symmetrical_glcm else 1
    return prod(shape) * directions_bound * symmetry >= 2**31


def aggregated_texture_statistics(
    bins: mx.array,
    mask: mx.array,
    shape: tuple[int, ...],
    ng: int,
    settings: Settings,
    *,
    morphology: mx.array | None = None,
    histogram_method: str = "mlx",
    fixed_columns: bool = False,
) -> dict[str, mx.array]:
    """Evaluate selected texture families under their effective aggregation settings.

    GLCM totals must remain below 2**31 even after merging. Thus integer contingency
    products remain below 2**62 in the dependence formulas. Large merged requests fail
    explicitly rather than overflow the proof used by the native information routines.
    ``fixed_columns`` gives zone matrices a batch-independent size axis (voxel mode).
    """
    output: dict[str, mx.array] = {}
    morphological = mask if morphology is None else morphology
    aggregations = resolved_aggregations(settings, len(shape))

    def shared_domain(first: str, second: str) -> bool:
        mode = aggregations.get(first)
        return (
            mode is not None and mode == aggregations.get(second)
            and (len(shape) == 2 or mode.startswith("3d"))
        )

    share_neighborhood = shared_domain("gldm", "ngtdm")
    share_zones = shared_domain("glszm", "gldzm")
    shared_neighborhood: NeighborhoodPreparation | None = None
    shared_labels: mx.array | None = None
    neighborhood_users = zone_users = 0
    for family, mode in aggregations.items():
        whole_roi_average = (
            not fixed_columns and bins.shape[0] == 1
            and (mode == "3d_average" or (len(shape) == 2 and mode == "2d_average"))
        )
        check_glcm_count = family == "glcm" and _glcm_count_check_needed(shape, settings, mode)
        if family == "glcm" and whole_roi_average and not check_glcm_count:
            # Whole-volume directional averaging shares the native ROI counters.
            batched = batched_roi_glcm(
                mx.reshape(bins, shape), mx.reshape(mask, shape), ng, settings, mx.float32,
                compensated_mcc=True,
            )
            if batched is not None:
                output.update(batched)
                continue
        if family == "glrlm" and whole_roi_average:
            output.update(run_statistics(
                bins, mask, shape, ng, settings, batch_directions=True, compensated=True,
            ))
            continue
        neighborhood = None
        labels = None
        # A single-domain preparation is consumed by both matching families and
        # then released. Multi-slice aggregations keep their independent walks;
        # retaining every slice's arrays would grow storage with the slice count.
        if share_neighborhood and family in {"gldm", "ngtdm"}:
            if shared_neighborhood is None:
                shared_neighborhood = prepare_neighborhood(bins, mask, shape, settings)
            neighborhood = shared_neighborhood
        if share_zones and family in {"glszm", "gldzm"}:
            if shared_labels is None:
                shared_labels = prepare_zone_labels(bins, mask, shape, settings)
            labels = shared_labels
        names: tuple[str, ...] = tuple(
            name.removeprefix(f"{family}_")
            for name in settings.features
            if name.startswith(f"{family}_")
        )
        # Signed features (ClusterShade, Correlation) cancel across matrices; a plain
        # running sum would make the average depend on slice and direction order.
        # A whole-volume zone or neighborhood produces just one matrix. Its
        # statistic needs the empty-row rule but no directional sum or divisor.
        single = mode == "3d" and family in {"glszm", "gldzm", "gldm", "ngtdm"}
        totals: dict[str, CompensatedTotal] = (
            {} if single else {name: CompensatedTotal(bins.shape[0]) for name in names}
        )
        ordinary = tuple(name for name in names if name != "MCC")
        denominators = (
            {"ordinary": mx.zeros((bins.shape[0],), dtype=mx.int32)} if ordinary else {}
        )
        if "MCC" in names:
            denominators["MCC"] = mx.zeros((bins.shape[0],), dtype=mx.int32)
        matrices = _groups(
            family, bins, mask, morphological, shape, ng, settings, mode, histogram_method,
            fixed_columns, neighborhood, labels,
        )
        stream: Iterator[tuple[TextureMatrix, dict[str, mx.array] | None, mx.array | None, bool]]
        if family in {"glcm", "glrlm"}:
            stream = _batched_results(family, matrices, ng, names, settings, check_glcm_count)
        else:
            stream = ((matrix, None, None, True) for matrix in matrices)
        # A single spatial row averages its matrices in one directional_mean dispatch
        # instead of a scalar graph per matrix and feature.
        single_row = bins.shape[0] == 1
        columns: list[mx.array] = []
        active_rows: list[mx.array] = []
        mcc_rows: list[mx.array] = []
        pending_columns = 0
        for matrix, batch_features, batch_active, batch_end in stream:
            if batch_features is not None:
                assert batch_active is not None
                features, active = batch_features, batch_active
            elif family == "ngtdm":
                assert matrix.differences is not None
                features = ngtdm_statistics(
                    matrix.counts, matrix.differences, names, total_count=matrix.voxels,
                    window_size=bins.shape[1] if fixed_columns else None,
                )
                active = matrix.voxels > 0
                if settings.ngtdm_singular_cases == "ibsi-caps":
                    # IBSI QCDE/NQ30/1X9X specify these finite degenerate conventions.
                    if "Coarseness" in names:
                        features["Coarseness"] = mx.minimum(features["Coarseness"], 1e6)
                    if "Busyness" in names:
                        present = mx.sum((matrix.counts > 0).astype(mx.int32), axis=1)
                        features["Busyness"] = mx.where(present == 1, 0, features["Busyness"])
                    if "Strength" in names:
                        features["Strength"] = mx.where(
                            mx.sum(matrix.differences, axis=1) == 0, 0, features["Strength"],
                        )
            else:
                count = mx.sum(
                    matrix.counts.astype(mx.int64), axis=tuple(range(1, matrix.counts.ndim)),
                )
                if matrix.cell_keys is None:
                    features = size_statistics(
                        matrix.counts, family, names, voxel_count=matrix.voxels, total_count=count,
                    )
                else:
                    assert matrix.column_count is not None
                    features = sparse_size_statistics(
                        matrix.cell_keys, matrix.counts, matrix.column_count, family, names,
                        voxel_count=matrix.voxels, total_count=count, coalesced=True,
                    )
                active = count > 0
            if single:
                result = {f"{family}_{name}": mx.where(active, 0.0 + features[name], float("nan"))
                          for name in names}
                evaluate(*result.values())
                output.update(result)
                continue
            mcc_defined = active
            if "MCC" in names:
                mcc_defined = active & ~mx.isnan(features["MCC"])
            if single_row:
                # One matrix's feature column; directional_mean adds the columns in
                # matrix order with CompensatedTotal's operations.
                columns.append(mx.stack([features[name] for name in names]))
                active_rows.append(active)
                mcc_rows.append(mcc_defined)
                if batch_end:
                    evaluate(*columns[pending_columns:], *active_rows[pending_columns:],
                             *mcc_rows[pending_columns:])
                    pending_columns = len(columns)
                continue
            if ordinary:
                denominators["ordinary"] = denominators["ordinary"] + active.astype(mx.int32)
            if "MCC" in names:
                denominators["MCC"] = denominators["MCC"] + mcc_defined.astype(mx.int32)
            for name in names:
                # Ordinary NaN values still count an active matrix. Only
                # MCC excludes matrices whose second eigenvalue is undefined.
                defined = mcc_defined if name == "MCC" else active
                totals[name].add(mx.where(defined, features[name], 0))
            if batch_end:
                evaluate(*(a for t in totals.values() for a in t.arrays()), *denominators.values())
        if single_row and not single:
            output.update(_single_row_means(family, names, columns, active_rows, mcc_rows))
        else:
            for name, total in totals.items():
                denominator = denominators["MCC" if name == "MCC" else "ordinary"]
                output[f"{family}_{name}"] = mx.where(
                    denominator > 0, total.value() / denominator, float("nan"),
                )
        if neighborhood is not None:
            neighborhood_users += 1
            if neighborhood_users == 2:
                shared_neighborhood = None
        if labels is not None:
            zone_users += 1
            if zone_users == 2:
                shared_labels = None
    return output
