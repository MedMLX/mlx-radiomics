"""Voxel scheduling and evaluated feature batches."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import product
from math import prod
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from mlxradiomics.config.settings import Settings
from mlxradiomics.contracts.types import (
    FeatureValidity,
    MapDtype,
    VoxelArray,
    VoxelMemory,
    VoxelSink,
)
from mlxradiomics.contracts.validity import accumulate_validity
from mlxradiomics.features.aggregation import aggregated_texture_statistics, resolved_aggregations
from mlxradiomics.features.cooccurrence import aggregate_glcm, pair_slices
from mlxradiomics.features.first_order import (
    first_order,
    first_order_from_counts,
    first_order_histogram,
    first_order_inputs,
)
from mlxradiomics.features.first_order_source import FirstOrderAdmission, prepare_first_order_source
from mlxradiomics.features.intensity_histogram import histogram_statistics
from mlxradiomics.features.ivh import IVHLattice, ivh_statistics
from mlxradiomics.features.selection import explicit_texture
from mlxradiomics.features.sparse_glcm import use_sparse_glcm
from mlxradiomics.features.texture import texture_statistics
from mlxradiomics.imaging.preprocessing import (
    Prepared,
    directions,
)
from mlxradiomics.numerics.runtime import (
    array_from_bool,
    evaluate,
    mx,
)
from mlxradiomics.voxel.gather import NeighborhoodIndex, NeighborhoodPlan
from mlxradiomics.voxel.glcm import (
    PAIR_TABLE_WINDOW,
    local_glcm,
    pair_means_eligible,
    pair_means_only,
)
from mlxradiomics.voxel.glcm import eligible as fused_glcm_eligible
from mlxradiomics.voxel.texture import eligible as fused_texture_eligible
from mlxradiomics.voxel.texture import local_texture

_OTHER_TEXTURE_PREFIXES = ("gldm_", "ngtdm_", "glrlm_", "glszm_", "gldzm_")


class _FirstOrderResidents(NamedTuple):
    """Optional source-precision buffers retained across voxel batches."""

    residual: mx.array | None
    source_bits: mx.array | None
    representation_error: mx.array | None


class _VoxelResidents(NamedTuple):
    """Flattened device inputs shared by all voxel batches."""

    image: mx.array | None
    sampling_mask: mx.array
    bins: mx.array | None


class _TextureOffsets(NamedTuple):
    """Run directions and zone/dependence neighborhoods for fused texture kernels."""

    runs: tuple[tuple[int, ...], ...]
    zones: tuple[tuple[int, ...], ...]
    dependence: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class _VoxelPlan:
    """Feature paths, neighborhood topology and scratch-bounded delivery schedule."""

    centers: NDArray[np.int32]
    first_names: tuple[str, ...]
    glcm_names: tuple[str, ...]
    has_source_first: bool
    rolling_histogram: bool
    has_intensity_histogram: bool
    explicit_texture: bool
    explicit_settings: Settings | None
    native_texture_settings: Settings | None
    kernel_axes: tuple[range, ...]
    local_shape: tuple[int, ...]
    pair_offsets: tuple[tuple[int, ...], ...]
    texture_offsets: _TextureOffsets
    fused_glcm: bool
    fused_texture: tuple[str, ...]
    cache_indexes: bool
    memory: VoxelMemory


def _local_pair_indexes(
    shape: tuple[int, ...],
    offsets: tuple[tuple[int, ...], ...],
) -> Iterator[tuple[mx.array, mx.array]]:
    """Yield flat voxel indexes ``(left, right)`` of all pairs inside one local neighborhood."""
    indexes = np.arange(prod(shape), dtype=np.int32).reshape(shape)
    for delta in offsets:
        left, right = pair_slices(shape, delta)
        yield mx.array(indexes[left].reshape(-1)), mx.array(indexes[right].reshape(-1))


def _local_pairs(
    bins: mx.array,
    mask: mx.array,
    indexes: Iterable[tuple[mx.array, mx.array]],
) -> Iterator[tuple[mx.array, mx.array, mx.array]]:
    """Yield left levels, right levels and joint validity for each index pair."""
    for left, right in indexes:
        yield bins[:, left], bins[:, right], mask[:, left] & mask[:, right]


def _voxel_first(
    values: mx.array,
    bins: mx.array | None,
    valid: mx.array,
    data: Prepared,
    settings: Settings,
    volume: float,
    source_resident: _FirstOrderResidents,
    index: NeighborhoodIndex,
    admission: FirstOrderAdmission,
) -> dict[str, mx.array]:
    """Compute the requested first-order features for one voxel batch, keyed ``firstorder_*``."""
    first = first_order(
        values,
        valid,
        bins,
        data.gray_levels,
        shift=settings.voxel_array_shift,
        voxel_volume=volume,
        residual=(
            None if source_resident.residual is None else index.gather(source_resident.residual)
        ),
        source_bits=(
            None if source_resident.source_bits is None
            else index.gather(source_resident.source_bits)
        ),
        representation_error=(
            None if source_resident.representation_error is None
            else index.gather(source_resident.representation_error)
        ),
        selected=tuple(
            name.removeprefix("firstorder_")
            for name in settings.features
            if name.startswith("firstorder_")
        ),
        kurtosis=settings.kurtosis,
        zero_variance_moments=settings.zero_variance_moments,
        source=admission,
    )
    return {f"firstorder_{k}": v for k, v in first.items()}


def _voxel_schedule(
    *,
    rows: int,
    per_center: int,
    first_per_center: int,
    first_features: int,
    budget: int,
    retained_bytes: int,
) -> VoxelMemory:
    """Group first-order work within the scratch budget.

    First-order groups span whole delivery batches, so a sink still receives every
    requested feature for each center exactly once. Their working set is capped at
    8 MiB (including retained topology). Completed float32 feature vectors are cached
    until delivery; the texture batch budget reserves those vectors explicitly.
    Small selections and budgets that cannot benefit keep the shared schedule.
    """
    batch = max(1, (budget - retained_bytes) // per_center)
    memory: VoxelMemory = {
        "batch_size": batch,
        "scratch_estimate_bytes": batch * per_center + retained_bytes,
    }
    if not first_features or rows <= batch:
        return memory
    first_budget = min(8 * 1024**2, budget) - retained_bytes
    # Reserve vectors from the existing batch's spare budget. Shrinking an expensive
    # texture batch to make room can add more texture work than the grouping saves.
    cache_groups = (budget - retained_bytes - batch * per_center) // (batch * first_features * 4)
    groups = min(
        first_budget // first_per_center // batch,
        (rows + batch - 1) // batch,
        cache_groups,
    )
    if groups < 2:
        return memory
    # A group caches one float32 value per first-order feature and center.
    first_batch = groups * batch
    cache_bytes = first_batch * first_features * 4
    first_scratch = first_batch * first_per_center + retained_bytes
    return {
        "batch_size": batch,
        "scratch_estimate_bytes": max(
            batch * per_center + retained_bytes + cache_bytes,
            first_scratch,
        ),
        "first_order_batch_size": first_batch,
        "first_order_scratch_estimate_bytes": first_scratch,
        "first_order_cache_bytes": cache_bytes,
    }


def _voxel_first_group(
    resident: _VoxelResidents,
    source_resident: _FirstOrderResidents | None,
    centers: NDArray[np.int32],
    offsets: mx.array,
    data: Prepared,
    settings: Settings,
    volume: float,
    plan: NeighborhoodPlan,
    admission: FirstOrderAdmission | None,
) -> dict[str, NDArray[np.float32]]:
    """Evaluate one bounded first-order group; retain only its result vectors."""
    index = plan.index(mx.array(centers, dtype=mx.int32), offsets)
    bins = index.gather(resident.bins) if resident.bins is not None else None
    valid = index.valid(resident.sampling_mask)
    if source_resident is None:
        assert bins is not None
        first = first_order_histogram(
            bins,
            valid,
            data.gray_levels,
            dtype=mx.float32,
            selected=tuple(
                name.removeprefix("firstorder_")
                for name in settings.features
                if name.startswith("firstorder_")
            ),
        )
        selected = {f"firstorder_{name}": value for name, value in first.items()}
    else:
        assert resident.image is not None and admission is not None
        selected = _voxel_first(
            index.gather(resident.image),
            bins,
            valid,
            data,
            settings,
            volume,
            source_resident,
            index,
            admission,
        )
    evaluate(*selected.values())
    return {name: np.asarray(value, dtype=np.float32) for name, value in selected.items()}


def _roi_centers(roi: NDArray[np.bool_]) -> NDArray[np.int32]:
    """Return ROI voxel coordinates ``(N, ndim)`` as ``np.argwhere`` orders them.

    ``np.argwhere`` over a whole CT grid spends about 0.1 s scanning background. The
    ROI's bounding box, found from axis projections, holds every ROI voxel, and
    translating its row-major coordinates preserves their order, so this returns the
    same int32 array from a scan of the box only.
    """
    lower: list[int] = []
    box = roi
    for axis in range(roi.ndim):
        occupied = np.flatnonzero(
            np.any(box, axis=tuple(other for other in range(roi.ndim) if other != axis))
        )
        if not occupied.size:
            return np.argwhere(roi).astype(np.int32)
        lower.append(int(occupied[0]))
        box = box[(slice(None),) * axis + (slice(lower[-1], int(occupied[-1]) + 1),)]
    centers = np.argwhere(box).astype(np.int32)
    centers += np.asarray(lower, dtype=np.int32)
    return centers


def _sparse_glcm_bytes(
    ng: int,
    names: tuple[str, ...],
    kernel_size: int,
    pairs: int,
) -> int:
    """Bound occupied-cell work and the selected features' full-lattice arrays.

    Coordinate sorting, exact counts and cell-wise feature expressions scale with
    observed pairs. Only marginal consumers retain arrays spanning ``Ng``; lazy
    unselected MI/entropy/ClusterShade expressions are never evaluated. ClusterShade
    reserves its sum distribution and integer-limb intermediates separately. MCC
    instead needs an occupied-state eigensystem, bounded by local voxel population.
    """
    selected = set(names)
    per_level = 0
    if selected & {"Imc1", "Imc2"}:
        per_level += 256  # Row/column counts, entropy terms and reduction workspace.
    if selected & {"Correlation"}:
        per_level += 32  # Integer row/column populations classify singleton marginals.
    if selected & {"DifferenceEntropy", "DifferenceVariance"}:
        per_level += 64
    if "SumEntropy" in selected:
        per_level += 128  # The sum axis has 2*Ng-1 entries.
    if "ClusterShade" in selected:
        per_level += 1024  # Sum-axis limbs, products and carries before reduction.
    cells = max(pairs, 1)
    working = cells * 256 + ng * per_level
    if "MCC" in selected:
        working += min(kernel_size, ng) ** 2 * 128
    return working


def _explicit_families(settings: Settings, ndim: int) -> frozenset[str]:
    """Selected texture families whose conventions the fused and native kernels lack.

    GLCM, GLRLM and GLSZM read none of the neighborhood or NGTDM conventions, so under
    native aggregation their native routes evaluate the same definition as the explicit
    pipeline. Only a non-native aggregation of the family itself, which merges matrices
    before the features, needs the explicit pipeline. GLDM and NGTDM also depend on the
    neighborhood support, NGTDM on its singular cases, and GLDZM has no native route.
    GLSZM can share GLDZM's zone labels when their spatial domains match.
    """
    modes = resolved_aggregations(settings, ndim)
    families: set[str] = set()
    for family in modes:
        if (
            getattr(settings, f"{family}_aggregation") != "native"
            or family == "gldzm"
            or (family in {"gldm", "ngtdm"} and settings.neighborhood_support == "closed-radius")
            or (family == "ngtdm" and settings.ngtdm_singular_cases == "ibsi-caps")
        ):
            families.add(family)
    zone_mode = modes.get("glszm")
    if zone_mode is not None and zone_mode == modes.get("gldzm") and (
        ndim == 2 or zone_mode == "3d"
    ):
        families.add("glszm")
    return frozenset(families)


def _plan_voxels(data: Prepared, settings: Settings) -> _VoxelPlan:
    """Choose feature paths and batch sizes before allocating device residents."""
    shape = data.image.shape
    first_names = tuple(
        name.removeprefix("firstorder_")
        for name in settings.features
        if name.startswith("firstorder_")
    )
    first_features = len(first_names)
    has_source_first = any(name not in {"Entropy", "Uniformity"} for name in first_names)
    has_intensity_histogram = any(
        name.startswith("intensityhistogram_") for name in settings.features
    )
    explicit = explicit_texture(settings)
    explicit_families = _explicit_families(settings, len(shape))
    explicit_names = tuple(
        name for name in settings.features
        if name.partition("_")[0] in explicit_families
        or (explicit and settings.force2d_axis is not None
            and name.startswith(("glcm_", *_OTHER_TEXTURE_PREFIXES)))
    )
    explicit_settings = replace(settings, features=explicit_names) if explicit_names else None
    native_texture_names = tuple(
        name for name in settings.features
        if name.startswith(_OTHER_TEXTURE_PREFIXES) and name not in explicit_names
    )
    explicit_glcm = any(name.startswith("glcm_") for name in explicit_names)
    glcm_names = tuple(
        name.removeprefix("glcm_")
        for name in settings.features
        if name.startswith("glcm_") and not explicit_glcm
    )
    has_glcm = any(name.startswith("glcm_") for name in settings.features)
    r = settings.kernel_radius
    axes = tuple(
        range(1) if settings.force2d_axis == i else range(-r, r + 1) for i in range(len(shape))
    )
    kernel_size = prod(map(len, axes))
    local_shape = tuple(map(len, axes))
    all_pair_offsets = directions(local_shape, settings) if has_glcm else ()
    only_pair_means = pair_means_only(glcm_names)
    pair_offsets = all_pair_offsets if not explicit_glcm else ()
    pair_counts = tuple(
        prod(s - abs(v) for s, v in zip(local_shape, delta, strict=True)) for delta in pair_offsets
    )
    # Native GLCM maps of small neighborhoods use one fused pass per center and
    # direction, without dense Ng x Ng matrices (see local_glcm).
    eligible_glcm = pair_means_eligible if only_pair_means else fused_glcm_eligible
    fused_glcm = bool(pair_offsets) and eligible_glcm(
        kernel_size,
        pair_counts,
        data.gray_levels,
        settings.symmetrical_glcm,
    )
    # Conservative working-set estimate, excluding resident input and final output arrays.
    if has_glcm and not fused_glcm:
        glcm_selected = tuple(
            name.removeprefix("glcm_") for name in settings.features if name.startswith("glcm_")
        )
        if use_sparse_glcm(data.gray_levels):
            # Explicit aggregation can retain and merge directions/slices. Their
            # combined pair population bounds sparse storage even when their gray
            # ranges contain large gaps. Native averaging releases each direction.
            populations = tuple(
                prod(s - abs(v) for s, v in zip(local_shape, delta, strict=True))
                for delta in all_pair_offsets
            )
            population = sum(populations) if explicit_glcm else max(populations, default=0)
            population *= 2 if settings.symmetrical_glcm else 1
            histogram_bytes = _sparse_glcm_bytes(
                data.gray_levels, glcm_selected, kernel_size, population,
            )
        else:
            histogram_bytes = data.gray_levels**2 * 128
    elif fused_glcm and only_pair_means:
        histogram_bytes = 4 * len(glcm_names)
        if kernel_size > PAIR_TABLE_WINDOW:
            histogram_bytes += len(pair_offsets) * (4 * len(glcm_names) + 4)
    elif has_glcm:
        histogram_bytes = max(data.gray_levels * 16, len(pair_offsets) * 4 * 32)
    else:
        histogram_bytes = data.gray_levels * 16
    if (
        first_names or has_intensity_histogram
        or any(n.startswith("ivh_") for n in settings.features)
    ):
        histogram_bytes = max(histogram_bytes, data.gray_levels * 16)
    # Only run and zone features fit the wide-window texture kernel.
    fused_families: set[str] = set()
    if native_texture_names and fused_texture_eligible(kernel_size, data.gray_levels, True):
        fused_families.update(("glrlm", "glszm"))
        if fused_texture_eligible(kernel_size, data.gray_levels):
            fused_families.update(("gldm", "ngtdm"))
    fused_texture = tuple(
        name for name in native_texture_names if name.partition("_")[0] in fused_families
    )
    native_fallback = tuple(name for name in native_texture_names if name not in fused_texture)
    texture_offsets = _TextureOffsets(runs=(), zones=(), dependence=())
    if fused_texture:
        unit = replace(settings, distances=(1,))
        zones = directions(local_shape, unit)
        dependence = directions(local_shape, settings)
        texture_offsets = _TextureOffsets(
            runs=directions(tuple(max(s, 2) for s in local_shape), unit),
            zones=zones + tuple(tuple(-v for v in d) for d in zones),
            dependence=dependence + tuple(tuple(-v for v in d) for d in dependence),
        )
        histogram_bytes = max(histogram_bytes, 17 * 4 * (len(texture_offsets.runs) + 2))
    if native_fallback or any(not n.startswith("glcm_") for n in explicit_names):
        histogram_bytes = max(histogram_bytes, data.gray_levels * kernel_size * 64)
    # For three-column windows the two boundary reads save little work and
    # the resident histogram batch increased peak process memory.
    rolling_histogram = (
        bool(first_names) and not has_source_first and data.gray_levels <= 64
        and local_shape[-1] >= 5 and kernel_size <= 4096
    )
    # Both rolling kernels read the resident lattice. Charge offsets once when
    # no other family needs a gathered window for each center.
    histogram_only = rolling_histogram and len(first_names) == len(settings.features)
    pairs_only = (
        fused_glcm and only_pair_means and kernel_size > PAIR_TABLE_WINDOW
        and len(glcm_names) == len(settings.features)
    )
    neighborhood_bytes = kernel_size * (64 + 16 * len(shape))
    if histogram_only:
        # Keep small batches on their existing schedule. The rolling kernel's
        # remaining scratch grows with entropy intermediates per bin, not radius.
        neighborhood_bytes = min(neighborhood_bytes, 384 * data.gray_levels)
    elif pairs_only:
        neighborhood_bytes = 0
    per_center = neighborhood_bytes + histogram_bytes + 4096
    budget = settings.scratch_mib * 1024**2
    if per_center > budget:
        raise ValueError("scratch_mib cannot hold one local histogram; reduce bins/kernel radius")
    index_bytes = 0 if fused_glcm else 8 * sum(pair_counts)
    # Reserve retained topology in the scratch budget; large neighborhoods stream one
    # direction's indexes at a time, already covered by the per-center working set.
    cache_indexes = index_bytes <= budget - per_center
    retained_bytes = index_bytes if cache_indexes else 0
    if histogram_only or pairs_only:
        retained_bytes += (kernel_size + len(pair_offsets)) * len(shape) * 4
    centers = _roi_centers(data.roi)
    memory = _voxel_schedule(
        rows=len(centers),
        per_center=per_center,
        first_per_center=kernel_size * (64 + 16 * len(shape)) + data.gray_levels * 16 + 4096,
        first_features=first_features if has_glcm else 0,
        budget=budget,
        retained_bytes=retained_bytes,
    )
    return _VoxelPlan(
        centers=centers,
        first_names=first_names,
        glcm_names=glcm_names,
        has_source_first=has_source_first,
        rolling_histogram=rolling_histogram,
        has_intensity_histogram=has_intensity_histogram,
        explicit_texture=explicit,
        explicit_settings=explicit_settings,
        native_texture_settings=(
            replace(settings, features=native_fallback) if native_fallback else None
        ),
        kernel_axes=axes,
        local_shape=local_shape,
        pair_offsets=pair_offsets,
        texture_offsets=texture_offsets,
        fused_glcm=fused_glcm,
        fused_texture=fused_texture,
        cache_indexes=cache_indexes,
        memory=memory,
    )


def extract_voxels(
    data: Prepared,
    settings: Settings,
    dtype: mx.Dtype,
    volume: float,
    method: str,
    sink: VoxelSink | None,
    validity: dict[str, FeatureValidity],
    ivh: IVHLattice | None,
    map_dtype: MapDtype = "float64",
    *,
    source_shape: tuple[int, ...],
    window: tuple[slice, ...],
) -> tuple[dict[str, VoxelArray], VoxelMemory]:
    """Compute feature maps by batches of ROI voxels, each the center of a local kernel.

    ``data`` holds the compact ``window`` for masked kernels and the full image
    for unmasked kernels. Both deliver center coordinates on ``source_shape``.

    Return maps in ``map_dtype`` (0 outside the ROI), or send evaluated float32 batches
    to ``sink`` and return no maps. Both routes use the same feature arithmetic and schedule.
    Mixed first-order/GLCM selections may compute first-order features in larger
    groups while delivering complete feature batches. Their cached result vectors
    are included in the scratch estimate chosen from ``settings.scratch_mib``.

    Raises:
        ValueError: If one center's working set exceeds the scratch budget.
    """
    shape = source_shape
    schedule = _plan_voxels(data, settings)
    fallback_glcm = bool(schedule.glcm_names) and not schedule.fused_glcm
    centers = schedule.centers
    memory = schedule.memory
    batch_size = memory["batch_size"]
    first_batch_size = memory.get("first_order_batch_size", 0)
    lower = np.array([part.start for part in window], dtype=np.int32)
    if settings.masked_kernel:
        # Discretization already used the compact grid. Delivery uses source coordinates.
        resident_centers = centers
        centers = centers + lower if np.any(lower) else centers
    else:
        # Unmasked discretization sees the entire image. Only keep the required
        # support on Metal once its global lattice is fixed.
        resident_centers = centers - lower if np.any(lower) else centers
        data = replace(
            data, image=data.image[window], roi=data.roi[window],
            bins=data.bins[window] if data.bins is not None else None,
            sampling_mask=data.sampling_mask[window], shape_roi=data.shape_roi[window],
        )
    resident_shape = data.image.shape
    local = np.array(list(product(*schedule.kernel_axes)), dtype=np.int32)
    offsets = mx.array(local, dtype=mx.int32)
    neighborhood = NeighborhoodPlan(resident_shape)
    pair_indexes = (
        tuple(_local_pair_indexes(schedule.local_shape, schedule.pair_offsets))
        if schedule.cache_indexes and not schedule.fused_glcm
        else None
    )
    resident = _VoxelResidents(
        mx.reshape(mx.array(data.image.astype(np.float32, copy=False), dtype=dtype), (-1,))
        if schedule.has_source_first else None,
        mx.reshape(array_from_bool(data.sampling_mask), (-1,)),
        mx.reshape(mx.array(data.bins), (-1,)) if data.bins is not None else None,
    )
    # Source-precision buffers serve only selected first-order operations and guards.
    # Proven zero words stay implicit; unused bits/errors never cross the device boundary.
    source_resident: _FirstOrderResidents | None = None
    source_admission: FirstOrderAdmission | None = None
    ivh_resident = None
    if ivh is not None:
        ivh_bins = ivh.bins if settings.masked_kernel else ivh.bins[window]
        ivh_resident = mx.reshape(mx.array(ivh_bins), (-1,))
    morphological_resident = (
        mx.reshape(array_from_bool(data.shape_roi), (-1,))
        if any(name.startswith("gldzm_") for name in settings.features)
        else None
    )
    if schedule.has_source_first:
        samples = np.asarray(data.image[data.sampling_mask], dtype=np.float64)
        source = prepare_first_order_source(
            samples.reshape(1, -1),
            np.ones((1, samples.size), dtype=np.bool_),
            sampled=samples,
            integer_bounds=data.integer_source_bounds,
        )
        source_admission = source.neighborhood_admission()
        inputs = first_order_inputs(
            schedule.first_names, source_admission, shift=settings.voxel_array_shift,
        )
        low_resident = error_resident = None
        if inputs.residual:
            low = np.zeros(resident_shape, dtype=np.float32)
            low[data.sampling_mask] = source.low.reshape(-1)
            low_resident = mx.reshape(mx.array(low, dtype=dtype), (-1,))
            del low
        if inputs.representation_error:
            error = np.zeros(resident_shape, dtype=np.float32)
            error[data.sampling_mask] = source.representation_error.reshape(-1)
            error_resident = mx.reshape(mx.array(error, dtype=dtype), (-1,))
            del error
        source_resident = _FirstOrderResidents(
            low_resident,
            (
                mx.reshape(
                    mx.array(np.asarray(data.image, dtype=np.float64).view(np.uint64)), (-1,),
                )
                if inputs.source_bits
                else None
            ),
            error_resident,
        )
        del source, samples
        evaluate(*(array for array in source_resident if array is not None))
    evaluate(
        *(array for array in resident if array is not None),
        *(index for pair in (pair_indexes or ()) for index in pair),
    )
    outputs: dict[str, VoxelArray] = (
        {f"original_{name}": np.zeros(shape, dtype=map_dtype) for name in settings.features}
        if sink is None
        else {}
    )
    first_cache: dict[str, NDArray[np.float32]] = {}
    for start in range(0, len(centers), batch_size):
        if first_batch_size and start % first_batch_size == 0:
            # Release the previous group before allocating the next group's scratch.
            first_cache.clear()
            first_cache = _voxel_first_group(
                resident,
                source_resident,
                resident_centers[start : start + first_batch_size],
                offsets,
                data,
                settings,
                volume,
                neighborhood,
                source_admission,
            )
        chunk = centers[start : start + batch_size]
        chunk_device = mx.array(resident_centers[start : start + batch_size], dtype=mx.int32)
        # A zero bin already marks an excluded voxel. Reuse the shared gather
        # when any other requested feature needs its indexes.
        needs_gather = (
            (bool(schedule.first_names) and not first_batch_size and not schedule.rolling_histogram)
            or schedule.has_intensity_histogram
            or ivh is not None
            or schedule.explicit_settings is not None
            or fallback_glcm
            or schedule.native_texture_settings is not None
        )
        index = neighborhood.index(chunk_device, offsets) if needs_gather else None
        bins = (
            index.gather(resident.bins)
            if index is not None and resident.bins is not None else None
        )
        valid = index.valid(resident.sampling_mask) if index is not None else None
        batch: dict[str, mx.array] = {}
        if ivh is not None and ivh_resident is not None:
            assert index is not None and valid is not None
            ivh_bins = index.gather(ivh_resident)
            batch.update(
                {
                    f"ivh_{name}": value
                    for name, value in ivh_statistics(
                        ivh_bins,
                        valid,
                        ivh.levels,
                        ivh.origin,
                        ivh.step,
                        selected=tuple(
                            name.removeprefix("ivh_")
                            for name in settings.features
                            if name.startswith("ivh_")
                        ),
                    ).items()
                }
            )
        if bool(schedule.first_names) and not first_batch_size:
            if source_resident is None:
                if index is None:
                    assert resident.bins is not None
                    counts, totals = neighborhood.histogram(
                        chunk_device, offsets, resident.bins, settings.kernel_radius,
                        data.gray_levels,
                    )
                    first = first_order_from_counts(
                        counts, totals, dtype=dtype, selected=schedule.first_names,
                    )
                else:
                    assert bins is not None and valid is not None
                    first = first_order_histogram(
                        bins, valid, data.gray_levels, dtype=dtype, selected=schedule.first_names,
                    )
                batch.update({f"firstorder_{name}": value for name, value in first.items()})
            else:
                assert index is not None and valid is not None
                assert resident.image is not None and source_admission is not None
                batch.update(
                    _voxel_first(
                        index.gather(resident.image),
                        bins,
                        valid,
                        data,
                        settings,
                        volume,
                        source_resident,
                        index,
                        source_admission,
                    )
                )
        if schedule.has_intensity_histogram:
            assert bins is not None and valid is not None
            batch.update(
                {
                    f"intensityhistogram_{name}": value
                    for name, value in histogram_statistics(
                        bins,
                        valid,
                        data.gray_levels,
                        selected=tuple(
                            name.removeprefix("intensityhistogram_")
                            for name in settings.features
                            if name.startswith("intensityhistogram_")
                        ),
                    ).items()
                }
            )
        if schedule.explicit_settings is not None:
            assert index is not None and bins is not None and valid is not None
            morphology = valid
            if morphological_resident is not None and settings.masked_kernel:
                morphology = index.valid(morphological_resident)
            batch.update(
                aggregated_texture_statistics(
                    bins,
                    valid,
                    schedule.local_shape,
                    data.gray_levels,
                    schedule.explicit_settings,
                    morphology=morphology,
                    histogram_method=method,
                    fixed_columns=True,
                )
            )
        if schedule.fused_glcm:
            assert resident.bins is not None
            batch.update(
                local_glcm(
                    resident.bins,
                    resident.sampling_mask,
                    resident_shape,
                    chunk_device,
                    schedule.local_shape,
                    schedule.pair_offsets,
                    data.gray_levels,
                    settings.symmetrical_glcm,
                    schedule.glcm_names,
                )
            )
        elif fallback_glcm:
            assert bins is not None and valid is not None
            batch.update(
                aggregate_glcm(
                    _local_pairs(
                        bins,
                        valid,
                        pair_indexes
                        if pair_indexes is not None
                        else _local_pair_indexes(schedule.local_shape, schedule.pair_offsets),
                    ),
                    data.gray_levels,
                    settings,
                    dtype,
                    len(chunk),
                    method,
                )
            )
        if schedule.fused_texture:
            assert resident.bins is not None
            batch.update(
                local_texture(
                    resident.bins,
                    resident.sampling_mask,
                    resident_shape,
                    chunk_device,
                    schedule.local_shape,
                    schedule.texture_offsets.runs,
                    schedule.texture_offsets.zones,
                    schedule.texture_offsets.dependence,
                    settings.gldm_alpha,
                    schedule.fused_texture,
                    compensated_runs=schedule.explicit_texture,
                )
            )
        if schedule.native_texture_settings is not None:
            assert bins is not None and valid is not None
            batch.update(
                texture_statistics(
                    bins,
                    valid,
                    schedule.local_shape,
                    data.gray_levels,
                    schedule.native_texture_settings,
                    fixed_columns=True,
                )
            )
        selected = {name: batch[name] for name in settings.features if name not in first_cache}
        evaluate(*selected.values())
        first_start = start % first_batch_size if first_batch_size else 0
        host = {
            f"original_{name}": first_cache[name][first_start : first_start + len(chunk)]
            if name in first_cache
            else np.asarray(selected[name], dtype=np.float32)
            for name in settings.features
        }
        for name, values in host.items():
            accumulate_validity(validity[name], values)
        if sink is None:
            for name, values in host.items():
                outputs[name][tuple(chunk.T)] = values
        else:
            # File export already stores float32. Spooling the evaluated values directly
            # avoids retaining a float64 full-volume array for every selected feature.
            sink(chunk, host)
        if first_batch_size:
            del bins, valid, index, selected, batch, host
    return outputs, memory
