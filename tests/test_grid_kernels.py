"""Texture kernels take the grid shape as data, so new ROI shapes reuse them."""

from dataclasses import replace
from math import prod
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from mlxradiomics.config.settings import Settings
from mlxradiomics.features import texture
from mlxradiomics.imaging.preprocessing import directions
from mlxradiomics.numerics import grid, histogram
from mlxradiomics.numerics.protocols import MetalKernel
from mlxradiomics.numerics.runtime import array_from_bool, mx
from mlxradiomics.workflows.regions import extract_regions

_KERNELS = (
    texture.neighborhood_kernel,
    texture.resident_run_kernel,
    texture._zone_merge_kernel,  # pyright: ignore[reportPrivateUsage]
    histogram._roi_histogram_kernel,  # pyright: ignore[reportPrivateUsage]
)


def test_new_roi_shapes_reuse_compiled_kernels() -> None:
    """A second ROI shape builds no kernel, and returning to the first shape changes nothing."""
    rng = np.random.default_rng(5)
    image = rng.integers(0, 200, (24, 22, 20)).astype(np.int16)
    mask = np.zeros(image.shape, dtype=np.uint8)
    mask[1:12, 2:11, 3:10] = 1
    mask[13:21, 4:19, 2:17] = 2

    def features(label: int) -> dict[str, float]:
        return dict(extract_regions(
            image, mask, [label], settings=Settings(), spacing=(1.0, 1.0, 1.0),
        )[label].features)

    first = features(1)
    built = [kernel.cache_info().misses for kernel in _KERNELS]
    assert all(built)
    features(2)
    assert [kernel.cache_info().misses for kernel in _KERNELS] == built
    np.testing.assert_equal(features(1), first)


def test_steps_beyond_int32_are_computed_in_64_bits() -> None:
    """A step along singleton axes can pass int32 although the grid itself fits."""
    shape, offset = (1, 32768, 65535), (-1, -1, 0)
    source = f"{grid.grid_code(3)} steps[0] = {grid.step_code(offset)};"
    kernel = cast(MetalKernel, mx.fast.metal_kernel(
        name="grid_step", input_names=["dims"], output_names=["steps"], source=source))
    step = kernel(
        inputs=[grid.grid_input(shape)], grid=(1, 1, 1), threadgroup=(1, 1, 1),
        output_shapes=[(1,)], output_dtypes=[mx.int64],
    )[0]
    assert np.asarray(step, dtype=np.int64).tolist() == [-(32768 * 65535 + 65535)]


def test_grid_code_rejects_mismatched_offsets_and_oversized_grids() -> None:
    with pytest.raises(ValueError, match="does not have 3 axes"):
        grid.inside_code((0, 1), 3)
    with pytest.raises(ValueError, match="int32 voxel index range"):
        grid.grid_input((2**16, 2**15))


@pytest.mark.parametrize("shape", [(5, 7, 9), (1, 8, 6), (6, 1, 4), (3, 4), (1, 9)])
def test_resident_run_counts_match_walked_runs(shape: tuple[int, ...]) -> None:
    """One dispatch counts each direction's maximal same-level runs, singleton axes included.

    The reference walks every run from its start voxel in NumPy. Offsets come from a grid
    with each axis at least 2, so a length-one axis still has its singleton-run directions.
    """
    rng = np.random.default_rng(31)
    levels = 4
    bins = rng.integers(1, levels + 1, shape).astype(np.int32)
    mask = rng.random(shape) < 0.85
    offsets = directions(tuple(max(s, 2) for s in shape), replace(Settings(), distances=(1,)))
    columns = max(shape)
    expected = np.zeros((len(offsets), levels, columns), dtype=np.uint32)

    def same(index: NDArray[np.int64], level: int) -> bool:
        inside = bool(np.all(index >= 0) and np.all(index < np.asarray(shape)))
        return inside and bool(mask[tuple(index)]) and int(bins[tuple(index)]) == level

    for direction, offset in enumerate(offsets):
        step = np.asarray(offset, dtype=np.int64)
        for voxel in np.argwhere(mask):
            level = int(bins[tuple(voxel)])
            if same(voxel - step, level):
                continue
            length, cursor = 1, voxel + step
            while same(cursor, level):
                length, cursor = length + 1, cursor + step
            expected[direction, level - 1, length - 1] += 1
    with mx.stream(mx.gpu):
        actual = texture.resident_run_kernel(len(shape), offsets)(
            inputs=[mx.array(bins.reshape(-1)), array_from_bool(mask.reshape(-1)),
                    grid.grid_input(shape, levels, columns)],
            grid=(prod(shape), 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(len(offsets), levels, columns)], output_dtypes=[mx.uint32],
            init_value=0,
        )[0]
        np.testing.assert_array_equal(np.asarray(actual, dtype=np.uint32), expected)
