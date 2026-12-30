"""Texture kernels take the grid shape as data, so new ROI shapes reuse them."""

from typing import cast

import numpy as np
import pytest

from mlxradiomics.config.settings import Settings
from mlxradiomics.features import texture
from mlxradiomics.numerics import grid, histogram
from mlxradiomics.numerics.protocols import MetalKernel
from mlxradiomics.numerics.runtime import mx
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
