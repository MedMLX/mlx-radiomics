"""Grouped first-order computation preserves complete, ordered streamed results."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from radiomics_reference.real_images import hcc_patch

from mlxradiomics.config.settings import Settings
from mlxradiomics.workflows.engine import extract_with_shape_mask as extract_original
from mlxradiomics.workflows.extraction import extract

FEATURES = (
    "firstorder_Mean", "glcm_Contrast", "firstorder_Variance", "glcm_JointEntropy",
)


def _input() -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    image, liver, _ = hcc_patch((9, 8, 7))
    mask = liver != 0
    mask[0] = False
    mask[3:5, 3:5, 3:5] = False
    mask[-1, -1, -1] = False
    return image, mask


@pytest.mark.parametrize("masked", [True, False])
def test_grouped_stream_keeps_all_features_and_coordinates(masked: bool) -> None:
    image, mask = _input()
    # Radius 2 with 48 levels bypasses fused GLCM so per-center texture scratch
    # exceeds first-order scratch and activates grouped first-order batches.
    settings = Settings(
        features=FEATURES,
        bin_count=48,
        kernel_radius=2,
        scratch_mib=1,
        masked_kernel=masked,
    )
    names = tuple(f"original_{name}" for name in FEATURES)
    batches: list[tuple[NDArray[np.int32], dict[str, NDArray[np.float32]]]] = []

    def consume(centers: NDArray[np.int32], values: Mapping[str, NDArray[np.float32]]) -> None:
        assert tuple(values) == names
        assert all(value.dtype == np.float32 and value.shape == (len(centers),)
                   for value in values.values())
        # Keep borrowed arrays until extraction finishes: later groups must not overwrite them.
        batches.append((centers, dict(values)))

    streamed = extract_original(image, mask, settings=settings, voxel=True, voxel_sink=consume)
    retained = extract_original(image, mask, settings=replace(settings, scratch_mib=64), voxel=True)
    assert not streamed.features
    np.testing.assert_array_equal(np.concatenate([c for c, _ in batches]), np.argwhere(mask))
    metadata = streamed.metadata
    assert metadata.get("first_order_batch_size", 0) > metadata.get("batch_size", 0)
    assert metadata["settings"]["features"] == FEATURES
    assert metadata["feature_validity"] == retained.metadata["feature_validity"]
    for name in names:
        values = np.concatenate([batch[name] for _, batch in batches])
        np.testing.assert_array_equal(values, np.asarray(retained.features[name])[mask])

    # Independent local population statistics anchor values and placement at every center.
    mean: list[float] = []
    variance: list[float] = []
    for center in np.argwhere(mask):
        window = tuple(slice(max(0, int(v) - 2), min(s, int(v) + 3))
                       for v, s in zip(center, image.shape, strict=True))
        local = image[window][mask[window]] if masked else image[window].reshape(-1)
        mean.append(float(np.mean(local)))
        variance.append(float(np.var(local)))
    for name, expected in (("firstorder_Mean", mean), ("firstorder_Variance", variance)):
        values = np.concatenate([batch[f"original_{name}"] for _, batch in batches])
        np.testing.assert_allclose(values, expected, rtol=2e-6, atol=2e-6, err_msg=name)


def test_sparse_unmasked_maps_keep_global_bins_and_stream_original_centers() -> None:
    ct, _, _ = hcc_patch((9, 13))
    image = ct.astype(np.float32)
    image[0, 0] = 1000  # Outside every neighborhood, but still anchors global bins.
    mask = np.zeros(image.shape, dtype=np.uint8)
    mask[6, 9:11] = 1
    settings = Settings(features=("firstorder_Mean", "firstorder_Entropy"),
                        masked_kernel=False, bin_count=4)
    retained = extract(image, mask, settings=settings, mode="voxel")
    mean = retained.features["original_firstorder_Mean"]
    assert isinstance(mean, np.ndarray)
    expected = np.asarray([
        np.mean(image[row - 1:row + 2, column - 1:column + 2].astype(np.float64))
        for row, column in np.argwhere(mask)
    ], dtype=np.float32)
    np.testing.assert_array_equal(mean[mask == 1], expected)
    np.testing.assert_array_equal(retained.features["original_firstorder_Entropy"],
                                  np.zeros(image.shape))
    delivered: list[tuple[NDArray[np.int32], Mapping[str, NDArray[np.float32]]]] = []

    def sink(centers: NDArray[np.int32], values: Mapping[str, NDArray[np.float32]]) -> None:
        delivered.append((centers.copy(), values))

    streamed = extract(image, mask, settings=settings, mode="voxel", sink=sink)
    np.testing.assert_array_equal(np.concatenate([c for c, _ in delivered]), [[6, 9], [6, 10]])
    for name in settings.features:
        retained_values = retained.features[f"original_{name}"]
        assert isinstance(retained_values, np.ndarray)
        np.testing.assert_array_equal(
            np.concatenate([v[f"original_{name}"] for _, v in delivered]),
            retained_values[mask == 1],
        )
    assert streamed.metadata == retained.metadata
