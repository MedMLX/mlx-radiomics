"""Connected lesions of one mask label are split, ordered and extracted as separate ROIs."""

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from numpy.typing import NDArray
from radiomics_reference.real_images import hcc_crop
from scipy import ndimage

from mlxradiomics import (
    Settings,
    extract,
    extract_files,
    extract_lesions,
    extract_lesions_files,
    label_lesions,
)

# The tumor label of HCC_063 holds two separate lesions of 17,479 and 635 voxels.
_TUMOR = np.s_[97:150, 209:301, 56:75]
_SPACING = (0.78, 0.78, 2.5)
_SETTINGS = Settings(features=(
    "firstorder_Mean", "glcm_Contrast", "shape_VoxelVolume", "momentinvariant_ShapeI1",
))


def _tumor_lesions() -> tuple[NDArray[np.float64], NDArray[np.uint8], NDArray[np.uint8]]:
    """Return the CT crop, its tumor mask and the two lesions numbered by size."""
    image, _, tumor = hcc_crop(_TUMOR)
    components, count = ndimage.label(tumor > 0, structure=np.ones((3, 3, 3), dtype=np.bool_))
    assert count == 2
    larger = 1 if np.count_nonzero(components == 1) > np.count_nonzero(components == 2) else 2
    numbered = np.where(components == larger, 1, 2) * (components > 0)
    return image, tumor, numbered.astype(np.uint8)


def test_lesions_join_at_corners_and_are_numbered_by_size_then_position() -> None:
    mask = np.zeros((4, 6, 6), dtype=np.uint8)
    mask[0, 0, 3:6] = 1                    # three voxels in a row
    mask[0, 0, 0] = mask[1, 1, 1] = 1      # two voxels that share only a corner
    mask[3, 4:6, 0] = 1                    # two voxels, later in C order
    mask[3, 0, 5] = 1                      # one voxel
    mask[0, 1, 4] = 2                      # another label touching the row
    expected = np.zeros(mask.shape, dtype=np.int32)
    expected[0, 0, 3:6] = 1
    expected[0, 0, 0] = expected[1, 1, 1] = 2
    expected[3, 4:6, 0] = 3
    expected[3, 0, 5] = 4
    np.testing.assert_array_equal(label_lesions(mask), expected)
    np.testing.assert_array_equal(
        label_lesions(mask, min_voxels=2), np.where(expected == 4, 0, expected),
    )
    np.testing.assert_array_equal(
        label_lesions(mask, max_lesions=2), np.where(expected > 2, 0, expected),
    )
    np.testing.assert_array_equal(label_lesions(mask, label=2), (mask == 2).astype(np.int32))
    assert not label_lesions(mask, min_voxels=4).any()
    with pytest.raises(ValueError, match="absent"):
        label_lesions(mask, label=3)
    # Label 0 would number the background; a float mask is refused as in ``extract``.
    with pytest.raises(ValueError, match="positive integer"):
        label_lesions(mask, label=0)
    with pytest.raises(ValueError, match="integer labels"):
        label_lesions(mask.astype(np.float64))


def test_each_lesion_is_extracted_as_its_own_roi() -> None:
    image, tumor, numbered = _tumor_lesions()
    lesions = extract_lesions(image, tumor, spacing=_SPACING, settings=_SETTINGS)
    assert [(lesion.index, lesion.voxels) for lesion in lesions] == [(1, 17479), (2, 635)]
    for lesion in lesions:
        alone = numbered == lesion.index
        expected = extract(image, alone.astype(np.uint8), spacing=_SPACING, settings=_SETTINGS)
        assert lesion.result.features == expected.features
        occupied = np.argwhere(alone)
        assert lesion.lower == tuple(occupied.min(axis=0))
        assert lesion.upper == tuple(occupied.max(axis=0) + 1)
        assert lesion.result.metadata["settings"]["label"] == 1
    largest = extract_lesions(
        image, tumor, spacing=_SPACING, settings=_SETTINGS, min_voxels=636, max_lesions=5,
    )
    assert [lesion.voxels for lesion in largest] == [17479]


@pytest.mark.parametrize("normalize", [False, True])
def test_component_windows_preserve_local_context_and_metadata(normalize: bool) -> None:
    image, tumor, numbered = _tumor_lesions()
    settings = Settings(
        features=("firstorder_Mean", "localintensity_LocalIntensityPeak"), normalize=normalize,
    )
    lesions = extract_lesions(image, tumor, spacing=_SPACING, settings=settings)
    for lesion in lesions:
        expected = extract(image, numbered == lesion.index, spacing=_SPACING, settings=settings)
        assert lesion.result == expected


def test_component_bounds_keep_whole_source_integer_admission() -> None:
    image, tumor, _ = _tumor_lesions()
    source = np.pad(image.astype(np.int64), 3)
    source[0, 0, 0] = 2**53 + 1
    with pytest.raises(ValueError, match="float64 cannot represent"):
        extract_lesions(source, np.pad(tumor, 3), spacing=_SPACING, settings=_SETTINGS)


def test_single_lesion_bounds_use_the_original_grid() -> None:
    image, _, numbered = _tumor_lesions()
    tumor = numbered == 2
    lesion, = extract_lesions(image, tumor, spacing=_SPACING, settings=_SETTINGS)
    occupied = np.argwhere(tumor)
    assert lesion.voxels == len(occupied)
    assert lesion.lower == tuple(occupied.min(axis=0))
    assert lesion.upper == tuple(occupied.max(axis=0) + 1)
    assert not label_lesions(tumor, min_voxels=lesion.voxels + 1).any()


def test_file_lesions_match_file_extraction_of_each_lesion(tmp_path: Path) -> None:
    image, tumor, numbered = _tumor_lesions()
    paths = {name: tmp_path / f"{name}.nii.gz" for name in ("image", "tumor", "numbered")}
    for name, values in (("image", image), ("tumor", tumor), ("numbered", numbered)):
        volume = sitk.GetImageFromArray(values)
        volume.SetSpacing(_SPACING[::-1])
        sitk.WriteImage(volume, str(paths[name]))
    lesions = extract_lesions_files(paths["image"], paths["tumor"], settings=_SETTINGS)
    assert [lesion.voxels for lesion in lesions] == [17479, 635]
    for lesion in lesions:
        expected = extract_files(
            paths["image"], paths["numbered"],
            settings=Settings(features=_SETTINGS.features, label=lesion.index),
        )
        assert lesion.result.features == expected.features
        assert lesion.result.metadata.get("image_geometry") == expected.metadata.get(
            "image_geometry"
        )
        assert lesion.result.metadata["settings"]["label"] == 1
