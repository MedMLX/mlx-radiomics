"""Multi-region ROI extraction shares image prep and matches independent single-label runs."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Never, cast

import numpy as np
import pytest
import SimpleITK as sitk
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from numpy.typing import NDArray
from radiomics_reference.real_images import hcc_crop

from mlxradiomics import (
    IbsiInterpolation,
    ImageSettings,
    ImageType,
    Settings,
    TransformSettings,
    extract,
    extract_files,
    extract_regions,
    extract_regions_files,
)
from mlxradiomics.config.transforms import MeanSettings
from mlxradiomics.imaging import spatial as spatial_io
from mlxradiomics.imaging.io import Volume
from mlxradiomics.medmlx import extract_regions as medmlx_extract_regions
from mlxradiomics.medmlx import run as medmlx_run

_CROP = np.s_[103:115, 213:227, 60:72]
_SPACING = (1.5, 1.0, 0.8)


def _liver_and_tumor() -> tuple[NDArray[np.int16], NDArray[np.uint8]]:
    """Return a real CT crop with distinct liver (3) and tumor (6) labels."""
    values, liver, tumor = hcc_crop(_CROP)
    labels = np.where(tumor != 0, 6, np.where(liver != 0, 3, 0)).astype(np.uint8)
    assert np.any(labels == 3) and np.any(labels == 6)
    return values.astype(np.int16), labels


def _write_pair(
    directory: Path, *, offset_mask: bool = False,
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    values, labels = _liver_and_tumor()
    if offset_mask:
        # Leave a one-voxel margin so a sub-voxel origin shift keeps both ROIs in bounds.
        interior = np.zeros_like(labels)
        interior[1:-1, 1:-1, 1:-1] = labels[1:-1, 1:-1, 1:-1]
        labels = interior
    image = sitk.GetImageFromArray(values)
    image.SetSpacing(_SPACING[::-1])
    image.SetOrigin((3.0, -2.0, 5.0))
    mask = sitk.GetImageFromArray(labels)
    mask.CopyInformation(image)
    if offset_mask:
        mask.SetOrigin((3.2, -2.0, 5.0))
    image_path, mask_path = directory / "image.nii.gz", directory / "mask.nii.gz"
    sitk.WriteImage(image, image_path.as_posix())
    sitk.WriteImage(mask, mask_path.as_posix())
    return image_path, mask_path


@pytest.mark.parametrize("normalize", [False, True])
def test_extract_regions_matches_independent_array_runs_and_normalizes_once(
    normalize: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlxradiomics.workflows import regions as regions_module

    image, mask = _liver_and_tumor()
    settings = Settings(
        features=("firstorder_Mean", "glcm_Contrast", "shape_VoxelVolume"),
        normalize=normalize,
        resegment_range=(-2.0, 2.0) if normalize else (-50.0, 300.0),
    )
    transforms = TransformSettings(
        image_types=(ImageType.ORIGINAL, ImageType.MEAN),
        mean=MeanSettings(support=3),
    )
    norm_calls = 0
    real_normalize = regions_module.normalize_values

    def count_normalize(values: object, options: Settings) -> NDArray[np.float64]:
        nonlocal norm_calls
        norm_calls += 1
        return real_normalize(cast(NDArray[np.generic], values), options)

    monkeypatch.setattr(regions_module, "normalize_values", count_normalize)

    actual = extract_regions(
        image, mask, (6, 3), settings=settings, transforms=transforms, spacing=_SPACING,
    )
    assert list(actual) == [6, 3]
    assert norm_calls == (1 if normalize else 0)
    for label in (6, 3):
        expected = extract(
            image, mask, settings=replace(settings, label=label),
            transforms=transforms, spacing=_SPACING,
        )
        assert actual[label] == expected


@pytest.mark.parametrize("mode", ["source", "resampled", "corrected", "ibsi"])
def test_extract_regions_files_shares_io_and_spatial_prep_across_modes(
    tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlxradiomics.workflows import regions as regions_module

    image_path, mask_path = _write_pair(tmp_path / mode, offset_mask=(mode == "corrected"))
    normalize = mode != "ibsi"
    settings = Settings(
        features=("firstorder_Mean", "firstorder_Variance", "shape_VoxelVolume"),
        normalize=normalize,
    )
    if mode == "source":
        image_settings = ImageSettings()
    elif mode == "resampled":
        image_settings = ImageSettings(resampled_spacing=(1.2, 1.2, 1.2), pad_distance=1)
    elif mode == "corrected":
        image_settings = ImageSettings(correct_mask=True)
    else:
        image_settings = ImageSettings(
            ibsi_interpolation=IbsiInterpolation(spacing=(1.2, 1.2, 1.2)),
        )

    counts = {"read_image": 0, "read_mask": 0, "normalize": 0, "ibsi_image": 0}
    real_read_image, real_read_mask = regions_module.read_image, regions_module.read_mask
    real_normalize = spatial_io.normalize_values
    real_cast = sitk.Cast

    def count_read_image(path: Path) -> Volume:
        counts["read_image"] += 1
        return real_read_image(path)

    def count_read_mask(path: Path) -> Volume:
        counts["read_mask"] += 1
        return real_read_mask(path)

    def count_normalize(values: NDArray[np.generic], options: Settings) -> NDArray[np.float64]:
        counts["normalize"] += 1
        return real_normalize(values, options)

    def count_cast(image: sitk.Image, pixel_id: int) -> sitk.Image:
        counts["ibsi_image"] += 1
        return real_cast(image, pixel_id)

    monkeypatch.setattr(regions_module, "read_image", count_read_image)
    monkeypatch.setattr(regions_module, "read_mask", count_read_mask)
    monkeypatch.setattr(spatial_io, "normalize_values", count_normalize)
    monkeypatch.setattr(sitk, "Cast", count_cast)

    actual = extract_regions_files(
        image_path, mask_path, (3, 6), settings=settings, image_settings=image_settings,
    )
    assert list(actual) == [3, 6]
    assert counts["read_image"] == 1
    assert counts["read_mask"] == 1
    assert counts["normalize"] == (1 if normalize else 0)
    assert counts["ibsi_image"] == (1 if mode == "ibsi" else 0)
    for label in (3, 6):
        expected = extract_files(
            image_path, mask_path,
            settings=replace(settings, label=label), image_settings=image_settings,
        )
        assert actual[label] == expected


@pytest.mark.parametrize("resample", [False, True])
def test_medmlx_extract_regions_matches_single_label_reports(
    tmp_path: Path, resample: bool,
) -> None:
    image_path, mask_path = _write_pair(tmp_path / "inputs")
    params: dict[str, object] = {
        "setting": {
            "normalize": True,
            **({"resampledPixelSpacing": [1.0, 1.0, 1.0], "padDistance": 1} if resample else {}),
        },
        "featureClass": {"firstorder": ["Mean", "Variance"], "shape": ["VoxelVolume"]},
    }
    reports = medmlx_extract_regions(
        image_path=image_path, mask_path=mask_path, labels=(6, 3), params=params,
    )
    assert list(reports) == [6, 3]
    for label in (6, 3):
        single = medmlx_run(
            image_path=image_path, mask_path=mask_path,
            output_dir=tmp_path / f"single-{label}", params=params, label=label,
        )
        expected = json.loads(Path(single["outputs"]["features"]).read_text(encoding="utf-8"))
        assert reports[label] == expected
        assert json.loads(json.dumps(reports[label], allow_nan=False)) == reports[label]
        assert list(reports[label]["features"]) == list(expected["features"])


def test_medmlx_extract_regions_encodes_nonfinite_values_and_classifies_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path, mask_path = _write_pair(tmp_path / "inputs")
    # Constant zero intensities trigger undefined skewness and overflowed energy.
    mask_itk = sitk.ReadImage(mask_path.as_posix())
    zeros = sitk.GetImageFromArray(
        np.zeros(sitk.GetArrayViewFromImage(mask_itk).shape, dtype=np.int16)
    )
    zeros.CopyInformation(mask_itk)
    constant_path = tmp_path / "constant.nii.gz"
    sitk.WriteImage(zeros, constant_path.as_posix())
    params: dict[str, object] = {
        "setting": {
            "binCount": 1, "binWidth": float("nan"), "voxelArrayShift": 1e30,
            "zeroVarianceMoments": "nan",
        },
        "featureClass": {"firstorder": ["Mean", "Energy", "Skewness"]},
    }
    reports = medmlx_extract_regions(
        image_path=constant_path, mask_path=mask_path, labels=(3, 6), params=params,
    )
    for label in (3, 6):
        single = medmlx_run(
            image_path=constant_path, mask_path=mask_path,
            output_dir=tmp_path / f"nonfinite-{label}", params=params, label=label,
        )
        expected = json.loads(Path(single["outputs"]["features"]).read_text(encoding="utf-8"))
        assert reports[label] == expected
        assert json.loads(json.dumps(reports[label], allow_nan=False)) == reports[label]
        assert reports[label]["features"] == {
            "original_firstorder_Energy": "Infinity",
            "original_firstorder_Mean": 0.0,
            "original_firstorder_Skewness": "NaN",
        }

    for bad_labels in ([], [0], [3, 3], [True], "3"):
        with pytest.raises(InvalidInputError, match="labels"):
            medmlx_extract_regions(
                image_path=image_path, mask_path=mask_path,
                labels=cast(list[int], bad_labels),
            )
    with pytest.raises(InvalidInputError, match="pass only one"):
        medmlx_extract_regions(
            image_path=image_path, mask_path=mask_path, labels=(3,),
            params={"featureClass": {"firstorder": ["Mean"]}},
            params_path=tmp_path / "unused.yaml",
        )
    with pytest.raises(InvalidInputError, match="absent"):
        medmlx_extract_regions(image_path=image_path, mask_path=mask_path, labels=(3, 99))

    # Caller-order validation yields valid labels before failing on a later absent label.
    source_vol = spatial_io.read_image(image_path)
    mask_vol = spatial_io.read_mask(mask_path)
    pairs = spatial_io.iter_prepared_pairs(source_vol, mask_vol, (3, 99))
    first_label, _ = next(pairs)
    assert first_label == 3
    with pytest.raises(ValueError, match="absent"):
        next(pairs)

    def fail_memory(*args: object, **kwargs: object) -> Never:
        raise MemoryError("simulated count buffer refusal")

    with monkeypatch.context() as scoped:
        scoped.setattr("mlxradiomics.workflows.regions.extract", fail_memory)
        with pytest.raises(ModelExecutionError, match="mlxradiomics extraction failed"):
            medmlx_extract_regions(image_path=image_path, mask_path=mask_path, labels=(3, 99))
    with monkeypatch.context() as scoped:
        scoped.setattr(spatial_io, "normalize_values", fail_memory)
        with pytest.raises(ModelExecutionError, match="mlxradiomics extraction failed"):
            medmlx_extract_regions(
                image_path=image_path, mask_path=mask_path, labels=(3, 6),
                params={"setting": {"normalize": True}},
            )
