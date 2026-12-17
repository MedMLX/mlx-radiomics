"""Multi-region ROI extraction sharing host image loading and preparation across labels."""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import numpy as np

from mlxradiomics.config.settings import Settings
from mlxradiomics.config.spatial import ImageSettings
from mlxradiomics.config.transforms import TransformSettings
from mlxradiomics.config.validation import require_labels
from mlxradiomics.contracts.metadata import file_metadata
from mlxradiomics.contracts.results import Result
from mlxradiomics.contracts.types import HostArray, SettingsPayload
from mlxradiomics.imaging.io import read_image, read_mask
from mlxradiomics.imaging.preprocessing import (
    normalize_values,
    validate_exact_float64,
    validate_pair,
)
from mlxradiomics.imaging.spatial import ImagePair, iter_prepared_pairs
from mlxradiomics.workflows.extraction import extract


def extract_prepared_region(
    pair: ImagePair,
    *,
    settings: Settings,
    image_settings: ImageSettings,
    transforms: TransformSettings | None = None,
) -> Result[float]:
    """Extract one ROI label from an already prepared ``ImagePair`` with file provenance."""
    extraction = replace(settings, normalize=False, remove_outliers=None)
    result = extract(
        pair.image.array,
        pair.mask.array,
        settings=extraction,
        transforms=transforms,
        spacing=pair.image.spacing,
        mode="roi",
    )
    metadata = file_metadata(
        result.metadata,
        pair.image,
        settings=settings,
        source_geometry=pair.source_geometry,
        image_settings=image_settings,
    )
    return Result(result.features, metadata)


def extract_regions(
    image: HostArray,
    mask: HostArray,
    labels: Sequence[int],
    *,
    settings: Settings | None = None,
    transforms: TransformSettings | None = None,
    spacing: tuple[float, ...] | None = None,
) -> dict[int, Result[float]]:
    """Extract ROI features for several labels of one array pair, sharing whole-image prep.

    Validation and whole-image normalization (when ``settings.normalize`` is enabled) run
    once for all labels. Each label's ROI-local preprocessing, resegmentation,
    discretization and feature calculation remain identical to an independent
    :func:`~mlxradiomics.extract` call with ``Settings(..., label=label)``.

    Args:
        image: Aligned 2D or 3D integer or floating-point NumPy array.
        mask: Boolean or integer label array with the same shape.
        labels: Nonempty sequence of unique positive integer mask labels.
        settings: Feature selection and preprocessing; ``labels`` overrides ``settings.label``.
        transforms: Derived images to include; defaults to the original image.
        spacing: Positive millimeters per NumPy axis. Omission warns once and uses unit spacing.

    Returns:
        Mapping from each requested label (in caller order) to its ``Result[float]``.

    Raises:
        ValueError: If ``labels`` is invalid, any requested label is absent, or the inputs,
            spacing or settings are invalid as in ``extract``.
    """
    selected = require_labels(labels)
    if spacing is None:
        warnings.warn(
            "Array extraction assumes 1 mm spacing on every axis. Pass spacing explicitly "
            "in NumPy axis order, or use extract_regions_files to read physical geometry.",
            UserWarning, stacklevel=2,
        )
    image_array, mask_array = np.asarray(image), np.asarray(mask)
    validate_pair(image_array, mask_array)
    options = settings or Settings()
    replace(options, label=selected[0]).validate(image_array.ndim)
    if options.normalize:
        prepared_image: HostArray = normalize_values(image_array, options)
    else:
        validate_exact_float64(image_array)
        prepared_image = (
            image_array.astype(np.float64) if image_array.dtype.itemsize > 8 else image_array
        )
    used_spacing = spacing if spacing is not None else (1.0,) * image_array.ndim
    results: dict[int, Result[float]] = {}
    for label in selected:
        label_settings = replace(options, label=label)
        extraction = replace(label_settings, normalize=False, remove_outliers=None)
        result = extract(
            prepared_image,
            mask_array,
            settings=extraction,
            transforms=transforms,
            spacing=used_spacing,
            mode="roi",
        )
        metadata = result.metadata.copy()
        metadata["settings"] = cast(SettingsPayload, asdict(label_settings))
        metadata["array_dtype"] = str(image_array.dtype)
        results[label] = Result(result.features, metadata)
    return results


def extract_regions_files(
    image_path: str | os.PathLike[str],
    mask_path: str | os.PathLike[str],
    labels: Sequence[int],
    *,
    settings: Settings | None = None,
    image_settings: ImageSettings | None = None,
    transforms: TransformSettings | None = None,
) -> dict[int, Result[float]]:
    """Read an image and mask file once and extract ROI features for several mask labels.

    File loading, whole-image normalization, non-resampled mask correction and IBSI image
    interpolation run once for all labels; per-label PyRadiomics cropping/resampling and
    IBSI mask interpolation run per label so every ``Result[float]`` matches an independent
    :func:`~mlxradiomics.extract_files` call for that label.

    Args:
        image_path: NIfTI or NRRD image.
        mask_path: NIfTI or NRRD integer label mask.
        labels: Nonempty sequence of unique positive integer mask labels.
        settings: Feature selection and preprocessing; ``labels`` overrides ``settings.label``.
        image_settings: Resampling, IBSI interpolation and mask-correction options.
        transforms: Derived images to compute; defaults to the original image only.

    Returns:
        Mapping from each requested label (in caller order) to its ``Result[float]``.

    Raises:
        ValueError: If ``labels`` is invalid, any requested label is absent or removed by
            preprocessing, or the files, geometry or settings fail as in ``extract_files``.
        RuntimeError: If SimpleITK cannot read a supplied file.
    """
    selected = require_labels(labels)
    options, spatial = settings or Settings(), image_settings or ImageSettings()
    source = read_image(Path(image_path).expanduser())
    mask = read_mask(Path(mask_path).expanduser())
    results: dict[int, Result[float]] = {}
    for label, pair in iter_prepared_pairs(
        source, mask, selected, settings=options, image_settings=spatial,
    ):
        results[label] = extract_prepared_region(
            pair,
            settings=replace(options, label=label),
            image_settings=spatial,
            transforms=transforms,
        )
    return results
