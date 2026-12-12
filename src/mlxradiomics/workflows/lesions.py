"""ROI extraction for each connected lesion of one mask label."""

import os
import warnings
from dataclasses import replace
from pathlib import Path

from mlxradiomics.config.settings import Settings
from mlxradiomics.config.spatial import ImageSettings
from mlxradiomics.config.transforms import ImageType, TransformSettings
from mlxradiomics.contracts.metadata import file_metadata
from mlxradiomics.contracts.results import Lesion, Result
from mlxradiomics.contracts.types import HostArray
from mlxradiomics.imaging.lesions import LesionMap, find_lesions, validate_selection
from mlxradiomics.imaging.preprocessing import validate_pair
from mlxradiomics.imaging.spatial import load_image_pair
from mlxradiomics.workflows.extraction import extract, extract_original_roi


def _extract_component(
    image: HostArray,
    found: LesionMap,
    settings: Settings,
    transforms: TransformSettings | None,
    spacing: tuple[float, ...],
) -> Result[float]:
    """Reuse the component bounds only for the original image; filters need the full grid."""
    transforms = transforms or TransformSettings()
    if transforms.image_types != (ImageType.ORIGINAL,):
        return extract(
            image, found.labels, settings=settings, transforms=transforms, spacing=spacing,
        )
    position = settings.label - 1
    return extract_original_roi(
        image, found.labels, settings, transforms, spacing,
        (found.lower[position], found.upper[position]),
    )


def _lesion(found: LesionMap, index: int, result: Result[float]) -> Lesion:
    """Pair lesion ``index`` of the map with its extraction result."""
    return Lesion(
        index, found.voxels[index - 1], found.lower[index - 1], found.upper[index - 1], result,
    )


def extract_lesions(
    image: HostArray,
    mask: HostArray,
    *,
    settings: Settings | None = None,
    transforms: TransformSettings | None = None,
    spacing: tuple[float, ...] | None = None,
    min_voxels: int = 1,
    max_lesions: int | None = None,
) -> tuple[Lesion, ...]:
    """Extract ROI features for each connected lesion of ``settings.label``.

    The label is split with :func:`~mlxradiomics.label_lesions`, and every kept lesion
    is extracted as its own ROI exactly as :func:`~mlxradiomics.extract` would with a
    mask holding only that lesion. ROI-relative preprocessing, such as sigma
    resegmentation and the discretization origin, therefore follows each lesion. The
    arrays and settings are validated before the label is split; spacing, transforms
    and intensities are checked by each lesion's extraction.

    Args:
        image: Aligned 2D or 3D integer or floating-point NumPy array.
        mask: Boolean or integer label array with the same shape.
        settings: Feature selection and preprocessing; ``label`` selects the mask label.
        transforms: Derived images to include; defaults to the original image.
        spacing: Positive millimeters per NumPy axis. Omission warns and uses unit spacing.
        min_voxels: Smallest lesion to extract, in voxels.
        max_lesions: Extract only this many of the largest lesions; ``None`` keeps all.

    Returns:
        One :class:`~mlxradiomics.Lesion` per kept lesion, largest first. The tuple is
        empty when no lesion reaches ``min_voxels``.

    Raises:
        ValueError: If the label is absent, a selection argument is not a positive
            integer, or the inputs or settings are invalid as in ``extract``.
    """
    options = settings or Settings()
    validate_pair(image, mask)
    options.validate(image.ndim)
    found = find_lesions(
        mask, label=options.label, min_voxels=min_voxels, max_lesions=max_lesions,
    )
    if spacing is None:
        warnings.warn(
            "Array extraction assumes 1 mm spacing on every axis. Pass spacing explicitly "
            "in NumPy axis order, or use extract_lesions_files to read physical geometry.",
            UserWarning, stacklevel=2,
        )
        spacing = (1.0,) * mask.ndim
    lesions: list[Lesion] = []
    for index in range(1, len(found.voxels) + 1):
        result = _extract_component(
            image, found, replace(options, label=index), transforms, spacing,
        )
        # The lesion was selected by its index in the lesion map; the record keeps the
        # caller's mask label.
        result.metadata["settings"]["label"] = options.label
        lesions.append(_lesion(found, index, result))
    return tuple(lesions)


def extract_lesions_files(
    image_path: str | os.PathLike[str],
    mask_path: str | os.PathLike[str],
    *,
    settings: Settings | None = None,
    image_settings: ImageSettings | None = None,
    transforms: TransformSettings | None = None,
    min_voxels: int = 1,
    max_lesions: int | None = None,
) -> tuple[Lesion, ...]:
    """Read an image and mask file and extract ROI features for each connected lesion.

    The pair is loaded and spatially processed once, as in
    :func:`~mlxradiomics.extract_files`. The label is then split on the processed grid,
    so ``voxels`` and the index bounds of each lesion refer to
    ``metadata["image_geometry"]``.

    Args:
        image_path: NIfTI or NRRD image.
        mask_path: NIfTI or NRRD integer label mask.
        settings: Feature selection and preprocessing; ``label`` selects the mask label.
        image_settings: Resampling, IBSI interpolation and mask-correction options.
        transforms: Derived images to compute; defaults to the original image only.
        min_voxels: Smallest lesion to extract, in voxels of the processed grid.
        max_lesions: Extract only this many of the largest lesions; ``None`` keeps all.

    Returns:
        One :class:`~mlxradiomics.Lesion` per kept lesion, largest first.

    Raises:
        ValueError: If a selection argument is not a positive integer, or the files,
            geometry, label or settings are invalid as in ``extract_files``.
        RuntimeError: If SimpleITK cannot read a supplied file.
    """
    validate_selection(min_voxels, max_lesions)
    options = settings or Settings()
    pair = load_image_pair(
        Path(image_path).expanduser(), Path(mask_path).expanduser(),
        settings=options, image_settings=image_settings,
    )
    found = find_lesions(
        pair.mask.array, label=options.label, min_voxels=min_voxels, max_lesions=max_lesions,
    )
    # Normalization and outlier removal already ran while loading, as in extract_files.
    extraction = replace(options, normalize=False, remove_outliers=None)
    lesions: list[Lesion] = []
    for index in range(1, len(found.voxels) + 1):
        result = _extract_component(
            pair.image.array, found, replace(extraction, label=index),
            transforms, pair.image.spacing,
        )
        metadata = file_metadata(
            result.metadata, pair.image, settings=options,
            source_geometry=pair.source_geometry,
            image_settings=image_settings or ImageSettings(),
        )
        lesions.append(_lesion(found, index, Result(result.features, metadata)))
    return tuple(lesions)
