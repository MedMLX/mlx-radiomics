"""MedMLX declaration and end-to-end runner for radiomics extraction.

Reads one NIfTI/NRRD image and label mask, optionally resamples or corrects the mask,
computes the requested original and derived images on Metal, and writes a features JSON
(plus CSV in ROI mode, or one NIfTI map per feature in voxel mode).
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.files import input_file
from medmlx_core.outputs import Artifact, artifact
from medmlx_core.outputs import RunResult as _RunResult

from mlxradiomics.config.parameters import ExtractionParameters, load_params, parse_params
from mlxradiomics.config.settings import Settings
from mlxradiomics.config.spatial import ImageSettings
from mlxradiomics.config.transforms import TransformSettings
from mlxradiomics.config.validation import require_labels
from mlxradiomics.contracts.types import (
    ImageGeometryPayload,
    RegionReport,
    RunDetails,
)
from mlxradiomics.imaging.io import Volume

if TYPE_CHECKING:
    from mlxradiomics.imaging.spatial import LoadedCase

# Registered through the ``medmlx.models`` entry point in pyproject.toml; MedMLX
# calls ``run`` with an image path, mask path and output directory.
MODEL: ModelDeclaration = {
    "id": "mlxradiomics",
    "requires_weights": False,
    "label": "Radiomics feature extraction on Metal",
    "task": "feature-extraction",
    "run": "mlxradiomics.medmlx:run",
    "cohort": "mlxradiomics.medmlx:load_model",
    "validate_arguments": "mlxradiomics.medmlx:validate_arguments",
    # Approximate GPU memory in GB for the default ROI features of one organ: a whole
    # liver (715,158 voxels of a 512x512x99 CT) peaks at 153 MiB of MLX memory.
    "peak_memory_gb": 0.2,
    "summary": (
        "ROI and voxel radiomics features for one image and label mask on "
        "Apple Silicon using native MLX."
    ),
    "example_arguments": {
        "image_path": "ct.nii.gz",
        "mask_path": "mask.nii.gz",
        "output_dir": "radiomics_out",
    },
}


# Paths by role, their MedMLX descriptions and metadata from :func:`run`.
#
# ``outputs`` names each file by role: ``features``, ``features_table`` when
# written, and one role per map named by its feature. ``artifacts`` describes every
# ``outputs`` role.
type RunResult = _RunResult[RunDetails]


def _load_parameters(
    params: Mapping[str, object] | None,
    params_path: str | os.PathLike[str] | None,
    label: int | None,
    ndim: int,
) -> ExtractionParameters:
    """Resolve ``params`` or ``params_path`` into validated extraction parameters.

    With neither, native defaults are used. ``label`` overrides the parameter
    file's label. Invalid input raises ``InvalidInputError``.
    """
    if params is not None and params_path is not None:
        raise InvalidInputError("pass only one of params or params_path")
    try:
        source = (
            load_params(input_file("params_path", params_path)) if params_path is not None
            else params
        )
        result = (
            parse_params(source, ndim=ndim) if source is not None
            else ExtractionParameters(Settings(), ImageSettings(), TransformSettings())
        )
        if label is not None:
            settings = dataclasses.replace(result.settings, label=label)
            settings.validate(ndim)
            result = dataclasses.replace(result, settings=settings)
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    return result


def _scalar_field_artifact(
    *, processed: Volume, source: ImageGeometryPayload | None,
) -> Artifact:
    """Describe a voxel map on the input grid only when every geometry field matches.

    A cropped or resampled map is still physically positioned by its NIfTI affine, but it
    is no longer an array over the input volume's voxel grid. Such a map uses
    ``image_physical`` and omits ``grid_of``, which must name an input argument sharing the
    output grid. The run metadata keeps ``source_geometry`` for input provenance.
    """
    matches_input = source is not None and (
        tuple(processed.array.shape) == tuple(source["shape"])
        and tuple(processed.spacing) == tuple(source["spacing"])
        and tuple(processed.origin) == tuple(source["origin"])
        and tuple(processed.direction) == tuple(source["direction"])
    )
    if matches_input:
        return artifact(kind="scalar_field", coordinate_space="image_voxel", grid_of="image_path")
    return artifact(kind="scalar_field", coordinate_space="image_physical")


def validate_arguments(
    *,
    params: Mapping[str, object] | None = None,
    params_path: str | os.PathLike[str] | None = None,
    voxel: bool = False,
    overwrite: bool = False,
    scratch_dir: str | os.PathLike[str] | None = None,
    max_scratch_mib: int | None = None,
    **_: object,
) -> None:
    """Validate scalar extraction arguments without touching the filesystem."""
    if type(overwrite) is not bool:
        raise InvalidInputError("overwrite must be a boolean")
    if type(voxel) is not bool:  # JSON callers can send "false", which is truthy
        raise InvalidInputError("voxel must be a boolean")
    if max_scratch_mib is not None and (
        type(max_scratch_mib) is not int or max_scratch_mib <= 0
    ):
        raise InvalidInputError("max_scratch_mib must be a positive integer")
    if not voxel and (scratch_dir is not None or max_scratch_mib is not None):
        raise InvalidInputError("scratch_dir and max_scratch_mib require voxel=True")
    if params is not None and params_path is not None:
        raise InvalidInputError("pass only one of params or params_path")


def run(
    *,
    image_path: str | os.PathLike[str],
    mask_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    params: Mapping[str, object] | None = None,
    params_path: str | os.PathLike[str] | None = None,
    label: int | None = None,
    voxel: bool = False,
    overwrite: bool = False,
    scratch_dir: str | os.PathLike[str] | None = None,
    max_scratch_mib: int | None = None,
) -> RunResult:
    """Extract radiomics features from one NIfTI/NRRD image and label mask.

    File I/O dependencies are included. No model weights or checkpoint directory are used.
    To extract several cases in one process, use :func:`load_model`.

    Args:
        image_path: 2D/3D ``.nii``, ``.nii.gz``, or ``.nrrd``/``.nhdr`` image.
        mask_path: An integer label mask. A geometry mismatch is refused unless the params
            enable ``correctMask`` or ``resampledPixelSpacing``.
        output_dir: Directory for the outputs; created if missing.
        params: A PyRadiomics-style params mapping (``setting``, ``featureClass`` and
            ``imageType`` sections); see :func:`mlxradiomics.config.parameters.parse_params`.
            Mutually exclusive with ``params_path``.
        params_path: A YAML file holding the same mapping.
        label: Optional mask-label override. ``None`` keeps the label from ``params`` or
            ``params_path``, or uses ``1`` if neither supplies a label.
        voxel: Boolean; extract one feature map per voxel instead of one value per feature.
            Evaluated ROI batches are spooled to one temporary file; one disk-backed
            float32 map at a time is expanded and written. Temporary files are removed
            on failure or success. Disk use grows with ROI size, feature count and image
            types.
        scratch_dir: Existing directory for voxel scratch; None uses the system default.
            Publication staging remains on the output filesystem for atomic renames.
        max_scratch_mib: Positive integer cap for logical voxel scratch (compact spool
            plus one dense float32 grid), in MiB. Checked before extraction and each batch.
            This excludes staged/final outputs and is not an RSS cap. Output filesystem
            capacity is admitted separately with a conservative staging estimate.
        overwrite: Boolean permission to replace existing outputs instead of refusing;
            outputs that alias the supplied image, mask or params paths are refused.
            Outputs that alias one another or are symbolic links are also refused.
            One run owns the output directory through extraction and publication;
            overlapping calls fail before extraction. Private staging files are
            published only after all writes finish. A publication failure restores
            replaced files and removes new outputs. An operating-system lock releases
            when the process exits; abrupt process termination can leave staging files.
            Readers may observe individual replacements during publication.
            Existing outputs are never replaced for detached NRRD inputs, because they
            may alias a referenced data file. Paired NIfTI/Analyze inputs are rejected.

    Returns:
        ``outputs`` maps roles to paths and ``artifacts`` describes them.
        ``outputs["features"]`` points to a
        metadata-plus-values (ROI) or metadata-plus-map-paths (voxel) JSON file. ROI mode
        also writes ``features_table`` (CSV); voxel mode also writes one float32 NIfTI per feature
        and image type at ``<output_dir>/maps/<prefix>_<feature>.nii.gz``, reusing the
        processed image geometry (zero outside the ROI, with nonfinite values possible
        inside). A map's artifact uses ``coordinate_space="image_voxel"`` and
        ``grid_of="image_path"`` only when the processed grid exactly matches the input's
        shape, spacing, origin and direction. After a crop or resampling it uses
        ``image_physical`` with no ``grid_of``, and ``source_geometry`` in the execution
        metadata records the input grid. Feature keys carry the image-type prefix, for
        example ``original_<family>_<Name>`` or ``wavelet-LLH_<family>_<Name>``. Spacing is
        in mm. Undefined or overflowed ROI scalars can be NaN or infinite. Report schema 2
        encodes them as the strings ``"NaN"``, ``"Infinity"`` and ``"-Infinity"``;
        finite values remain JSON numbers. The same encoding applies to metadata.

    Raises:
        InvalidInputError: An input file is missing, unreadable or invalid, image/mask
            geometry disagrees without correction, params are invalid, an output aliases
            a supplied input, ``voxel`` is not a boolean, or outputs exist and ``overwrite``
            is false or is not a boolean.
        ModelExecutionError: Extraction itself failed, including when a selected ROI count
            buffer exceeds the working-memory budget or a host allocation fails.
    """
    from mlxradiomics.imaging.spatial import LoadedCase

    return extract_case(
        LoadedCase(Path(image_path).expanduser(), Path(mask_path).expanduser()),
        output_dir=output_dir, params=params, params_path=params_path, label=label,
        voxel=voxel, overwrite=overwrite, scratch_dir=scratch_dir,
        max_scratch_mib=max_scratch_mib,
    )


class RadiomicsModel:
    """Serial radiomics extractions in one process until :meth:`close`.

    There are no weights to keep. The model keeps MLX imported and its compiled
    Metal kernels warm across cases, which a one-shot run in a new process
    recompiles every time; each :meth:`run` call has the one-shot :func:`run`
    contract, and MLX's buffer cache is cleared after each call.
    """

    def __init__(self) -> None:
        """Import MLX, raising ``MissingDependencyError`` without a Metal GPU."""
        from medmlx_core.runtime import import_mlx

        self._mx = import_mlx()
        self._open = True

    def run(
        self,
        *,
        image_path: str | os.PathLike[str],
        mask_path: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        params: Mapping[str, object] | None = None,
        params_path: str | os.PathLike[str] | None = None,
        label: int | None = None,
        voxel: bool = False,
        overwrite: bool = False,
        scratch_dir: str | os.PathLike[str] | None = None,
        max_scratch_mib: int | None = None,
    ) -> RunResult:
        """Extract features for one image and mask; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        if not self._open:
            raise RuntimeError("Radiomics model is closed")
        try:
            return run(
                image_path=image_path, mask_path=mask_path, output_dir=output_dir,
                params=params, params_path=params_path, label=label, voxel=voxel,
                overwrite=overwrite, scratch_dir=scratch_dir, max_scratch_mib=max_scratch_mib,
            )
        finally:
            # Return this case's freed buffers before the next case.
            self._mx.clear_cache()

    def close(self) -> None:
        """Clear MLX's buffer cache; later :meth:`run` calls raise ``RuntimeError``."""
        self._open = False
        self._mx.clear_cache()

    def __enter__(self) -> RadiomicsModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model() -> RadiomicsModel:
    """Prepare one process for several extractions, or for a MedMLX cohort.

    Close the returned model, or use it as a context manager, when done.
    """
    return RadiomicsModel()


def extract_case(
    case: LoadedCase,
    *,
    output_dir: str | os.PathLike[str],
    params: Mapping[str, object] | None = None,
    params_path: str | os.PathLike[str] | None = None,
    label: int | None = None,
    voxel: bool = False,
    overwrite: bool = False,
    scratch_dir: str | os.PathLike[str] | None = None,
    max_scratch_mib: int | None = None,
) -> RunResult:
    """Extract one label of a loaded case with the ordinary publication contract."""
    validate_arguments(
        params=params,
        params_path=params_path,
        voxel=voxel,
        overwrite=overwrite,
        scratch_dir=scratch_dir,
        max_scratch_mib=max_scratch_mib,
    )

    source_image, source_mask = case.image_path, case.mask_path
    try:
        # Parse dimension-dependent parameters before the one full validated image read.
        dimension = case.dimension()
    except (ValueError, RuntimeError, OSError, EOFError) as error:
        # SimpleITK raises RuntimeError, and gzip OSError or EOFError, for unreadable files.
        raise InvalidInputError(str(error)) from error
    parameters = _load_parameters(params, params_path, label, dimension)
    settings = parameters.settings
    transforms = parameters.transforms
    from mlxradiomics.imaging.spatial import prepare_image_pair
    from mlxradiomics.workflows.reporting import publish_report

    try:
        pair = prepare_image_pair(
            *case.volumes(), settings=settings,
            image_settings=parameters.image_settings,
        )
    except (ValueError, RuntimeError, OSError, EOFError) as error:
        raise InvalidInputError(str(error)) from error
    except MemoryError as error:
        raise ModelExecutionError(f"mlxradiomics extraction failed: {error}") from error
    processed = pair.image
    inputs = (
        source_image,
        source_mask,
        *((Path(params_path).expanduser(),) if params_path is not None else ()),
    )
    extraction = dataclasses.replace(settings, normalize=False, remove_outliers=None)
    saved = publish_report(
        processed.array, pair.mask.array, output_dir=output_dir, settings=extraction,
        transforms=transforms, reference=processed, inputs=inputs,
        source_geometry=pair.source_geometry, image_settings=parameters.image_settings,
        overwrite=overwrite, temporary_dir=scratch_dir, max_temporary_mib=max_scratch_mib,
        metadata_settings=settings, voxel=voxel,
        input_volumes=(source_image, source_mask),
    )
    outputs = {"features": saved.report.as_posix()}
    artifacts = {"features": artifact(kind="report", coordinate_space="not_applicable")}
    if saved.table is not None:
        outputs["features_table"] = saved.table.as_posix()
        artifacts["features_table"] = artifact(
            kind="measurement", coordinate_space="not_applicable",
        )
    # Feature names have an image-type prefix, so they cannot collide with the report roles.
    for name, path in saved.maps.items():
        outputs[name] = path.as_posix()
        artifacts[name] = _scalar_field_artifact(processed=processed, source=pair.source_geometry)
    return {
        "outputs": outputs,
        "artifacts": artifacts,
        "details": saved.details,
    }


def extract_regions(
    *,
    image_path: str | os.PathLike[str],
    mask_path: str | os.PathLike[str],
    labels: Sequence[int],
    params: Mapping[str, object] | None = None,
    params_path: str | os.PathLike[str] | None = None,
) -> dict[int, RegionReport]:
    """Extract schema-2 ROI reports for several labels of one image and mask.

    Reads the image and mask once, shares whole-image spatial preparation across labels,
    and returns one strict JSON-safe schema-2 ROI report per label without writing
    intermediate files. Each returned report matches the ``features.json`` written by an
    independent single-label :func:`run` call for that label.

    Args:
        image_path: 2D/3D ``.nii``, ``.nii.gz``, or ``.nrrd``/``.nhdr`` image.
        mask_path: Integer label mask aligned to ``image_path`` (or resampled/corrected
            according to ``params`` / ``params_path``).
        labels: Nonempty sequence of unique positive integer mask labels to extract.
        params: Optional PyRadiomics-style parameter mapping. Mutually exclusive with
            ``params_path``. Each requested label overrides ``setting.label``.
        params_path: Optional YAML file holding the same parameter mapping.

    Returns:
        Mapping from each requested label (in caller order) to its schema-2 ROI report.

    Raises:
        InvalidInputError: Invalid labels, parameters, image/mask files, geometry or
            missing/removed labels.
        ModelExecutionError: Extraction itself failed, including ROI working-memory
            refusals or non-scalar ROI outputs.
    """
    try:
        selected = require_labels(labels)
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    if params is not None and params_path is not None:
        raise InvalidInputError("pass only one of params or params_path")

    from mlxradiomics.imaging.spatial import LoadedCase, iter_prepared_pairs
    from mlxradiomics.workflows.regions import extract_prepared_region
    from mlxradiomics.workflows.reporting import roi_report

    case = LoadedCase(Path(image_path).expanduser(), Path(mask_path).expanduser())
    try:
        dimension = case.dimension()
    except (ValueError, RuntimeError, OSError, EOFError) as error:
        raise InvalidInputError(str(error)) from error
    parameters = _load_parameters(params, params_path, None, dimension)
    try:
        source, mask = case.volumes()
        pairs = iter_prepared_pairs(
            source, mask, selected,
            settings=parameters.settings, image_settings=parameters.image_settings,
        )
    except (ValueError, RuntimeError, OSError, EOFError) as error:
        raise InvalidInputError(str(error)) from error
    except MemoryError as error:
        raise ModelExecutionError(f"mlxradiomics extraction failed: {error}") from error

    reports: dict[int, RegionReport] = {}
    while True:
        try:
            label, pair = next(pairs)
        except StopIteration:
            break
        except (ValueError, RuntimeError, OSError, EOFError) as error:
            raise InvalidInputError(str(error)) from error
        except MemoryError as error:
            raise ModelExecutionError(f"mlxradiomics extraction failed: {error}") from error
        label_settings = dataclasses.replace(parameters.settings, label=label)
        try:
            result = extract_prepared_region(
                pair,
                settings=label_settings,
                image_settings=parameters.image_settings,
                transforms=parameters.transforms,
            )
        except ValueError as error:
            raise InvalidInputError(str(error)) from error
        except (RuntimeError, ImportError, MemoryError) as error:
            raise ModelExecutionError(f"mlxradiomics extraction failed: {error}") from error
        reports[label] = roi_report(result.features, result.metadata)
    return reports
