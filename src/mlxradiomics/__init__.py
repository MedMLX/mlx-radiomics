"""Radiomics on Apple Silicon: extract features or export voxel maps.

``extract`` and ``export`` accept aligned NumPy arrays. Their ``*_files``
counterparts read NIfTI/NRRD image and mask files and preserve physical geometry.
Both extraction routes return ``Result``; both exporters return ``MapExport``.
``extract_lesions`` and ``extract_lesions_files`` return one ``Lesion`` per connected
lesion of the mask label.

Importing or listing this namespace does not initialize MLX or SimpleITK.
Low-level image/filter operations live in their respective modules; MedMLX and
multi-case workflows are available through ``mlxradiomics.medmlx`` and
``mlxradiomics.workflows.study``.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import version
from typing import TYPE_CHECKING, cast

from mlxradiomics.config.settings import FEATURES, Settings, list_features

if TYPE_CHECKING:
    from mlxradiomics.config.spatial import IbsiInterpolation as IbsiInterpolation
    from mlxradiomics.config.spatial import ImageSettings as ImageSettings
    from mlxradiomics.config.spatial import Interpolator as Interpolator
    from mlxradiomics.config.transforms import ImageType as ImageType
    from mlxradiomics.config.transforms import TransformSettings as TransformSettings
    from mlxradiomics.contracts.results import Lesion as Lesion
    from mlxradiomics.contracts.results import MapExport as MapExport
    from mlxradiomics.contracts.results import Result as Result
    from mlxradiomics.contracts.types import VoxelSink as VoxelSink
    from mlxradiomics.contracts.types import VoxelSinkFactory as VoxelSinkFactory
    from mlxradiomics.imaging.lesions import label_lesions as label_lesions
    from mlxradiomics.medmlx import run as run
    from mlxradiomics.workflows.exporting import export as export
    from mlxradiomics.workflows.exporting import export_files as export_files
    from mlxradiomics.workflows.extraction import extract as extract
    from mlxradiomics.workflows.extraction import extract_files as extract_files
    from mlxradiomics.workflows.lazy import extract_lazy as extract_lazy
    from mlxradiomics.workflows.lazy import extract_lazy_files as extract_lazy_files
    from mlxradiomics.workflows.lesions import extract_lesions as extract_lesions
    from mlxradiomics.workflows.lesions import extract_lesions_files as extract_lesions_files
    from mlxradiomics.workflows.regions import extract_regions as extract_regions
    from mlxradiomics.workflows.regions import extract_regions_files as extract_regions_files

__version__ = version("mlxradiomics")

__all__ = [
    "FEATURES",
    "IbsiInterpolation",
    "ImageSettings",
    "ImageType",
    "Interpolator",
    "Lesion",
    "MapExport",
    "Result",
    "Settings",
    "TransformSettings",
    "VoxelSink",
    "VoxelSinkFactory",
    "__version__",
    "export",
    "export_files",
    "extract",
    "extract_files",
    "extract_lazy",
    "extract_lazy_files",
    "extract_lesions",
    "extract_lesions_files",
    "extract_regions",
    "extract_regions_files",
    "label_lesions",
    "list_features",
    "run",
]

_EXPORT_MODULES = {
    "ImageSettings": "config.spatial",
    "TransformSettings": "config.transforms",
    "ImageType": "config.transforms",
    "Interpolator": "config.spatial",
    "IbsiInterpolation": "config.spatial",
    "Result": "contracts.results",
    "Lesion": "contracts.results",
    "MapExport": "contracts.results",
    "VoxelSink": "contracts.types",
    "VoxelSinkFactory": "contracts.types",
    "extract": "workflows.extraction",
    "extract_files": "workflows.extraction",
    "extract_lazy": "workflows.lazy",
    "extract_lazy_files": "workflows.lazy",
    "extract_lesions": "workflows.lesions",
    "extract_lesions_files": "workflows.lesions",
    "extract_regions": "workflows.regions",
    "extract_regions_files": "workflows.regions",
    "label_lesions": "imaging.lesions",
    "export": "workflows.exporting",
    "export_files": "workflows.exporting",
    "run": "medmlx",
}


def __getattr__(name: str) -> object:
    """Resolve a public API name on first access."""
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = cast(object, getattr(import_module(f"mlxradiomics.{module}"), name))
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the public API without loading the modules behind lazy names."""
    return sorted(__all__)
