"""Shared test helpers: convention-set settings."""

from dataclasses import replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from mlxradiomics.config.settings import Settings
from mlxradiomics.contracts.types import HostArray
from mlxradiomics.features.shape import shape_statistics
from mlxradiomics.imaging.preprocessing import Prepared, discretize_prepared, prepare_sampled_input
from mlxradiomics.numerics.runtime import mx

# Named convention sets exercised by parametrized tests; "ibsi" is the Settings default.
# "pyradiomics" selects the non-default value of each convention-dependent Settings field.
type Conventions = Literal["pyradiomics", "ibsi"]


def prepare(image: HostArray, mask: HostArray, settings: Settings, *, voxel: bool) -> Prepared:
    """Prepare and discretize sampled voxels for host-discretization tests."""
    data, selected = prepare_sampled_input(image, mask, settings, voxel=voxel)
    return discretize_prepared(data, selected, settings)


def settings_for(conventions: Conventions, **fields: object) -> Settings:
    """Settings with ``fields`` under one named convention set (IBSI = the defaults)."""
    if conventions == "ibsi":
        return replace(Settings(), **fields)
    # The non-default option for every convention-dependent public Settings field.
    return replace(Settings(
        covariance_divisor="n", ellipsoid_area="exact", kurtosis="raw",
        zero_variance_moments="nan", ngtdm_singular_cases="unadjusted",
        neighborhood_support="distances", bin_origin="zero-lattice", constant_roi_bin="middle",
        mask_extrapolation="nearest", spline_boundary="mirror",
    ), **fields)


def convention_shape_statistics(
    conventions: Conventions, mask: NDArray[np.bool_], spacing: tuple[float, ...],
    names: tuple[str, ...],
) -> dict[str, mx.array]:
    """Run ``shape_statistics`` with the shape conventions of one named convention set."""
    settings = settings_for(conventions)
    return shape_statistics(
        mask, spacing, 64, names, covariance_divisor=settings.covariance_divisor,
        ellipsoid_area=settings.ellipsoid_area,
    )
