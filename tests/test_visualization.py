"""Feature-map figures must preserve ROI membership, physical geometry and scaling."""

from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.image import AxesImage
from PIL import Image
from radiomics_reference.real_images import hcc_background, hcc_patch

from mlxradiomics.viz import plot_feature_maps


class _FigureWriter(Protocol):
    def savefig(self, path: Path, *, dpi: int) -> None: ...


def overlays(axes: list[Axes]) -> list[AxesImage]:
    return [ax.images[-1] for ax in axes if ax.images]


def test_masks_valid_zeros_nonfinite_and_physical_aspect_survive_export(tmp_path: Path) -> None:
    values = hcc_patch((2, 3))[0]
    values -= values[0, 0]
    values[1, 0], values[1, 1] = np.nan, np.inf
    mask = np.array([[True, True, False], [True, True, True]], dtype=np.bool_)
    figure = plot_feature_maps(
        {"Zero is a valid feature": values},
        mask=mask,
        spacing=(3, 2),
        cmap="viridis",
        alpha=1,
        percentiles=(0, 100),
        histograms=True,
    )
    artist = overlays(figure.axes)[0]
    pixels = artist.get_array()
    assert pixels is not None
    np.testing.assert_array_equal(
        np.ma.getmaskarray(pixels),
        [[False, False, True], [True, True, False]],
    )
    assert artist.get_extent() == [-1, 5, 4.5, -1.5]
    assert artist.get_clim() == (0, 5)
    assert artist.axes is not None
    assert artist.axes.get_aspect() == 1
    histogram = next(ax for ax in figure.axes if ax.get_ylabel() == "Voxels")
    assert histogram.get_title() == "Finite ROI · n=3"
    png = tmp_path / "masked.png"
    cast(_FigureWriter, figure).savefig(png, dpi=100)
    with Image.open(png) as raster:
        # Center of the valid zero must contain viridis purple, not the panel background.
        x, y = artist.axes.transData.transform((0, 0))
        pixel = raster.convert("RGB").getpixel((round(x), raster.height - round(y)))
        assert pixel == (68, 1, 84)


def test_constant_signed_and_single_slice_maps_have_defined_scales() -> None:
    constant = plot_feature_maps({"constant": (hcc_background((1, 2, 3)) * 0).astype(np.float32)})
    assert len(overlays(constant.axes)) == 3
    for artist in overlays(constant.axes):
        assert artist.get_clim() == (-0.5, 0.5)
    signed = hcc_patch((2, 2))[0] - 65
    figure = plot_feature_maps({"signed": signed}, scale="symlog", clim=(-100, 100))
    norm = overlays(figure.axes)[0].norm
    np.testing.assert_array_equal(norm(np.array([-100, 0, 100], dtype=np.float64)), [0, 0.5, 1])
    positive = plot_feature_maps(
        {"positive": hcc_patch((2, 2))[0]}, scale="log", clim=(1, 100)
    )
    np.testing.assert_array_equal(
        overlays(positive.axes)[0].norm(np.array([10], dtype=np.float64)),
        [0.5],
    )


def test_invalid_grids_and_log_values_are_rejected() -> None:
    values = hcc_patch((2, 3))[0] - 70
    with pytest.raises(ValueError, match="boolean array"):
        plot_feature_maps({"map": values}, mask=np.ones((2, 3), dtype=np.int32))
    with pytest.raises(ValueError, match="on the feature grid"):
        plot_feature_maps({"map": values}, image=hcc_patch((3, 2))[0].astype(np.float32))
    with pytest.raises(ValueError, match="positive finite"):
        plot_feature_maps({"map": values}, spacing=(0, 1))
    with pytest.raises(ValueError, match="no finite values"):
        plot_feature_maps({"map": values * np.nan})
    with pytest.raises(ValueError, match="strictly positive ROI"):
        plot_feature_maps({"map": values}, scale="log")
    with pytest.raises(ValueError, match="in-bounds integer"):
        plot_feature_maps({"map": values}, indices=cast(tuple[int, ...], (0.5, 1)))

