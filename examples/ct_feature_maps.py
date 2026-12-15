"""Plot a single axial CT slice, its local mean and its local entropy.

    python examples/ct_feature_maps.py ct.nii.gz body.nii.gz ct-feature-maps.png

The README uses AMOS22 amos_0008, slice 80, with a body mask (the largest
connected region above -300 HU with holes filled). Both NIfTIs contain one
slice with square pixels. The plot shows only complete 11 × 11 neighborhoods.
Install the viz extra for the magma color scale.
"""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from matplotlib import colormaps
from numpy.typing import NDArray
from PIL import Image

from mlxradiomics import Settings, extract_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ct", type=Path)
    parser.add_argument("mask", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ct = sitk.ReadImage(str(args.ct))
    if ct.GetDimension() != 3 or ct.GetSize()[2] != 1 or ct.GetSpacing()[0] != ct.GetSpacing()[1]:
        raise ValueError("Expected one axial slice with square pixels.")
    settings = Settings(
        bin_width=10, kernel_radius=5, force2d_axis=0,
        features=("firstorder_Mean", "firstorder_Entropy"),
    )
    maps = extract_files(args.ct, args.mask, mode="voxel", settings=settings).features
    image = sitk.GetArrayFromImage(ct)[0].astype(np.float64)
    body = sitk.GetArrayFromImage(sitk.ReadImage(str(args.mask)))[0] == 1
    # Display only complete neighborhoods to exclude the table and partial edge kernels.
    radius = settings.kernel_radius
    size = 2 * radius + 1
    windows = np.lib.stride_tricks.sliding_window_view(body, (size, size))
    interior = np.pad(windows.all(axis=(-2, -1)), radius)
    y, x = np.nonzero(interior)
    if not y.size:
        raise ValueError(f"The body mask must contain a complete {size} × {size} neighborhood.")
    crop = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]

    def panel(
        values: NDArray[np.float64], palette: str, low: float, high: float,
    ) -> NDArray[np.uint8]:
        scaled = np.clip((values - low) / (high - low), 0, 1)
        rgb = np.asarray(colormaps[palette](scaled, bytes=True), dtype=np.uint8)[..., :3]
        rgb[~interior] = 0
        return np.pad(rgb[crop], ((14, 14), (14, 14), (0, 0)))

    entropy = maps["original_firstorder_Entropy"][0]
    low, high = np.percentile(entropy[interior], [2, 98])
    if low == high:
        raise ValueError("No entropy variation in the display range.")
    window = (-160, 240)
    panels = [
        panel(image, "gray", *window),
        panel(maps["original_firstorder_Mean"][0], "magma", *window),
        panel(entropy, "magma", float(low), float(high)),
    ]
    Image.fromarray(np.hstack(panels)).save(args.output)


if __name__ == "__main__":
    main()
