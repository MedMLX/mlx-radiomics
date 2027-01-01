# Parameter files

The runner, studies and {func}`~mlxradiomics.config.parameters.parse_params`
accept PyRadiomics-style settings as a mapping or a YAML file. The supported
sections are `setting`, `imageType` and `featureClass`. Unsupported keys, image
types and per-image overrides are rejected, not ignored.

Mapping keys must be strings at every level. Numeric settings require numbers;
YAML `true` and `false` are accepted only for boolean settings.

```yaml
setting:
  binWidth: 25
  label: 1
  resampledPixelSpacing: [1.0, 1.0, 1.0]
  interpolator: sitkLinear
  padDistance: 1
imageType:
  Original: {}
  Wavelet:
    level: 1
featureClass:
  firstorder: [Mean, Entropy]
  glcm: [Contrast, JointEntropy]
```

`resampledPixelSpacing` uses ITK x-first order, as in PyRadiomics. The Python
`ImageSettings.resampled_spacing` uses NumPy axis order instead.

## Image types

Use the image type as the key and put its overrides in the mapping below it.
An empty mapping (`{}`) selects the defaults when the filter has no required inputs.

| Image type | Accepted overrides |
| --- | --- |
| `Original`, `Square`, `SquareRoot`, `Logarithm`, `Exponential`, `Gradient`, `LBP2D`, `LBP3D` | None |
| `Wavelet` | `wavelet`, `level`, `start_level` |
| `LoG` | `sigma` (required), `kernel`, `cutoff`, `padding`, `constant`, `planar` |
| `Mean` | `support`, `padding`, `constant`, `planar` |
| `Laws` | `kernel`, `padding`, `constant`, `pooling`, `energy_distance` |
| `Gabor` | `sigma` (required), `wavelength` (required), `theta` (required), `gamma`, `response`, `pooling`, `slice_axis`, `padding`, `constant` |
| `SeparableWavelet` | `wavelet`, `bands` (required), `level`, `padding`, `constant`, `pooling`, `planar` |
| `Simoncelli` (alias `NonseparableWavelet`) | `levels`, `padding`, `grid`, `planar` |
| `Riesz` | `base`, `orders` (required), `log_sigma` (required for LoG), `log_cutoff`, `simoncelli_levels`, `padding`, `constant`, `grid`, `steering`, `tensor_sigma` |

Configure gradient and LBP under `setting` with `gradientUseSpacing`, `lbp2DRadius`,
`lbp2DSamples`, `lbp2DMethod`, `force2Ddimension`, `lbp3DLevels`,
`lbp3DIcosphereRadius` and `lbp3DIcosphereSubdivision`.

{mod}`mlxradiomics.config.transforms` documents the typed filter options. See
[Conventions](python-api.md#conventions) for the corresponding definition settings.

The default recursive LoG requires 3D input, at least four samples per axis,
and a sigma-to-spacing ratio of at most 200. LBP3D requires 3D input and a masked
kernel. It accepts 8-bit and 16-bit integer inputs and floating-point inputs that
pass the source-precision checks. For integer inputs, samples near a rounding
threshold are evaluated in float64. An exact tie raises `ValueError`.

## From Python

```python
from mlxradiomics.config.parameters import load_params, parse_params

parsed = parse_params(load_params("params.yaml"), ndim=3)
parsed.settings, parsed.image_settings, parsed.transforms
```

The three parsed objects can be passed straight to
{func}`~mlxradiomics.extract_files` and {func}`~mlxradiomics.export_files`.

## Differences from PyRadiomics

Defaults follow IBSI; [Conventions](python-api.md#conventions) lists the settings
that select another definition. These differences from PyRadiomics 3.0.1 hold
under every setting:

| Area | mlxradiomics | PyRadiomics |
| --- | --- | --- |
| GLRLM on a thin or sparse ROI | All 13 directions (4 in 2D), as IBSI defines them | Drops each direction in which no line holds two ROI voxels: the thin axis of a one-voxel-thick ROI, and some in-plane or diagonal directions of ROIs of a few voxels. Every GLRLM feature then differs when a kept direction has a run longer than one voxel |
| `Wavelet` with `level: 2` or `start_level: 1` | Stationary transform with filters dilated per level, as `pywt.swtn(level=2)` | Applies the level-1 filters again without dilation; `wavelet2-*` values differ, level 1 agrees |
| `MeshVolume`, `SurfaceArea` and features derived from them | Closed marching-cubes mesh | Mesh left open at some voxel configurations; values differed by up to 0.2% on the ROIs tested, more on ROIs of a few voxels |
| GLCM `MCC` with one occupied gray level in the ROI or in one direction's matrix | NaN; an undefined direction is left out of the direction mean | 1 for the whole ROI; 0 for one direction, averaged with the others. Values differ on ROIs of a few voxels and in voxel maps with small kernels |
| Skewness and kurtosis of a constant ROI that is not integer-valued, such as the `logarithm` image of a flat region | 0 | 1: the mean misses the constant by one ulp, so the zero-variance check does not apply |
| LBP3D `lbp-3D-m<k>` images | Norm of the degree k−1 spherical-harmonic band, each icosphere vertex weighted by its solid angle | Unweighted vertex sums scale every level by (N/4π)^1.5 for N vertices, 6.11 at the default subdivision. Polar and azimuth angles reach `scipy.special.sph_harm` swapped, so `m2` and higher are not spherical-harmonic bands. On HCC CT ROIs `m1` is 6.1 and `m2` about 13 times the mlxradiomics value; `lbp-3D-k` agrees |
| Resampled integer images | Resampled intensities stay floating point | Cast back to the input pixel type, which truncates an int16 CT |
| Relative resegmentation (`resegmentMode: relative`) with a negative ROI maximum | Bounds are scaled by the maximum, then ordered; a two-bound range keeps the voxels between them | Scales the sorted fractions, so the bounds swap and a two-bound range raises `ValueError` |
| Resegmentation that retains one ROI voxel in ROI mode | Accepted; features are computed on that voxel | Raises `ValueError` at one or fewer retained voxels |
| NGTDM at a ROI voxel with no ROI neighbor | Excluded from the occurrence counts and differences, as IBSI defines | Counted in the occurrence count with a zero difference |
| Voxel maps with `maskedKernel: false` | Gray levels are discretized over the whole image | Crops the image to the ROI bounding box plus `kernelRadius` first and discretizes that crop, so gray-level indices and the features that use them differ |
| LoG image names | `sigma: [1]` names the image `log-sigma-1-0-mm-3D` | `log-sigma-1-mm-3D`; `sigma: [1.0]` gives the same name in both |
