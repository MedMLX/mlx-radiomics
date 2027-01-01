# Release notes

## 1.6.0

IBSI resampling no longer adds a grid cell when the computed extent exceeds a whole voxel by 0.001 voxel or less. Recompute features for affected grids before combining results across versions.

## 1.5.2

Makes the first extraction from each new scan much faster when it covers many organs.

### Highlights
- **Many organs in seconds.** The 93 default features for 63 organs in one abdominal CT now take 1–3 s instead of 21–28 s on an M5 Max, with identical values. Earlier versions recompiled GPU code for nearly every organ size.

### Upgrade notes
- **Removed `symmetric_eigenvalues`.** This internal helper in `mlxradiomics.numerics.eigen` was unused. Feature extraction does not need it.

## 1.5.1

Fixes failed and slow shape features on large ROIs.

### Fixes
- **Large ROIs no longer fail.** Requesting Moran's I or Geary's C on an ROI above about one million voxels stopped the whole extraction. They now work at any size, but time grows with the square of the voxel count: 7.2 s for two million voxels on an M5 Max.
- **Maximum diameters of large ROIs are fast.** On a 3.9-million-vertex fat mask from a chest CT, the four diameters take 2.3 s instead of 92 s on an M5 Max, with identical values.
- **Problems reported before loading.** Invalid ROI and voxel settings are caught before extraction.

### Upgrade notes
- **Removed internal shape helpers.** `steering_matrices`, `minimum_volume_ellipsoid_axes`, `oriented_bounding_box_measures` and `mvee_semi_axes` are gone. The extraction API is the supported way to get these features.

## 1.5.0

Adds multi-region ROI extraction with shared image preparation, adds Python 3.14 support, and keeps MedMLX model discovery from initializing Metal.

### Highlights
- **Extract multiple regions in one pass.** `extract_regions`, `extract_regions_files`, and `mlxradiomics.medmlx.extract_regions` read the image and mask once and share whole-image normalization, mask correction, and IBSI image interpolation across labels. Each label's result matches an independent single-label run.
- **Python 3.14 support.** Installs and runs on Python 3.13 and 3.14.

### Fixes
- **Model discovery no longer imports MLX.** Importing `mlxradiomics.medmlx` to list available MedMLX models now defers loading MLX and Metal until an extraction runs.
- **Uppercase NIfTI files run full validation.** `.NII` and `.NII.GZ` inputs now pass through the same finite-value and file-integrity checks as lowercase NIfTI files.
- **Large batches of short rows no longer overflow Metal dispatch.** Reduction kernels now handle arbitrary row widths without failing on wide batches, and empty sums return cleanly.

## 1.4.0

Adds lazy voxel-map extraction, fixes wavelet and Laws features on cropped regions, and returns NaN for first-order ratios with a zero denominator.

### Highlights
- **Read voxel maps one at a time.** `extract_lazy` and `extract_lazy_files` extract the features once and build each float32 map when it is read. Reading 24 maps of a chest CT peaked at 0.9 GB instead of 3.2 GB on an M5 Max.
- **One loaded extractor for a cohort.** `load_model` serves every case of a MedMLX cohort in one worker, with features identical to one-shot `run`.

### Fixes
- **Wavelet and Laws features on a cropped region.** Wavelet extraction failed when a crop window had an open-ended bound, and Laws filters ignored the window.

### Upgrade notes
- **First-order ratios with a zero denominator now return NaN instead of infinity.** This affects `firstorder_CoefficientOfVariation` and `firstorder_QuartileCoefficientOfDispersion`, for example on an ROI with mean 0. Check for NaN where you tested for infinity.
- Requires [`medmlx-core` 0.3.8](https://github.com/MedMLX/medmlx/releases/tag/core-v0.3.8). Works with any MLX 0.32 release from 0.32.5 and any SimpleITK 2 release from 2.5.6, instead of only those exact versions.

## 1.3.0

Adds 3D moment-invariant features, per-lesion ROI extraction, and numerical fixes for high gray-level counts and float32 powers.

### Highlights
- **Ten 3D moment-invariant features.** The new `momentinvariant` family adds five shape and five intensity ROI features matching PySERA, bringing the feature catalog to 200 names.
- **Per-lesion ROI feature extraction.** Extract features for each connected lesion of a mask label with `extract_lesions` or `extract_lesions_files`, ordered largest first, and get the corresponding label map with `label_lesions`.

### Fixes
- **GLCM `MCC` works above 3,964 gray levels.** High gray-level ROIs no longer fail when the eigensolver exceeds Metal threadgroup memory.
- **LBP2D honors `force2Ddimension` with `force2D` off.** LBP2D previously defaulted to axis 0 in this case; from Python, select the plane with `LBP2DSettings.axis`.
- **More accurate float32 integer powers.** First-order, histogram, texture, LBP3D kurtosis, gradient magnitude, Square, and Riesz calculations now multiply instead of calling Metal's power function, so affected values can change in their last digits.
- **Corrected GLCM `Imc2` calculation.** Uses the fixed GPU `expm1` in MLX 0.32.5; values can change in their last digits.

### Upgrade notes
- **Removed `FFT_AVAILABLE` and `FFT_DISABLED_REASON`.** Remove checks for these constants from `mlxradiomics.filters` before selecting Simoncelli or Riesz filters.
- Requires MLX 0.32.5 (supports both Simoncelli and Riesz filters).

## 1.2.1

Enables Simoncelli and Riesz filtering, including both Riesz bases and steered variants. 1.2.0 refused both filters with `ValueError` due to a batched Metal FFT bug in MLX 0.32.4; 1.2.1 updates the requirement to [MLX 0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5) for the fix.

## 1.2.0

Speeds up voxel-map and ROI radiomics extraction by up to 168.6×, cuts peak memory for large derived images, and hardens input validation and texture arithmetic.

### Performance

Warm extraction times on an Apple M5 Max:

| Workload | 1.1.0 | 1.2.0 | Speedup |
| --- | ---: | ---: | ---: |
| HCC tumor, two unmasked voxel maps | 2,059.1 ms | 12.2 ms | 168.6× |
| HCC tumor crop, Laws energy and two ROI statistics | 600.7 ms | 26.0 ms | 23.1× |
| HCC liver crop, six radius-one texture maps | 334.1 ms | 48.1 ms | 6.94× |
| LUNG1 tumor, 107 ROI features | 130.4 ms | 19.5 ms | 6.67× |
| HCC tumor, 107 ROI features | 44.1 ms | 12.7 ms | 3.46× |
| HCC liver, 107 ROI features | 229.9 ms | 115.0 ms | 2.00× |
| HCC tumor crop, three radius-two texture maps | 29.0 ms | 25.2 ms | 1.15× |

LoG, Laws, and separable wavelet filters also need less memory. Three wavelet bands on a full HCC CT add 4.63 GiB to peak process memory instead of 21.11 GiB. Inputs and methods are in the [technical notes](https://github.com/MedMLX/mlx-radiomics/blob/v1.2.0/docs/technical.md#120-extraction-timings).

### Fixes
- **Incomplete NIfTI inputs raise `ValueError`.** Files shorter than their header declares and compressed files with a damaged gzip stream now fail immediately.
- **Invalid parameters fail before extraction.** Empty `featureClass` lists, repeated YAML keys, and unsupported NumPy scalar types now name the offending field or key, and IVH errors state the integer intensity and range-bound requirements.
- **Export and study runs preserve completed work on error.** Failed scratch writes raise `OSError` naming `scratch_dir` or `max_scratch_mib`. If a case exceeds the ROI working-memory budget, `run_study` records the failure and continues.
- **Undefined shape features return NaN.** `shape_CentreOfMassShift` with a zero intensity sum and approximate enclosing ellipsoid densities for rank-deficient ROIs now return NaN.
- **Texture arithmetic handles large gray-level counts.** NGTDM contrast no longer overflows at 46,342 or more occupied gray levels. Texture variances and ROI GLCM `MCC` can change in their last digits.
- **LBP3D resolves near-threshold samples in integer CT and MR ROIs.** Samples near a rounding boundary evaluate in float64 with SciPy, while exact ties still raise `ValueError`.

## 1.1.0

Adds float32 voxel-map storage, cuts input memory and multi-label study I/O, and moves runner outputs to the shared `medmlx-core` 0.3 `RunResult` contract.

### Highlights
- **Half-size float32 voxel maps.** Pass `map_dtype="float32"` to `extract` or `extract_files` in voxel mode to cut storage in half with the same values, special values, and zero background (default remains float64).
- **Lower peak memory when reading NIfTI inputs.** Input validation no longer loads the full scaled volume at once, cutting peak RSS from 179 MB to 82 MB in source validation over three image and mask pairs.
- **Skips unused buffers on non-texture selections.** Shape, raw first-order, local intensity, and IVH extractions no longer allocate an all-zero int32 volume.
- **Faster multi-label studies.** `run_study` reads each case's image and mask once and reuses them for every label of that case.

### Upgrade notes
- **Runner outputs move to `RunResult`.** `run` (now also importable from `mlxradiomics`) returns a `medmlx_core.outputs.RunResult` with role-keyed outputs, artifacts, and details instead of `files`. `run_study` rows make the same switch (both `outputs` and `artifacts` are `None` for a failed case):

```diff
-result["files"]["features_json"]
+result["outputs"]["features"]
-result["files"]["features_csv"]
+result["outputs"]["features_table"]
-result["files"]["maps"][name]
+result["outputs"][name]
```

- **Renamed scratch-directory options.** `temporary_dir` and `max_temporary_mib` are now `scratch_dir` and `max_scratch_mib`. The rename applies to `run`, `export`, `export_files`, and `run_study`:

```diff
-export_files(..., voxel=True, temporary_dir="/Volumes/fast", max_temporary_mib=4096)
+export_files(..., voxel=True, scratch_dir="/Volumes/fast", max_scratch_mib=4096)
```

- Requires `medmlx-core>=0.3,<0.4` (up from `>=0.2.6,<0.3`).

## 1.0.1

Updates the README and getting-started install command to `uv pip install "mlxradiomics>=1.0.1"`. There are no code changes, so 1.0.0 users do not need to upgrade.

## 1.0.0

First stable release of `mlxradiomics`, extracting 190 radiomics features and voxel maps on Apple Silicon with native MLX using IBSI definitions by default. Supports array and NIfTI/NRRD inputs, derived image filters, configurable conventions, and a MedMLX runner, with optional figure export via the `viz` extra. Simoncelli and Riesz filters are unavailable in 1.0.0.

### Install

```sh
uv pip install mlxradiomics
```

See the [README](https://github.com/MedMLX/mlx-radiomics/blob/v1.0.0/README.md), [Python guide](https://github.com/MedMLX/mlx-radiomics/blob/v1.0.0/docs/guide/python-api.md#conventions), [runner guide](https://github.com/MedMLX/mlx-radiomics/blob/v1.0.0/docs/guide/runner.md), and [Limits](https://github.com/MedMLX/mlx-radiomics/blob/v1.0.0/docs/guide/limits.md).
