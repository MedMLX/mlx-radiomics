<div align="center">

# Radiomics

Measure individual lesions and map how intensity and texture vary across a scan.

[![PyPI](https://img.shields.io/pypi/v/mlxradiomics)](https://pypi.org/project/mlxradiomics/)
[![Python](https://img.shields.io/pypi/pyversions/mlxradiomics)](https://pypi.org/project/mlxradiomics/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/mlx-radiomics.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/mlxradiomics/"><img src="https://raw.githubusercontent.com/MedMLX/mlx-radiomics/main/docs/ct-feature-maps.png" alt="The same abdominal CT slice shown in grayscale, as a local mean intensity map and as a local entropy map" width="100%"></a>

<sub>Abdominal CT (left), local mean in HU (center) and entropy in bits (right). [AMOS22](https://doi.org/10.5281/zenodo.7262581) case amos_0008 (Ji et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).</sub>

[Model guide](https://medmlx.org/models/mlxradiomics/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Python API](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/python-api.md) · [Feature catalog](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/features.md) · [Preprint](https://www.medrxiv.org/content/10.64898/2026.11.08.26367560v1)

</div>

| Input | Output |
| :--- | :--- |
| 2D or 3D image and an integer mask on the same grid | Feature values per region or lesion, or one NIfTI map per selected feature |

Choose from 200 features, including shape measurements. The default set includes 93 intensity and texture features. No model weights are required.

**Starting with a CT and no mask?** [Segment the liver and extract 93 features](https://medmlx.org/workflows/radiomics-gpu/) with MedMLX. For a series of scans, [save checkpoints and combine results in a CSV](https://medmlx.org/workflows/ct-cohort/).

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "mlxradiomics>=1.5.2"
```

| Extra | Adds |
| :--- | :--- |
| `mlxradiomics[lbp]` | LBP3D derived images |
| `mlxradiomics[viz]` | [Feature maps, overlays and histograms](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/visualization.md) in PNG, PDF or SVG |

For NumPy inputs, see [Getting started](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/getting-started.md). To install from a source checkout, run `uv sync --locked --no-dev` from the repository root.

## Run

Measure mean intensity and entropy across the region labeled `1`, then save both voxel maps.

```python
from mlxradiomics import Settings, export_files, extract_files

image, mask = "image.nii.gz", "mask.nii.gz"
settings = Settings(
    label=1, bin_width=10, kernel_radius=5,
    features=("firstorder_Mean", "firstorder_Entropy"),
)

roi = extract_files(image, mask, settings=settings)
print(roi.features["original_firstorder_Mean"])

saved = export_files(image, mask, "out", settings=settings)
print(saved.maps["original_firstorder_Entropy"])
```

Each voxel value summarizes a neighborhood centered on that voxel.
The [CT example](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/examples/ct_feature_maps.py) uses a single axial slice, 10 HU bins and 11 × 11 neighborhoods.
Brighter colors indicate higher values within each map.

### Inputs and outputs

| Task | NumPy arrays | NIfTI or NRRD files | Result |
| :--- | :--- | :--- | :--- |
| Whole region | `extract` | `extract_files` | One float per feature |
| Multiple regions | `extract_regions` | `extract_regions_files` | One result per mask label |
| [Connected lesions](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/python-api.md#connected-lesions) | `extract_lesions` | `extract_lesions_files` | One result per lesion, largest first |
| Maps in memory | `extract` | `extract_files` | With `mode="voxel"`, one NumPy array per feature |
| Maps on disk | `export` | `export_files` | `features.json` and float32 NIfTI maps under `maps/` |

- **Geometry.** Files preserve the processed image grid. For arrays, pass `spacing` in millimeters in NumPy axis order. Omitted spacing defaults to 1 mm with a warning. Array exports use zero origin and identity direction.
- **Precision.** Feature calculations use float32. In-memory maps default to float64 storage. Pass `map_dtype="float32"` to halve storage.
- **Large studies.** Use [streaming batches](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/python-api.md#streaming-voxel-batches) or [multi-case studies](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/python-api.md#multi-case-studies). `extract_lazy` and `extract_lazy_files` read one map at a time ([guide](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/python-api.md)).

### Feature selection

Select individual names or pass a family to `list_features`. To list features available
for 3D voxel maps, use `list_features(mode="voxel", ndim=3)`.

```python
from mlxradiomics import Settings, list_features

settings = Settings(features=list_features("firstorder", "glcm"))
```

The [catalog](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/features.md#catalog) includes all 116 non-deprecated PyRadiomics features.
Shape features require explicit selection.

| Family | Count | Modes |
| --- | ---: | --- |
| `firstorder` | 21 | ROI, voxel |
| `intensityhistogram` | 23 | ROI, voxel |
| `glcm` | 26 | ROI, voxel |
| `gldm` (NGLDM) | 17 | ROI, voxel |
| `ngtdm` | 5 | ROI, voxel |
| `glrlm` | 16 | ROI, voxel |
| `glszm` | 16 | ROI, voxel |
| `gldzm` | 16 | ROI, voxel |
| `ivh` | 7 | ROI, voxel |
| `localintensity` | 2 | 3D ROI |
| `shape` | 32 | 3D ROI |
| `momentinvariant` | 10 | 3D ROI |
| `shape2D` | 9 | 2D ROI, or one slice of a 3D ROI |

### Parameter files

The [file runner](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/runner.md) accepts PyRadiomics settings as a dictionary
(`params`) or a YAML file (`params_path`). Supply one or the other.
The [parameter guide](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/parameters.md) lists supported filters and options.

```yaml
setting:
  label: 1
  binWidth: 10
  kernelRadius: 5
imageType:
  Original: {}
featureClass:
  firstorder: [Mean, Entropy]
```

[IBSI conventions](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/docs/guide/python-api.md#conventions) apply by default, including
when you load a PyRadiomics file. Unsupported keys, image types and per-image overrides
raise `InvalidInputError`.

### Limits

- Shape, local intensity and moment invariants describe whole regions. Local intensity and moment invariants require 3D input.
- Undefined values are NaN and overflow yields infinity. Use NiBabel to preserve NaNs in saved maps. SimpleITK reads them as zero.
- Detached inputs such as `.nhdr` require a new output directory even with `overwrite=True`.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `mlxradiomics` from an MCP client.

For the CLI and MCP server, install the `vision` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[vision,mcp]>=0.17.0"
medmlx doctor mlxradiomics
medmlx describe mlxradiomics
```

Inspect the region features in `outputs/cli-features/features.csv` and the extraction settings in `outputs/cli-features/features.json`.

```sh
medmlx run mlxradiomics image_path=image.nii.gz mask_path=mask.nii.gz \
  output_dir=outputs/cli-features
```

The MCP tool `run_model` accepts the same inputs as the Python file runner.

```python
from mlxradiomics.medmlx import run

result = run(image_path="image.nii.gz", mask_path="mask.nii.gz", output_dir="features")
print(result["outputs"]["features_table"])
```

| Mode | Files |
| :--- | :--- |
| Region (default) | `outputs["features"]` points to `features.json` and `outputs["features_table"]` to `features.csv` |
| `voxel=True` | `outputs["features"]` points to `features.json`. Each feature has a float32 NIfTI map under `maps/`, zero outside the region. This mode omits `features_table`. |

Use `describe_model` to see the arguments and `check_run` to validate a specific request. Start extraction with `run_model` and track it with `get_job`.

## License

[Apache-2.0](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/LICENSE). The [third-party notices](https://github.com/MedMLX/mlx-radiomics/blob/v1.5.2/THIRD_PARTY_NOTICES.md) include CC BY 4.0 attribution for adapted IBSI manifest definitions.
