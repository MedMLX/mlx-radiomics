# Development environment

On macOS arm64, install Python 3.13, [uv](https://docs.astral.sh/uv/) and the
Xcode Command Line Tools, then run from the repository root:

```bash
make env
make qa
make test TESTS=tests/test_preprocessing.py
```

`make env` synchronizes `uv.lock` into `.venv`. QA and tests call the provisioned
Python directly; pass `PYTHON=/path/to/python` to use another existing environment.
`make qa` runs Ruff and Pyright over source, tests and examples. Runtime pins
live in `pyproject.toml`. Independent mathematical checks in the tests use NumPy,
SciPy, scikit-image, PyWavelets and SimpleITK.

The development group and the optional `lbp` extra pin different SciPy releases,
so install the extra with `UV_PROJECT_ENVIRONMENT=.venv-lbp uv sync --locked --no-dev --extra lbp`.
Run LBP3D analyses with `.venv-lbp/bin/python`.

## Official IBSI benchmarks

Use a dedicated cache directory for the public IBSI data. Run these commands
from the repository root, setting `IBSI_DATA` to that directory.

```bash
.venv/bin/python -m scripts.check_ibsi --data "$IBSI_DATA" --download
make ibsi IBSI_DATA="$IBSI_DATA"
```

The first command downloads missing inputs from pinned IBSI revisions, checks
the IBSI 1 workbook checksum, and runs both benchmarks. The Make target reuses
the cached files offline. The runner checks the IBSI 1 digital phantom and CT
configurations A–E, plus IBSI 2 phantom maps and CT feature values. It prints
any tolerance failures and exits nonzero. Simoncelli uses the centered Fourier
grid.

## Source layout

The package root contains only `__init__.py` (the public API), `medmlx.py`
(the MedMLX runner) and `py.typed`. Implementations are grouped by the work
they perform:

| Path under `src/mlxradiomics/` | Responsibility |
| --- | --- |
| `config/` | Host-only feature, spatial and per-filter settings; enums, wavelet coefficients and parameter parsing |
| `contracts/` | Extraction/export results, host arrays, streaming protocols and JSON/report types |
| `imaging/` | Volume I/O, physical grids, host input preparation and derived-image planning |
| `workflows/` | Extraction orchestration, ROI and derived-image preparation, shared report writing, publication and studies |
| `features/` | Feature formulas, source admission, texture matrices and aggregation; `first_order.py` and `glcm.py` own their respective statistics |
| `features/geometry/` | Mesh construction, covariance, diameters, convex hulls, bounding boxes and ellipsoids |
| `filters/` | Spatial convolution, sampled LoG, guarded spectral filters, LBP and recursive Gaussian implementations |
| `numerics/` | Shared numerical primitives, explicit MLX execution and Metal-call protocols |
| `voxel/` | Batch scheduling/extraction, neighborhood gathering, fused GLCM/texture kernels and bounded map storage |
| `viz/` | CPU display composition and Matplotlib feature-map figure export |

Where to start reading:

- **Entry points:** `mlxradiomics.extract` (arrays) and
  `mlxradiomics.extract_files` (files), both in `workflows/extraction.py`.
- **Flow:** `workflows/engine.py` admits the original image, then
  `workflows/roi.py` or `voxel/extraction.py` computes. Follow the selected
  feature family from there.
- **Derived images:** `workflows/derived.py` owns derived-image sampling and
  source-precision preparation.
- **Reports:** Python export and the MedMLX adapter both use
  `workflows/reporting.py` for map streaming and atomic report writing.
- **Results:** `contracts/results.py` defines the common extraction and
  map-export results. `contracts/metadata.py` keeps the serialized report
  fields stable independently of the Python configuration structure.
- **Numerics:** shared primitives live in `numerics/`. Family-specific kernels
  stay beside their formulas.
- **Data tables:** the docs build reads the [IBSI manifest](../docs/ibsi-features.json).
  The mesh table is beside `features/geometry/mesh.py`. The wavelet table lives
  in `imaging/` and is read by the host-only `config/wavelets.py`.

All imports are absolute. Ruff enforces this with `TID252` and
`ban-relative-imports = "all"`.
