# Technical notes

Extraction timings for the optimized builds against the 1.1.0 wheel. Voxel
maps gain the most (up to 190×), ROI features gain 2× to 6.7× and NIfTI and
wavelet workloads about 1.3×.

## Measurement setup

Each comparison runs the published 1.1.0 wheel against the newer build in
fresh processes. Times are warm medians over six paired rounds, and speedup is
the 1.1.0 time divided by the newer time.

| | 1.2.0 timings | M1 Max and M5 Max timings |
| --- | --- | --- |
| Newer build | 1.2.0 runtime | `8575200` (1.1.0 wheel is `b58783c`) |
| Mac | M5 Max | M1 Max and M5 Max |
| Software | Python 3.13.17, MLX 0.32.4, SciPy 1.16.3 | Python 3.13.17, MLX 0.32.4, medmlx-core 0.3.0, SciPy 1.18.1, TF32 disabled |
| Data | HCC-TACE-Seg HCC_063 contrast CT with liver and tumor annotations; NSCLC-Radiomics LUNG1-001 CT and tumor mask; MSD Task04 Hippocampus case 001, label 1 | IBSI chest CT radiomics phantom and its 125,256-voxel tumor mask |
| Timed work | Preprocessing and completed extraction; NIfTI rows include file decoding | `extract_files`, including file loading; three timed calls for ROI workloads and one for voxel workloads after the first call |

Memory is the additional physical footprint above the process footprint after
input setup.

## 1.2.0 extraction timings

| Workload | 1.1.0 (ms) | 1.2.0 (ms) | Speedup |
| --- | ---: | ---: | ---: |
| HCC tumor, two unmasked voxel maps | 2,059.1 | 12.2 | 168.6× |
| HCC tumor crop, Laws energy and two ROI statistics | 600.7 | 26.0 | 23.1× |
| HCC liver crop, six radius-one texture maps | 334.1 | 48.1 | 6.94× |
| LUNG1 tumor, 107 ROI features | 130.4 | 19.5 | 6.67× |
| Hippocampus, 107 ROI features | 33.5 | 6.0 | 5.61× |
| HCC tumor, 107 ROI features | 44.1 | 12.7 | 3.46× |
| HCC liver, 107 ROI features | 229.9 | 115.0 | 2.00× |
| HCC tumor crop, three radius-two zone and dependence maps | 29.0 | 25.2 | 1.15× |
| HCC tumor NIfTI, first-order mean | 204.3 | 158.1 | 1.29× |
| Full HCC CT, three separable wavelet bands | 580.6 | 455.3 | 1.28× |

- **Unmasked maps:** GLCM contrast and first-order mean on a 192 × 256 × 48
  crop containing the 18,114-voxel tumor. Additional peak memory was
  21.11 GiB in 1.1.0 and 4.63 GiB in 1.2.0.
- **Liver texture maps:** added 94.9 MiB in 1.1.0 and 163.3 MiB in 1.2.0.
- **Wavelet case:** Haar LLL, HLH and HHH bands with first-order mean and
  variance.
- **Parity:** across 25 paired workloads, 16 matched exactly and nine matched
  within `atol=2e-6` and `rtol=2e-5`.
- **Latency:** warm latency improved in 23. Timing differences for recursive
  LoG and normalization with resegmentation were inconclusive.
- **LBP3D:** the 1.1.0 wheel rejected the tested integer crop at a rounding
  threshold. The 1.2.0 runtime completed it in 9.26 ms warm.

## Timings on M1 Max and M5 Max

| Workload | M1 Max before → after (ms) | Speedup | M5 Max before → after (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Default ROI, 93 features | 307.9 → 292.5 | 1.05× (inconclusive) | 131.8 → 125.1 | 1.05× |
| Filtered ROI, four image types | 586.2 → 442.1 | 1.33× | 227.2 → 199.8 | 1.14× |
| Four streamed voxel maps, radius 1 | 18,093.0 → 95.3 | 189.8× | 9,411.6 → 59.9 | 157.2× |
| 32 streamed run and zone maps, radius 2 | 23,209.3 → 837.4 | 27.7× | 11,534.5 → 199.3 | 57.9× |

- **Filtered ROI:** mean, entropy, GLCM contrast and GLCM MCC from the
  original, gradient, mean-filtered and LoG images (2 mm sigma).
- **Radius 1:** first-order mean and 10th percentile, GLCM contrast and GLRLM
  run entropy.
- **Radius 2:** all GLRLM and GLSZM features.
- **Voxel workloads:** 64 MiB scratch budget.

ROI values were identical on both Macs. Streamed voxel coordinates and values
passed parity checks at `atol=2e-7` and `rtol=2e-6`.
