# Real-image reference tests

Tests run on the converted HCC-TACE-Seg HCC_063 contrast CT, liver mask and
tumor mask. They skip when those files are absent.

| File | Default location | Override |
| --- | --- | --- |
| CT | `~/.cache/medmlx/test-data/hcc_063_ct.nii.gz` | `MEDMLX_TEST_CT` |
| Liver mask | `~/.cache/medmlx/test-data/hcc_063_liver.nii.gz` | `MEDMLX_TEST_MASK` |
| Tumor mask | `~/.cache/medmlx/test-data/hcc_063_tumor.nii.gz` | `MEDMLX_TEST_TUMOR` |

The reference helper checks shape, affine and CT spacing before use.

How the cases are built:

- **File I/O:** source crops on controlled grids exercise spacing, orientation,
  encoding and restoration.
- **Geometry stress:** source crops are resized with nearest neighbors when a
  controlled grid exceeds the source scan.
- **Numerical stress:** declared intensity scales or targeted corruptions
  applied to source pixels.
- **Constant fields:** use the scan's stored background.
- **IBSI operators:** CT is expressed in 512-HU units to retain their
  unit-scale error bounds.
- **Fourier:** measured CT profile harmonics.
- **Mathematical controls:** contingency tables, rotation matrices, label
  selections and precision operands stay explicit.
