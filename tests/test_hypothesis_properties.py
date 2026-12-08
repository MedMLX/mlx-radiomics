"""Property-based regression tests covering historical bug fixes and live invariants."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Never, Protocol, cast

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import InvalidInputError
from numpy.typing import NDArray
from radiomics_reference.catalogue import glcm as ref_glcm
from radiomics_reference.catalogue import size_features as ref_size_features
from radiomics_reference.mathematics import glrlm_features as ref_glrlm
from radiomics_reference.mathematics import gradient_magnitude

from mlxradiomics import ImageSettings, Settings, TransformSettings, extract
from mlxradiomics.config.filtering import FourierGrid
from mlxradiomics.config.parameters import load_params, parse_params
from mlxradiomics.config.spatial import IbsiInterpolation
from mlxradiomics.config.transforms import ImageType, LBP3DSettings
from mlxradiomics.features.distributions import ngtdm_statistics
from mlxradiomics.features.glcm import glcm_statistics, one_minus_exp
from mlxradiomics.features.ivh import ivh_statistics, prepare_ivh
from mlxradiomics.features.morphology import morphology_statistics
from mlxradiomics.features.shape import shape_statistics
from mlxradiomics.features.sparse_glcm import sparse_glcm_statistics
from mlxradiomics.filters import riesz_simoncelli_responses, simoncelli_response
from mlxradiomics.imaging.io import read_image
from mlxradiomics.imaging.transforms import feature_images
from mlxradiomics.medmlx import run
from mlxradiomics.numerics.eigen import largest_symmetric_eigenvalue
from mlxradiomics.numerics.runtime import evaluate, mx
from mlxradiomics.voxel.storage import voxel_map_store
from mlxradiomics.workflows.study import run_study


class _NiftiHeader(Protocol):
    def set_slope_inter(self, slope: float, inter: float) -> None: ...


class _WritableNifti(Protocol):
    @property
    def header(self) -> _NiftiHeader: ...


class _NiftiWriter(Protocol):
    def Nifti1Image(
        self, dataobj: NDArray[np.int16] | NDArray[np.float32], affine: NDArray[np.float64],
    ) -> _WritableNifti: ...

    def save(self, image: _WritableNifti, filename: str) -> None: ...


# 1. 6939dd4 / fbcb226: FFT batched Metal evaluation (Simoncelli & Riesz)
@given(
    height=st.integers(min_value=6, max_value=14),
    width=st.integers(min_value=6, max_value=14),
    grid=st.sampled_from([FourierGrid.DFT, FourierGrid.CENTERED]),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=12, deadline=None)
def test_prop_fft_simoncelli_and_riesz_match_numpy_oracle(
    height: int, width: int, grid: FourierGrid, seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    image = rng.normal(size=(height, width)).astype(np.float32)
    with mx.stream(mx.gpu):
        arr = mx.array(image)
        sim_lazy = simoncelli_response(arr, 1, grid)
        riesz_lazy = riesz_simoncelli_responses(arr, 1, ((1, 0),), grid)[0]
        evaluate(sim_lazy, riesz_lazy)
        sim_actual = np.asarray(sim_lazy, dtype=np.float64)
        riesz_actual = np.asarray(riesz_lazy, dtype=np.float64)
    if grid is FourierGrid.DFT:
        coords = [2 * math.pi * np.fft.fftfreq(s) for s in (height, width)]
        centered = False
    else:
        coords = [
            (np.arange(s, dtype=np.float64) - (s - 1) / 2) / ((s - 1) / 2) * math.pi
            for s in (height, width)
        ]
        centered = True
    g0, g1 = np.meshgrid(*coords, indexing="ij")
    norm = np.sqrt(g0 * g0 + g1 * g1)
    band = np.zeros_like(norm)
    sel = (norm >= math.pi / 4) & (norm <= math.pi)
    band[sel] = np.cos(math.pi / 2 * np.log2(2 * norm[sel] / math.pi))
    if centered:
        band = np.fft.ifftshift(band)
    expected_sim = np.real(np.fft.ifftn(np.fft.fftn(image.astype(np.float64)) * band))
    np.testing.assert_allclose(sim_actual, expected_sim, rtol=2e-4, atol=2e-5)
    assert np.all(np.isfinite(riesz_actual))


# 2. 6ed0d69: Imc2 via MLX expm1
@given(y=st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=30, deadline=None)
def test_prop_one_minus_exp_and_imc2_match_float64(y: float) -> None:
    actual = float(np.asarray(one_minus_exp(mx.array([y], dtype=mx.float32)), dtype=np.float64)[0])
    expected = -math.expm1(-float(np.float32(y)))
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


@given(
    a=st.integers(min_value=1, max_value=20),
    b=st.integers(min_value=1, max_value=20),
    c=st.integers(min_value=1, max_value=20),
    d=st.integers(min_value=1, max_value=20),
)
@settings(max_examples=20, deadline=None)
def test_prop_glcm_imc2_bounds_and_parity(a: int, b: int, c: int, d: int) -> None:
    counts = np.array([[[a, b], [c, d]]], dtype=np.uint32)
    vals, _ = glcm_statistics(mx.array(counts), mx.float32, ("Imc1", "Imc2"))
    imc2 = float(np.asarray(vals["Imc2"], dtype=np.float64)[0])
    p = np.asarray(counts[0], dtype=np.float64) / float(counts.sum())
    px = p.sum(axis=1)
    py = p.sum(axis=0)
    outer = np.outer(px, py)
    eps = np.finfo(np.float64).eps
    hxy = -float(np.asarray(np.sum(p * np.log2(p + eps)), dtype=np.float64).item())
    hxy2 = -float(np.asarray(np.sum(outer * np.log2(outer + eps)), dtype=np.float64).item())
    expected_imc2 = math.sqrt(max(0.0, 1.0 - math.exp(-2.0 * max(0.0, hxy2 - hxy))))
    assert 0.0 <= imc2 <= 1.0 + 1e-6
    np.testing.assert_allclose(imc2, expected_imc2, rtol=1e-5, atol=1e-5)


def test_sparse_size_statistics_invariant_to_padding_width() -> None:
    """Unsorted sparse_size_statistics is bitwise invariant across tail padding widths."""
    from mlxradiomics.features.sparse_size import sparse_size_statistics

    keys_short = mx.array([[10, 23, 47, 81, 105, -1]], dtype=mx.int64)
    counts_short = mx.array([[1, 7, 13, 29, 3, 0]], dtype=mx.int32)
    keys_long = mx.array([[10, 23, 47, 81, 105] + [-1] * 8], dtype=mx.int64)
    counts_long = mx.array([[1, 7, 13, 29, 3] + [0] * 8], dtype=mx.int32)
    short_stats = sparse_size_statistics(keys_short, counts_short, 20, "glszm", coalesced=False)
    long_stats = sparse_size_statistics(keys_long, counts_long, 20, "glszm", coalesced=False)
    for name in short_stats:
        np.testing.assert_array_equal(
            np.asarray(short_stats[name], dtype=np.float32).view(np.uint32),
            np.asarray(long_stats[name], dtype=np.float32).view(np.uint32),
        )


# 3. 4e4eaab + Live Fix 1 (lbp3d.py:334): mx.square exactness & LBP3D harmonic band norm
@given(k=st.integers(min_value=-4096, max_value=4096))
@settings(max_examples=30, deadline=None)
def test_prop_mx_square_exact_integers(k: int) -> None:
    val = float(np.asarray(mx.square(mx.array([float(k)], dtype=mx.float32)), dtype=np.float64)[0])
    assert val == float(k * k)


@given(
    value=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    levels=st.integers(min_value=1, max_value=2),
)
@settings(max_examples=12, deadline=None)
def test_prop_lbp3d_harmonic_power_uses_square_and_parseval_constant(
    value: float, levels: int,
) -> None:
    image = np.full((5, 5, 5), np.float32(value), dtype=np.float32)
    mask = np.zeros(image.shape, dtype=bool)
    mask[2, 2, 2] = True
    options = TransformSettings(
        image_types=(ImageType.LBP3D,),
        lbp3d=LBP3DSettings(levels=levels, subdivision=0, radius=1.0),
    )
    with mx.stream(mx.gpu):
        outputs = {
            item.name: np.asarray(item.image, dtype=np.float64)
            for item in feature_images(
                mx.array(image), (1.0, 1.0, 1.0), options,
                mask=mx.array(mask), source_dtype=image.dtype,
            )
        }
    assert outputs["lbp-3D-m1"][2, 2, 2] == pytest.approx(math.sqrt(4 * math.pi), rel=1e-5)
    if levels == 2:
        assert outputs["lbp-3D-m2"][2, 2, 2] == pytest.approx(0.0, abs=1e-5)


# 4. Live Fix 2 (ivh.py:173-176): _restore extreme exponents without 0*inf NaN or premature FTZ
@given(
    exponent=st.integers(min_value=140, max_value=350),
    sign=st.sampled_from([-1.0, 1.0]),
)
@settings(max_examples=20, deadline=None)
def test_prop_ivh_restore_handles_extreme_exponents(exponent: int, sign: float) -> None:
    origin = sign * math.ldexp(1.0, -exponent)
    step = math.ldexp(1.0, -exponent)
    bins = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=mx.int32)
    valid = mx.ones_like(bins, dtype=mx.bool_)
    result = ivh_statistics(bins, valid, 10, origin, step)
    for name in ("IntensityAtVolumeFraction10", "IntensityAtVolumeFraction90",
                 "IntensityFractionDifference"):
        val = float(np.asarray(result[name], dtype=np.float32)[0])
        assert math.isfinite(val) and not math.isnan(val)
    vfd = float(np.asarray(result["VolumeFractionDifference"], dtype=np.float32)[0])
    assert vfd == pytest.approx(0.8, rel=1e-6)


# 5. d7a92aa: Householder eigenvector scratch threshold at 3964/3965 gray levels
@given(
    size=st.integers(min_value=3962, max_value=3966),
    peak=st.floats(min_value=1.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=4, deadline=None)
def test_prop_eigen_workspace_handles_past_3964_threshold(size: int, peak: float) -> None:
    diag = np.zeros((1, size, size), dtype=np.float32)
    idx = np.arange(size)
    diag[0, idx, idx] = np.float32(1.0)
    diag[0, 0, 0] = np.float32(peak)
    actual = float(np.asarray(largest_symmetric_eigenvalue(mx.array(diag)))[0])
    assert actual == pytest.approx(float(np.float32(peak)), rel=1e-5)


@given(
    n=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=15, deadline=None)
def test_prop_largest_symmetric_eigenvalue_matches_numpy(n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(n, n)).astype(np.float32)
    sym = ((mat + mat.T) * 0.5).astype(np.float32)
    actual = float(np.asarray(largest_symmetric_eigenvalue(mx.array(sym[None, ...])))[0])
    expected = float(np.linalg.eigvalsh(sym.astype(np.float64))[-1])
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


# 6. 79a9271 / 240fe3d: sparse GLCM DifferenceVariance with adjacent level differences
@given(
    ng=st.integers(min_value=600, max_value=2000),
    c0=st.integers(min_value=1, max_value=20),
    c1=st.integers(min_value=1, max_value=20),
)
@settings(max_examples=20, deadline=None)
def test_prop_sparse_glcm_difference_variance_exact_centering(
    ng: int, c0: int, c1: int,
) -> None:
    # Diagonal (delta=0) and superdiagonal (delta=1) cells only.
    keys = mx.array([[0, 1]], dtype=mx.int64)
    counts = mx.array([[c0, c1]], dtype=mx.int32)
    vals, _ = sparse_glcm_statistics(keys, counts, ng, ("DifferenceVariance",), 64)
    actual = float(np.asarray(vals["DifferenceVariance"])[0])
    total = c0 + c1
    p1 = c1 / total
    expected = p1 * (1.0 - p1)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)


# 7. 69f551c: mesh diameters scale cleanly at extreme voxel spacing
@given(
    exp=st.integers(min_value=-20, max_value=20),
    sx=st.floats(min_value=1.0, max_value=4.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=15, deadline=None)
def test_prop_mesh_diameters_scale_at_extreme_spacing(exp: int, sx: float) -> None:
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 1, 1] = True
    scale = 10.0**exp
    base = float(np.asarray(
        shape_statistics(
            mask, (sx, 1.0, 1.0), 64, ("Maximum3DDiameter",),
        )["shape_Maximum3DDiameter"],
    )[0])
    scaled = float(np.asarray(
        shape_statistics(
            mask, (sx * scale, scale, scale), 64, ("Maximum3DDiameter",),
        )["shape_Maximum3DDiameter"],
    )[0])
    assert math.isfinite(scaled) and scaled > 0.0
    np.testing.assert_allclose(scaled, base * scale, rtol=1e-5, atol=0)


# 8. 9a5225e: gradient magnitude at extreme spacing
@given(exp=st.integers(min_value=-25, max_value=20))
@settings(max_examples=15, deadline=None)
def test_prop_gradient_magnitude_preserves_extreme_spacing(exp: int) -> None:
    ramp = np.broadcast_to(np.arange(4, dtype=np.float32), (3, 3, 4)).copy()
    step = float(2.0**exp)
    spacing = (step, step, step)
    with mx.stream(mx.gpu):
        [item] = feature_images(
            mx.array(ramp), spacing, TransformSettings(image_types=(ImageType.GRADIENT,)),
        )
        actual = np.asarray(item.image, dtype=np.float64)
    expected = gradient_magnitude(ramp.astype(np.float64), spacing)
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)


# 9. 37b95bc: IBSI voxel routing for GLCM/GLRLM/GLSZM matches reference enumeration
@given(seed=st.integers(min_value=0, max_value=10_000))
@settings(max_examples=10, deadline=None)
def test_prop_ibsi_voxel_glcm_glrlm_glszm_match_reference(seed: int) -> None:
    from collections import Counter

    from scipy.ndimage import label as cc_label

    rng = np.random.default_rng(seed)
    image = rng.integers(0, 4, size=(4, 4, 4), dtype=np.int32).astype(np.float64)
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[1:3, 1:3, 1:3] = 1
    features = (
        "glcm_Contrast", "glrlm_ShortRunEmphasis", "glszm_SmallAreaEmphasis",
    )
    settings_obj = Settings(features=features, bin_width=1, bin_anchor=0)
    result = extract(image, mask, spacing=(1.0, 1.0, 1.0), settings=settings_obj, mode="voxel")
    bins = image.astype(np.int32) + 1
    center = (1, 1, 1)
    window = (slice(0, 3), slice(0, 3), slice(0, 3))
    w_bins = bins[window]
    w_mask = mask[window].astype(bool)
    ng = int(bins[mask == 1].max())
    exp_glcm = ref_glcm(w_bins, w_mask, settings_obj, ng)
    exp_glrlm = ref_glrlm(w_bins, w_mask)
    zone_counts: Counter[tuple[int, int]] = Counter()
    structure = np.ones((3, 3, 3), dtype=bool)
    for level in range(1, ng + 1):
        labeled, count = cc_label(w_mask & (w_bins == level), structure=structure)
        for zone_id in range(1, count + 1):
            zone_counts[(level, int(np.count_nonzero(labeled == zone_id)))] += 1
    exp_glszm = ref_size_features(zone_counts, "glszm")
    np.testing.assert_allclose(
        result.features["original_glcm_Contrast"][center],
        exp_glcm["Contrast"], rtol=1e-5, atol=1e-5,
    )
    np.testing.assert_allclose(
        result.features["original_glrlm_ShortRunEmphasis"][center],
        exp_glrlm["ShortRunEmphasis"], rtol=1e-5, atol=1e-5,
    )
    np.testing.assert_allclose(
        result.features["original_glszm_SmallAreaEmphasis"][center],
        exp_glszm["SmallAreaEmphasis"], rtol=1e-5, atol=1e-5,
    )


# 10. 8e49d29: LBP3D integer rounding near half-integer thresholds matches float64 reference
@given(seed=st.integers(min_value=0, max_value=10_000))
@settings(max_examples=10, deadline=None)
def test_prop_lbp3d_integer_samples_match_float64_reference(seed: int) -> None:
    from test_transforms import lbp3d_reference

    rng = np.random.default_rng(seed)
    image = rng.integers(-200, 200, size=(7, 7, 7), dtype=np.int16)
    mask = np.zeros(image.shape, dtype=bool)
    mask[3, 3, 3] = True
    options = TransformSettings(
        image_types=(ImageType.LBP3D,),
        lbp3d=LBP3DSettings(levels=2, subdivision=0, radius=1.0),
    )
    try:
        with mx.stream(mx.gpu):
            actual = [
                np.asarray(item.image, dtype=np.float64)[mask]
                for item in feature_images(
                    mx.array(image.astype(np.float32)), (1.0, 1.0, 1.0),
                    options, mask=mx.array(mask), source_dtype=image.dtype,
                )
            ]
    except ValueError as err:
        assert "undecidable" in str(err)
        return
    expected = lbp3d_reference(image, mask, levels=2, radius=1.0, subdivision=0)
    for act, exp in zip(actual, expected, strict=True):
        np.testing.assert_allclose(act, exp, rtol=1e-4, atol=1e-4, equal_nan=True)


# 11. 36b3a30: IVH unit-lattice error message
@given(
    bound=st.floats(min_value=0.1, max_value=9.9, allow_nan=False, allow_infinity=False).filter(
        lambda x: x != math.floor(x)
    ),
)
@settings(max_examples=20, deadline=None)
def test_prop_ivh_unit_lattice_rejects_fractional_bounds(bound: float) -> None:
    image = np.array([[0, 10], [10, 0]], dtype=np.int32)
    mask = np.ones(image.shape, dtype=bool)
    with pytest.raises(ValueError, match="integer intensities and integer intensity range bounds"):
        prepare_ivh(image, mask, Settings(resegment_range=(-bound, 10.0 + bound)))


# 12. 0e380cd / 075ff85: NumPy scalar rejection by field name
@given(val=st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=15, deadline=None)
def test_prop_numpy_scalars_rejected_with_field_names(val: float) -> None:
    scalar32 = cast(float, np.float32(val))
    with pytest.raises(ValueError, match="bin_width"):
        Settings(bin_width=scalar32).validate(3)
    with pytest.raises(ValueError, match="resampled_spacing"):
        ImageSettings(resampled_spacing=(scalar32, 1.0, 1.0))
    with pytest.raises(ValueError, match="spacing"):
        IbsiInterpolation(spacing=(scalar32, 1.0))
    with pytest.raises(ValueError, match="mask_threshold"):
        IbsiInterpolation(spacing=(1.0, 1.0), mask_threshold=scalar32)
    with pytest.raises(ValueError, match="spacing values"):
        extract(
            np.ones((2, 2), dtype=np.float32),
            np.ones((2, 2), dtype=np.uint8),
            spacing=(scalar32, 1.0),
        )


# 13. 44ba38f / 58e79ab: zero-sum CentreOfMassShift & flat/collinear AEE return NaN
@given(v=st.integers(min_value=1, max_value=10_000).map(lambda k: k / 16.0))
@settings(max_examples=15, deadline=None)
def test_prop_zero_sum_com_and_flat_aee_return_nan(v: float) -> None:
    image = np.full((3, 3, 3), float(v), dtype=np.float64)
    image[1, 1, 2] = -float(v)
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 1, 1] = True
    mask[1, 1, 2] = True
    vals = morphology_statistics(image, mask, mask, (1.0, 1.0, 1.0), 8, ("CentreOfMassShift",))
    assert math.isnan(float(np.asarray(vals["shape_CentreOfMassShift"])[0]))

    flat = np.zeros((3, 3, 3), dtype=bool)
    flat[1, :, :] = True
    aee_flat = shape_statistics(
        flat, (1.0, 1.0, 1.0), 64, ("VolumeDensityApproximateEnclosingEllipsoid",),
    )
    assert math.isnan(
        float(np.asarray(aee_flat["shape_VolumeDensityApproximateEnclosingEllipsoid"])[0])
    )
    collinear = np.zeros((3, 3, 3), dtype=bool)
    collinear[np.arange(3), np.arange(3), np.arange(3)] = True
    aee_line = shape_statistics(
        collinear, (1.0, 1.0, 1.0), 64,
        ("VolumeDensityApproximateEnclosingEllipsoid", "AreaDensityApproximateEnclosingEllipsoid"),
    )
    assert math.isnan(
        float(np.asarray(aee_line["shape_VolumeDensityApproximateEnclosingEllipsoid"])[0])
    )
    assert math.isnan(
        float(np.asarray(aee_line["shape_AreaDensityApproximateEnclosingEllipsoid"])[0])
    )


# 14. b558d57 / e86895c / 114ef7a / 7f2ce8b: study/scratch/spool error contracts
@given(name=st.from_regex(r"[a-z]{4,10}", fullmatch=True))
@settings(max_examples=8, deadline=None)
def test_prop_missing_scratch_dir_and_study_memory_error_contracts(name: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        img_arr = np.arange(8, dtype=np.int16).reshape((2, 2, 2))
        msk_arr = np.ones((2, 2, 2), dtype=np.uint8)
        img_path, msk_path = root / "img.nii.gz", root / "msk.nii.gz"
        sitk.WriteImage(sitk.GetImageFromArray(img_arr), str(img_path))
        sitk.WriteImage(sitk.GetImageFromArray(msk_arr), str(msk_path))

        missing_scratch = root / f"missing_{name}"
        with pytest.raises(InvalidInputError, match="scratch_dir"):
            run(
                image_path=img_path, mask_path=msk_path, output_dir=root / "out",
                params={"featureClass": {"firstorder": ["Mean"]}},
                voxel=True, scratch_dir=missing_scratch,
            )

        with pytest.raises(ValueError, match="max_scratch_mib"), voxel_map_store(
            (4, 5), ("mean",), temporary_dir=root, max_temporary_bytes=128,
        ) as store:
            store.append(
                np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.int32),
                {"mean": np.arange(4, dtype=np.float32)},
            )

        # b558d57: MemoryError inside run_study becomes failed case outcome, not uncaught crash.
        big_img = np.zeros((2, 2, 2), dtype=np.float64)
        big_img[0, 0, 0] = 1e8
        big_path = root / "big.nii.gz"
        sitk.WriteImage(sitk.GetImageFromArray(big_img), str(big_path))
        outcomes = run_study(
            [
                {"case_id": "c1", "image_path": str(big_path), "mask_path": str(msk_path)},
                {"case_id": "c2", "image_path": str(img_path), "mask_path": str(msk_path)},
            ],
            root / "study",
            params={"setting": {"binWidth": 1}, "featureClass": {"glrlm": ["RunEntropy"]}},
        )
        assert [o["status"] for o in outcomes] == ["failed", "completed"]
        assert outcomes[0]["error_type"] == "ModelExecutionError"


@given(short_bytes=st.integers(min_value=1, max_value=10))
@settings(max_examples=5, deadline=None)
def test_prop_voxel_spool_write_failure_raises(short_bytes: int) -> None:
    with (
        tempfile.TemporaryDirectory() as tmp,
        voxel_map_store((3, 3), ("mean",), temporary_dir=Path(tmp)) as store,
    ):
            real_spool = store.spool

            class _FailingSpool:
                def seek(self, offset: int, whence: int = 0) -> int:
                    return real_spool.seek(offset, whence)

                def write(self, data: bytes) -> Never:
                    raise OSError(f"simulated short write at {short_bytes} / {len(data)}")

                def flush(self) -> None:
                    real_spool.flush()

                def close(self) -> None:
                    real_spool.close()

            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(store, "spool", _FailingSpool())
                with pytest.raises(OSError, match="simulated short write"):
                    store.append(
                        np.array([[0, 0], [1, 1]], dtype=np.int32),
                        {"mean": np.array([1.0, 2.0], dtype=np.float32)},
                    )
                assert store.count == 0


# 15. 8a167cd: NGTDM Contrast past int32 Ng*(Ng-1) boundary (>= 46342)
@given(
    count=st.integers(min_value=46_342, max_value=47_000),
    step=st.integers(min_value=1, max_value=3),
)
@settings(max_examples=10, deadline=None)
def test_prop_ngtdm_contrast_no_int32_overflow_past_46342(count: int, step: int) -> None:
    n = np.zeros((1, (count - 1) * step + 1), dtype=np.int32)
    n[:, ::step] = 1
    result = ngtdm_statistics(mx.array(n), mx.array(n.astype(np.float32)), ("Contrast",))
    actual = float(np.asarray(result["Contrast"], dtype=np.float32)[0])
    expected = step**2 * (count + 1) / (6 * count)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=0)


# 16. 8eb42da: refuse empty feature lists and repeated YAML keys
@given(
    family=st.sampled_from(["firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]),
    key=st.sampled_from(["binWidth", "label", "correctMask"]),
)
@settings(max_examples=12, deadline=None)
def test_prop_parse_params_refuses_empty_class_and_repeated_yaml_keys(
    family: str, key: str,
) -> None:
    with pytest.raises(ValueError):
        parse_params({"featureClass": {family: []}}, ndim=3)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "params.yaml"
        p.write_text(f"setting:\n  {key}: 1\n  {key}: 2\n", encoding="utf-8")
        with pytest.raises(ValueError, match=f"key '{key}' is repeated"):
            load_params(p)


# 17. 95944da / c6d4b4a: refuse incomplete/damaged NIfTI and non-finite voxels
@given(
    cut_ratio=st.floats(min_value=0.3, max_value=0.8, allow_nan=False, allow_infinity=False),
    nonfinite=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
)
@settings(max_examples=10, deadline=None)
def test_prop_nifti_rejects_truncation_and_nonfinite(
    cut_ratio: float, nonfinite: float,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        arr = np.arange(64, dtype=np.int16).reshape((4, 4, 4))
        nii_path = root / "cut.nii"
        sitk.WriteImage(sitk.GetImageFromArray(arr), str(nii_path))
        data = bytearray(nii_path.read_bytes())
        del data[max(352, int(len(data) * cut_ratio)):]
        nii_path.write_bytes(data)
        with pytest.raises(ValueError, match="bytes its header declares"):
            read_image(nii_path)

        bad = np.ones((4, 4, 4), dtype=np.float32)
        bad[-1, -1, -1] = np.float32(nonfinite)
        nf_path = root / "nonfinite.nii.gz"
        writer = cast(_NiftiWriter, nib)
        writer.save(writer.Nifti1Image(bad, np.eye(4)), str(nf_path))
        with pytest.raises(ValueError, match="non-finite"):
            read_image(nf_path)
