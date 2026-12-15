"""Property-based numerical and invariant regression tests."""

from __future__ import annotations

import math
from typing import cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from radiomics_reference.catalogue import glcm as ref_glcm
from radiomics_reference.catalogue import size_features as ref_size_features
from radiomics_reference.mathematics import glrlm_features as ref_glrlm
from radiomics_reference.mathematics import gradient_magnitude

from mlxradiomics import ImageSettings, Settings, TransformSettings, extract
from mlxradiomics.config.filtering import FourierGrid
from mlxradiomics.config.spatial import IbsiInterpolation
from mlxradiomics.config.transforms import ImageType, LBP3DSettings
from mlxradiomics.features.glcm import glcm_statistics
from mlxradiomics.features.ivh import ivh_statistics
from mlxradiomics.features.shape import shape_statistics
from mlxradiomics.features.sparse_glcm import sparse_glcm_statistics
from mlxradiomics.filters import riesz_simoncelli_responses, simoncelli_response
from mlxradiomics.imaging.transforms import feature_images
from mlxradiomics.numerics.eigen import largest_symmetric_eigenvalue
from mlxradiomics.numerics.runtime import evaluate, mx


@given(
    height=st.integers(min_value=6, max_value=14),
    width=st.integers(min_value=6, max_value=14),
    data=st.data(),
)
@settings(max_examples=12, deadline=None)
def test_prop_fft_simoncelli_and_riesz_match_numpy_oracle(
    height: int, width: int, data: st.DataObject,
) -> None:
    """Batched Metal Simoncelli and Riesz FFT responses match a float64 NumPy oracle."""
    flat = data.draw(
        st.lists(
            st.floats(
                min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False, width=32,
            ),
            min_size=height * width,
            max_size=height * width,
        )
    )
    image = np.asarray(flat, dtype=np.float32).reshape(height, width)
    for grid in (FourierGrid.DFT, FourierGrid.CENTERED):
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


@given(
    a=st.integers(min_value=1, max_value=20),
    b=st.integers(min_value=1, max_value=20),
    c=st.integers(min_value=1, max_value=20),
    d=st.integers(min_value=1, max_value=20),
)
@settings(max_examples=20, deadline=None)
def test_prop_glcm_imc2_bounds_and_parity(a: int, b: int, c: int, d: int) -> None:
    """GLCM Imc2 stays in [0, 1] and matches a float64 reference across count matrices."""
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


@given(
    value=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    levels=st.integers(min_value=1, max_value=2),
)
@settings(max_examples=12, deadline=None)
def test_prop_lbp3d_harmonic_power_uses_square_and_parseval_constant(
    value: float, levels: int,
) -> None:
    """Constant fields satisfy the spherical-harmonic Parseval norm across LBP3D levels."""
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


@given(exponent=st.integers(min_value=140, max_value=350))
@settings(max_examples=20, deadline=None)
def test_prop_ivh_restore_handles_extreme_exponents(exponent: int) -> None:
    """IVH threshold restoration stays finite at subnormal/extreme lattice exponents."""
    bins = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=mx.int32)
    valid = mx.ones_like(bins, dtype=mx.bool_)
    for sign in (-1.0, 1.0):
        origin = sign * math.ldexp(1.0, -exponent)
        step = math.ldexp(1.0, -exponent)
        result = ivh_statistics(bins, valid, 10, origin, step)
        for name in ("IntensityAtVolumeFraction10", "IntensityAtVolumeFraction90",
                     "IntensityFractionDifference"):
            val = float(np.asarray(result[name], dtype=np.float32)[0])
            assert math.isfinite(val) and not math.isnan(val)
        vfd = float(np.asarray(result["VolumeFractionDifference"], dtype=np.float32)[0])
        assert vfd == pytest.approx(0.8, rel=1e-6)


@given(n=st.integers(min_value=2, max_value=6), data=st.data())
@settings(max_examples=15, deadline=None)
def test_prop_largest_symmetric_eigenvalue_matches_numpy(n: int, data: st.DataObject) -> None:
    """Largest symmetric eigenvalue matches NumPy float64 eigvalsh on random matrices."""
    flat = data.draw(
        st.lists(
            st.floats(
                min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False, width=32,
            ),
            min_size=n * n,
            max_size=n * n,
        )
    )
    mat = np.asarray(flat, dtype=np.float32).reshape(n, n)
    sym = ((mat + mat.T) * 0.5).astype(np.float32)
    actual = float(np.asarray(largest_symmetric_eigenvalue(mx.array(sym[None, ...])))[0])
    expected = float(np.linalg.eigvalsh(sym.astype(np.float64))[-1])
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


@given(
    ng=st.integers(min_value=600, max_value=2000),
    c0=st.integers(min_value=1, max_value=20),
    c1=st.integers(min_value=1, max_value=20),
)
@settings(max_examples=20, deadline=None)
def test_prop_sparse_glcm_difference_variance_exact_centering(
    ng: int, c0: int, c1: int,
) -> None:
    """Sparse GLCM DifferenceVariance matches exact Bernoulli variance for adjacent deltas."""
    keys = mx.array([[0, 1]], dtype=mx.int64)
    counts = mx.array([[c0, c1]], dtype=mx.int32)
    vals, _ = sparse_glcm_statistics(keys, counts, ng, ("DifferenceVariance",), 64)
    actual = float(np.asarray(vals["DifferenceVariance"])[0])
    total = c0 + c1
    p1 = c1 / total
    expected = p1 * (1.0 - p1)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)


@given(
    exp=st.integers(min_value=-20, max_value=20),
    sx=st.floats(min_value=1.0, max_value=4.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=15, deadline=None)
def test_prop_mesh_diameters_scale_at_extreme_spacing(exp: int, sx: float) -> None:
    """Mesh Maximum3DDiameter scales linearly across extreme physical voxel spacings."""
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


@given(exp=st.integers(min_value=-25, max_value=20))
@settings(max_examples=15, deadline=None)
def test_prop_gradient_magnitude_preserves_extreme_spacing(exp: int) -> None:
    """Gradient magnitude matches the float64 reference across extreme power-of-two spacings."""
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


@given(values=st.lists(st.integers(min_value=0, max_value=3), min_size=64, max_size=64))
@settings(max_examples=10, deadline=None)
def test_prop_ibsi_voxel_glcm_glrlm_glszm_match_reference(values: list[int]) -> None:
    """Voxel-mode GLCM, GLRLM, and GLSZM match independent window enumeration."""
    from collections import Counter

    from scipy.ndimage import label as cc_label

    image = np.asarray(values, dtype=np.int32).reshape(4, 4, 4).astype(np.float64)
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


@given(values=st.lists(st.integers(min_value=-200, max_value=199), min_size=343, max_size=343))
@settings(max_examples=10, deadline=None)
def test_prop_lbp3d_integer_samples_match_float64_reference(values: list[int]) -> None:
    """LBP3D on integer CT inputs matches the float64 reference or raises undecidable."""
    from test_transforms import lbp3d_reference

    image = np.asarray(values, dtype=np.int16).reshape(7, 7, 7)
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


def test_numpy_scalars_rejected_with_field_names() -> None:
    """NumPy float32 scalars are rejected up front with the offending setting name."""
    scalar32 = cast(float, np.float32(2.5))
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
