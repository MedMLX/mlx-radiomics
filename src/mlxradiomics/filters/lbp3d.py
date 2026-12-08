"""3-D spherical-harmonic LBP (PyRadiomics ``lbp-3D``): host coefficients, Metal sampling."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from mlxradiomics.numerics.protocols import IndexedAddition
from mlxradiomics.numerics.reduction import sum_rows
from mlxradiomics.numerics.runtime import evaluate, mx
from mlxradiomics.numerics.spline import (
    cubic_samples,
    cubic_samples_with_scale,
    spline_coefficients,
)

if TYPE_CHECKING:
    from mlxradiomics.config.transforms import TransformSettings


@lru_cache(maxsize=32)
def _sphere_coefficients(
    subdivision: int,
    radius: float,
    levels: int,
) -> tuple[NDArray[np.float64], tuple[NDArray[np.complex128], ...], NDArray[np.float64]]:
    """Return the icosphere sampling geometry and spherical-harmonic basis.

    Returns the icosphere vertices (offsets in voxels at ``radius``), one matrix of
    orthonormal spherical harmonics ``Y_n^m`` (``m = -n..n``) per degree
    ``n < levels``, and the spherical Voronoi solid angle of every vertex. Requires
    the optional ``lbp`` extra (SciPy and trimesh); results are cached.
    """
    try:
        from scipy.spatial import SphericalVoronoi
        from scipy.special import sph_harm_y
        from trimesh.creation import icosphere
    except ImportError as error:
        raise ImportError("LBP3D coefficient generation requires mlxradiomics[lbp]") from error
    vertices = np.asarray(icosphere(subdivisions=subdivision, radius=radius).vertices)
    # SciPy's sph_harm_y(n, m, theta, phi) takes theta as the polar (colatitudinal)
    # angle and phi as the azimuth. PyRadiomics passes these arguments in the opposite
    # order to the legacy sph_harm, which exchanged the two angles.
    theta = np.arccos(vertices[:, 2] / radius)
    phi = np.mod(np.arctan2(vertices[:, 1], vertices[:, 0]), 2 * np.pi)
    harmonics = tuple(
        np.stack([sph_harm_y(n, m, theta, phi) for m in range(-n, n + 1)], axis=1)
        for n in range(levels)
    )
    # Spherical Voronoi cells give a first-order solid-angle quadrature:
    # sum(areas) == 4*pi on the unit sphere. Vertex samples are treated as constant
    # over their cells. The degree-zero coefficient of a constant pattern is exact;
    # higher-degree integrals and nonconstant patterns retain quadrature error.
    areas = SphericalVoronoi(vertices / radius, radius=1.0).calculate_areas()
    return vertices, harmonics, areas


_TIE_TOLERANCE = 1e-9
_SPLINE_SUPPORT = 32
# Float32 sample roundoff is bounded by _BOUND_FACTOR * eps32 * sum(|weight * coefficient|) *
# (1 + largest coordinate): the prefilter and the 4x4x4 sum contribute error proportional to the
# coefficient magnitude, and rounding the float32 coordinate center + offset contributes the
# gradient (also proportional to that magnitude) times eps32 times the coordinate. The factor
# was set from the largest measured ratio of true error to eps32 * scale * (1 + coordinate)
# over the HCC liver and tumor and 28 cubes (1.13), with a margin of 3.5.
_BOUND_FACTOR = 4.0
_EPS32 = 1.1920928955078125e-07


def _host_spline(
    image: mx.array, coordinates: NDArray[np.int32], reach: float
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Float64 cubic B-spline coefficients of the ROI bounding box plus a margin.

    The margin is ``_SPLINE_SUPPORT`` voxels beyond the farthest sample (``reach`` voxels from a
    center). The prefilter's influence decays by 0.268 per voxel, so the box reproduces the
    whole-volume float64 spline to about 1e-14 relative; a box edge that is the volume edge keeps
    the mirror boundary. Returns the coefficients and the box origin in volume coordinates.
    """
    try:
        from scipy.ndimage import spline_filter
    except ImportError as error:
        raise ImportError("LBP3D coefficient generation requires mlxradiomics[lbp]") from error
    margin = _SPLINE_SUPPORT + int(np.ceil(reach))
    low = np.maximum(coordinates.min(axis=0).astype(np.int64) - margin, 0)
    high = np.minimum(coordinates.max(axis=0).astype(np.int64) + margin + 1, image.shape)
    crop = np.asarray(
        image[tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))],
        dtype=np.float64,
    )
    # SciPy's map_coordinates prefilters mode="constant" with the mirror boundary.
    return np.asarray(spline_filter(crop, order=3, mode="mirror", output=np.float64)), low


def _rounded_samples_float64(
    spline: tuple[NDArray[np.float64], NDArray[np.int64]],
    centers: NDArray[np.int32],
    vertices: NDArray[np.float64],
    rows: NDArray[np.intp],
    columns: NDArray[np.intp],
    limits: tuple[int, int],
) -> NDArray[np.float32]:
    """Rounded float64 spline samples for the float32-ambiguous ``(row, vertex)`` pairs.

    Evaluates PyRadiomics' arithmetic (SciPy ``map_coordinates``, order 3, float64) on the
    prefiltered ``spline`` from ``_host_spline``. Values are rounded half away from zero and
    clipped to ``limits``, exactly as the integer sampler does.

    Raises:
        ValueError: If a sample lies within ``_TIE_TOLERANCE`` of a half-integer, where
            float64 roundoff cannot decide the rounded value either.
    """
    try:
        from scipy.ndimage import map_coordinates
    except ImportError as error:
        raise ImportError("LBP3D coefficient generation requires mlxradiomics[lbp]") from error
    coefficients, low = spline
    exact = np.empty(len(rows), dtype=np.float32)
    for start in range(0, len(rows), 1 << 20):
        part = slice(start, start + (1 << 20))
        points = centers[rows[part]] - low + vertices[columns[part]]
        values = np.asarray(
            map_coordinates(coefficients, points.T, order=3, mode="constant", prefilter=False),
            dtype=np.float64,
        )
        if np.any(np.abs(values - (np.floor(values) + 0.5)) <= _TIE_TOLERANCE):
            raise ValueError(
                "LBP3D integer rounding threshold is tied in float64 precision; "
                "its binary code is undecidable"
            )
        exact[part] = np.clip(np.sign(values) * np.floor(np.abs(values) + 0.5), *limits)
    return exact


def _scatter(values: mx.array, centers: mx.array, shape: tuple[int, ...]) -> mx.array:
    """Place one value per ``(n, 3)`` center into a zero float32 volume of ``shape``."""
    strides = mx.array([shape[1] * shape[2], shape[2], 1], dtype=mx.int32)
    indexes = mx.sum(centers * strides, axis=1)
    output = mx.zeros((int(np.prod(shape)),), dtype=mx.float32)
    output = cast(IndexedAddition, output.at[indexes]).add(values)
    return mx.reshape(output, shape)


def lbp3d_images(
    image: mx.array,
    mask: mx.array,
    options: TransformSettings,
    source_dtype: np.dtype[np.generic],
    source_residual: mx.array | None = None,
) -> Iterator[tuple[str, mx.array]]:
    """Yield the 3-D LBP images ``lbp-3D-m1`` ... ``lbp-3D-m<levels>`` and ``lbp-3D-k``.

    For every masked voxel, the image is sampled at the icosphere vertices around it (radius
    ``lbp3d_radius`` voxels) by cubic B-spline interpolation. Each sample is compared with the
    center intensity (bit set where sample >= center). Let ``f_j`` be that bit at vertex ``j``,
    ``Y_n^m`` the orthonormal complex spherical harmonics (SciPy's polar/azimuth convention)
    and ``dOmega_j`` the spherical Voronoi solid angle of the vertex. The degree-``n`` band
    coefficients are

    ``c_nm = sum_j dOmega_j f_j conj(Y_n^m(theta_j, phi_j))``

    and ``lbp-3D-m<k>`` (``k = 1..levels``, degree ``n = k - 1``) is the rotation-invariant
    band norm ``sqrt(sum_m |c_nm|^2)``. With exact coefficients, Parseval's identity
    makes this the L2 norm of the degree-``n`` projection; sampled quadrature retains
    discretization error and only approximate rotation invariance. An all-set bit vector gives
    ``sqrt(4*pi)`` for ``m1`` at every subdivision. This is a deliberate scale change from
    PyRadiomics' unnormalized sampled reconstruction, whose values grow with vertex count.
    Voronoi quadrature is first-order and approximate for nonconstant bit patterns, whose
    bit field is known only at the vertices. ``lbp-3D-k`` is the excess kurtosis (Fisher
    definition) of the sampled values. Voxels outside ``mask`` are 0.

    Args:
        image: Float32 array ``(Z, Y, X)`` in NumPy axis order.
        mask: Boolean ROI mask of the same shape; only masked voxels are computed.
        options: Supplies the levels, radius, icosphere subdivision and scratch budget.
        source_dtype: dtype of the original image. Integer types round the interpolated
            samples to the nearest integer (halves away from zero) and clip them to the
            dtype range. Samples within the float32 roundoff bound (``_BOUND_FACTOR * eps32 *
            sum(|weight * coefficient|) * (1 + coordinate)``) of a half-integer are
            re-evaluated on the CPU with SciPy in float64 (on the order of 2% of CT samples);
            floating types are checked for ambiguous thresholds (below).
        source_residual: Float32 source-minus-image residual, required to recognize a
            constant float64 source when distinct values could collapse on upload.

    Yields:
        ``(name, volume)`` pairs, float32 volumes of the image's shape.

    Raises:
        ValueError: If the image is not 3-D, shapes differ, the mask is empty, a spline
            sample is not finite (floating images at or above ``2**120`` are first
            rescaled by an exact power of two, which preserves every output), an integer
            dtype is too wide to be exact in float32 (anything beyond 8/16-bit), an
            integer sample is within 1e-9 of a rounding threshold (a half-integer) in float64
            (an exact spline tie; samples near a threshold at float32 precision are
            re-evaluated in float64 on the host), or a
            nonconstant floating-point image has a sample within
            ``64 * float32_eps * max(|sample|, |center|, 1)`` of its center, where float32
            spline roundoff could change the bit. A constant floating-point image is
            sampled exactly at its constant value inside the source domain and at zero
            outside it, consistent with the spline sampler's boundary rule.
        ImportError: If the ``lbp`` extra (SciPy, trimesh) is not installed.
    """
    if image.ndim != 3 or image.shape != mask.shape:
        raise ValueError("LBP3D requires a 3D image and an aligned boolean mask")
    coordinates = np.argwhere(np.asarray(mask, dtype=np.bool_)).astype(np.int32)
    if not len(coordinates):
        raise ValueError("LBP3D mask is empty")
    vertices, harmonics, areas = _sphere_coefficients(
        options.lbp3d.subdivision, options.lbp3d.radius, options.lbp3d.levels
    )
    offsets = mx.array(vertices, dtype=mx.float32)
    weights = mx.array(areas, dtype=mx.float32)
    # Analysis matrices: conj(Y_n^m) scaled by each vertex's solid angle. Conjugating the
    # analysis basis makes the projection the adjoint of the synthesis basis Y, i.e. the
    # quadrature approximation to the projection onto the degree-n harmonic band.
    analysis = tuple(
        mx.conj(mx.array(harmonic, dtype=mx.complex64)) * weights[:, None] for harmonic in harmonics
    )
    analysis_all = mx.concatenate(list(analysis), axis=1)
    degree_slices: list[slice] = []
    column_offset = 0
    for harmonic in harmonics:
        width = harmonic.shape[1]
        degree_slices.append(slice(column_offset, column_offset + width))
        column_offset += width

    check_scalars: list[mx.array] = []
    peak_arr = mx.max(mx.abs(image)) if source_dtype.kind == "f" else None
    if peak_arr is not None:
        check_scalars.append(peak_arr)
    can_check_const = (
        source_dtype.kind == "f"
        and (source_dtype.itemsize <= 4 or source_residual is not None)
    )
    const_img_arr = (
        mx.all(image == mx.reshape(image, (-1,))[0]) if can_check_const else None
    )
    const_res_arr = (
        mx.all(source_residual == mx.reshape(source_residual, (-1,))[0])
        if can_check_const and source_residual is not None
        else None
    )
    for item in (const_img_arr, const_res_arr):
        if item is not None:
            check_scalars.append(item)
    if check_scalars:
        evaluate(*check_scalars)
    if peak_arr is not None:
        # The prefilter multiplies samples by six and accumulates a geometric series,
        # so magnitudes near the float32 limit overflow to inf/NaN coefficients. Bits
        # compare samples with their center and kurtosis is amplitude invariant, so an
        # exact power-of-two rescale changes neither; only large images are rescaled to
        # keep subnormal flushing of tiny values unchanged elsewhere.
        peak = float(cast(float, peak_arr.item()))
        if np.isfinite(peak) and peak >= 2.0**120:
            image = image * (2.0 ** (120 - int(np.frexp(peak)[1])))
    constant_image = (
        can_check_const
        and const_img_arr is not None
        and bool(const_img_arr.item())
        and (const_res_arr is None or bool(const_res_arr.item()))
    )
    integer_limits: tuple[int, int] | None = None
    if source_dtype.kind in "iu" and not constant_image:
        limits = np.iinfo(source_dtype.name)
        if max(abs(int(limits.min)), abs(int(limits.max))) > 2**24:
            raise ValueError("LBP3D integer dtype exceeds exact float32 integer range")
        integer_limits = (int(limits.min), int(limits.max))

    coefficients = spline_coefficients(image)
    memory_per_center = max(4096, len(vertices) * (64 + 16 * options.lbp3d.levels))
    batch_size = max(1, options.scratch_mib * 1024**2 // memory_per_center)
    by_level: list[list[mx.array]] = [[] for _ in harmonics]
    kurtosis: list[mx.array] = []
    centers = mx.array(coordinates)
    strides = mx.array([image.shape[1] * image.shape[2], image.shape[2], 1])
    shape_limit = mx.array(image.shape) - 1
    flat_image = mx.reshape(image, (-1,))
    first_residual = (
        mx.array(0) if source_residual is None else mx.reshape(source_residual, (-1,))[0]
    )
    reach = float(np.max(np.linalg.norm(vertices, axis=1)))
    host_spline: tuple[NDArray[np.float64], NDArray[np.int64]] | None = None
    for start in range(0, len(coordinates), batch_size):
        chunk = centers[start : start + batch_size]
        if source_dtype.kind in "iu":
            samples, scale = cubic_samples_with_scale(coefficients, chunk, offsets)
        else:
            samples, scale = cubic_samples(coefficients, chunk, offsets), None
        original = mx.take(flat_image, mx.sum(chunk * strides, axis=1))
        # NaN compares false against the center, which would encode a legitimate
        # all-clear bit pattern; invalid interpolation must stop before any decision.
        all_finite = mx.all(mx.isfinite(samples))
        if constant_image:
            positions = chunk[:, None, :] + offsets[None, :, :]
            inside = mx.all((positions >= 0) & (positions <= shape_limit), axis=2)
            samples = mx.where(inside, original[:, None], 0)
            # In-domain samples tie even with a residual; outside bits depend on sign.
            nonpositive = (original < 0) | ((original == 0) & (first_residual <= 0))
            binary = (inside | nonpositive[:, None]).astype(mx.complex64)
            any_float_ambiguous: mx.array | None = None
        else:
            if integer_limits is not None:
                # The rounded sample, which feeds both the bit (it flips at c - 0.5 for an
                # integer center c) and the kurtosis, changes at every half-integer. Samples
                # within the float32 roundoff bound of one are evaluated in float64 on the
                # host and replaced by their rounded integer value; every other sample keeps
                # its float32 value, which rounds identically.
                threshold_margin = mx.abs(samples - (mx.floor(samples) + 0.5))
                coordinate = mx.max(chunk, axis=1, keepdims=True) + reach
                threshold_bound = _BOUND_FACTOR * _EPS32 * cast(mx.array, scale) * (1 + coordinate)
                ambiguous = threshold_margin <= threshold_bound
                any_ambiguous = mx.any(ambiguous)
                evaluate(all_finite, any_ambiguous)
                if not bool(all_finite.item()):
                    raise ValueError("LBP3D spline samples are not finite for this image")
                if bool(any_ambiguous.item()):
                    rows, columns = np.nonzero(np.asarray(ambiguous, dtype=np.bool_))
                    if host_spline is None:
                        host_spline = _host_spline(image, coordinates, reach)
                    exact = _rounded_samples_float64(
                        host_spline, coordinates[start : start + batch_size], vertices,
                        rows, columns, integer_limits,
                    )
                    flat = mx.reshape(samples, (-1,))
                    flat[mx.array(rows * samples.shape[1] + columns)] = mx.array(exact)
                    samples = mx.reshape(flat, samples.shape)
                samples = mx.clip(
                    mx.sign(samples) * mx.floor(mx.abs(samples) + 0.5),
                    integer_limits[0], integer_limits[1],
                )
            binary = (samples >= original[:, None]).astype(mx.complex64)
            if source_dtype.kind == "f":
                margin = mx.abs(samples - original[:, None])
                bound = (
                    64
                    * 1.1920928955078125e-7
                    * mx.maximum(mx.maximum(mx.abs(samples), mx.abs(original[:, None])), 1)
                )
                any_float_ambiguous = mx.any(margin <= bound)
            else:
                any_float_ambiguous = None
        # Center before reduction so a constant ring has exactly zero variance even
        # when summing its repeated value and dividing would move the mean by an ulp.
        sample_offsets = samples - samples[:, :1]
        # Kurtosis is invariant to amplitude. Scaling before powers preserves finite
        # ratios even when the unscaled second/fourth moments overflow or underflow.
        amplitude = mx.max(mx.abs(sample_offsets), axis=1, keepdims=True)
        sample_offsets = sample_offsets / mx.where(amplitude > 0, amplitude, 1)
        mean = sum_rows(sample_offsets) / samples.shape[1]
        centered = sample_offsets - mean[:, None]
        # Multiply, not ``**``: eager float32 ``**`` is Metal ``pow``, not correctly
        # rounded on every Apple GPU. Squaring the rounded square correlates the two
        # moments' rounding, which largely cancels in the ratio.
        squared = mx.square(centered)
        variance = sum_rows(squared) / samples.shape[1]
        k = sum_rows(mx.square(squared)) / samples.shape[1] / mx.square(variance) - 3
        c_all = binary @ analysis_all
        power_all = mx.square(mx.real(c_all)) + mx.square(mx.imag(c_all))
        results = [mx.sqrt(mx.sum(power_all[:, sl], axis=1)) for sl in degree_slices]
        batch_eval: list[mx.array] = [*results, k]
        if integer_limits is None:
            batch_eval.append(all_finite)
        if any_float_ambiguous is not None:
            batch_eval.append(any_float_ambiguous)
        evaluate(*batch_eval)
        if integer_limits is None and not bool(all_finite.item()):
            raise ValueError("LBP3D spline samples are not finite for this image")
        if any_float_ambiguous is not None and bool(any_float_ambiguous.item()):
            raise ValueError(
                "LBP3D threshold is ambiguous at float32 precision; "
                "source float64 spline roundoff can change its binary code"
            )
        for degree, result in enumerate(results):
            by_level[degree].append(result)
        kurtosis.append(k)
    for degree, parts in enumerate(by_level, 1):
        yield f"lbp-3D-m{degree}", _scatter(mx.concatenate(parts), centers, image.shape)
    yield "lbp-3D-k", _scatter(mx.concatenate(kurtosis), centers, image.shape)
