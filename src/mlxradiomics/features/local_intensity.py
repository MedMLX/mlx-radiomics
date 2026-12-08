"""Physical 1 cm³ spherical local/global intensity peaks (IBSI VJGA/0F91).

Sphere means are needed only at candidate centers: every ROI voxel for the global peak
and the maximum-intensity ROI voxels for the local peak. :func:`_sphere_means` evaluates
them with one Metal kernel, one thread per center, and the exact in-image voxel count.
Bounded integral images use exact sums and row prefixes for the global peak; other
images use compensated float32 values with source residuals when present. Local-only
requests upload the maximum candidates' support. Inputs whose magnitudes could overflow
the compensated sums or flush their residuals, and non-finite inputs, use the tiled
convolution path (:func:`_convolution_peaks`) instead.
"""

from collections.abc import Collection
from functools import lru_cache
from itertools import product
from math import floor, frexp, ldexp, pi, prod
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from mlxradiomics.contracts.types import HostArray
from mlxradiomics.imaging.preprocessing import occupied_window
from mlxradiomics.numerics.protocols import MetalKernel
from mlxradiomics.numerics.runtime import array_from_bool, evaluate, mx

# Sphere sums stay below 2**126 when every |value| times the sphere's voxel count does,
# and a nonzero float64 value at or above 2**-60 keeps its nonzero float32 residual at
# or above 2**-113, inside the normal range, so Metal cannot flush it.
_MAX_SUM_EXPONENT = 126
_MIN_EXPONENT = -60
_THREADS = 256
type _SphereSum = Literal["compensated", "float32", "integer", "prefix"]


def _sphere(
    shape: tuple[int, ...], spacing: tuple[float, ...],
) -> tuple[tuple[int, ...], NDArray[np.bool_]]:
    """Kernel half-widths and the physical 1 cm³ sphere's voxel-center membership."""
    radius = (3000 / (4 * pi)) ** (1 / 3)
    half = tuple(
        min(size - 1, floor(radius / step)) for size, step in zip(shape, spacing, strict=True)
    )
    coordinates = np.ogrid[tuple(slice(-value, value + 1) for value in half)]
    squared = sum(
        (coordinate * step) ** 2 for coordinate, step in zip(coordinates, spacing, strict=True)
    )
    membership: NDArray[np.bool_] = np.asarray(squared <= radius**2, dtype=np.bool_)
    return half, membership


def _sphere_rows(half: tuple[int, ...], sphere: NDArray[np.bool_]) -> NDArray[np.int32]:
    """``(dz, dy, w)`` per sphere row: the row holds offsets ``dx`` in ``[-w, w]``."""
    rows: list[tuple[int, int, int]] = []
    for dz in range(sphere.shape[0]):
        for dy in range(sphere.shape[1]):
            inside = np.flatnonzero(sphere[dz, dy])
            if inside.size == 0:
                continue
            width = int(inside[-1]) - half[2]
            if inside.size != 2 * width + 1 or int(inside[0]) != half[2] - width:
                raise AssertionError("physical sphere rows must be symmetric and contiguous")
            rows.append((dz - half[0], dy - half[1], width))
    return np.asarray(rows, dtype=np.int32).reshape(-1)


@lru_cache(maxsize=4)
def _geometry(
    shape: tuple[int, ...], spacing: tuple[float, ...],
) -> tuple[tuple[int, ...], NDArray[np.int32], int, int]:
    """Reuse immutable physical support and row descriptions across extractions."""
    half, sphere = _sphere(shape, spacing)
    rows = _sphere_rows(half, sphere)
    rows.flags.writeable = False
    return half, rows, sphere.size, int(np.count_nonzero(sphere))


@lru_cache(maxsize=4)
def _sphere_kernel(mode: _SphereSum = "compensated") -> MetalKernel:
    """Mean over in-image sphere voxels with exact or compensated accumulation.

    Thread ``t`` owns center ``t``. Each sphere row is clipped once to the box, so
    the in-image count is exact. General values accumulate with error-free two-sum
    and source residuals in a separate register. Bounded integral sums need no carry;
    their prefixes also stay inside int32. Contraction and reassociation are disabled
    so compensation is retained. Every mode corrects the quotient with a remainder term.
    """
    # Bounded integral sums are exactly representable at every step, so their
    # compensated carry is identically zero. Prefix rows retain that exact sum
    # while replacing the innermost voxel loop with two integer reads.
    accumulate = (
        """
            int total = high[base + uint(last)];
            if (first > 0) total -= high[base + uint(first - 1)];
            sum += float(total);
        """
        if mode == "prefix" else
        """
            for (int xx = first; xx <= last; ++xx) {
                sum += high[base + uint(xx)];
            }
        """
        if mode == "integer" else
        """
            for (int xx = first; xx <= last; ++xx) {
                two_sum_add(sum, carry, high[base + uint(xx)]);
            }
        """
        if mode == "float32" else
        """
            for (int xx = first; xx <= last; ++xx) {
                two_sum_add(sum, carry, high[base + uint(xx)]);
                residual += low[base + uint(xx)];
            }
        """
    )
    return cast(MetalKernel, mx.fast.metal_kernel(
        name=f"mlxradiomics_sphere_means_{mode}",
        input_names=["high", *(["low"] if mode == "compensated" else []),
                     "centers", "rows", "params"],
        output_names=["means"],
        header="""
            #pragma clang fp contract(off)
            #pragma clang fp reassociate(off)
            inline void two_sum_add(thread float &s, thread float &c, float x) {
                float t = s + x;
                float v = t - s;
                c += (s - (t - v)) + (x - v);
                s = t;
            }
        """,
        source="""
            uint t = thread_position_in_grid.x;
            uint count = params[0];
            if (t >= count) return;
            uint row_count = params[1];
            int depth = int(params[2]), height = int(params[3]), width = int(params[4]);
            int center = centers[t];
            int z = center / (height * width), y = center / width % height, x = center % width;
            float sum = 0, carry = 0, residual = 0;
            uint used = 0;
            for (uint r = 0; r < row_count; ++r) {
                int zz = z + rows[3 * r], yy = y + rows[3 * r + 1], reach = rows[3 * r + 2];
                if (zz < 0 || zz >= depth || yy < 0 || yy >= height) continue;
                int first = max(x - reach, 0), last = min(x + reach, width - 1);
                uint base = (uint(zz) * uint(height) + uint(yy)) * uint(width);
                ACCUMULATE
                used += uint(last - first + 1);
            }
            float n = float(used);
            float quotient = metal::precise::divide(sum, n);
            float remainder = metal::fma(-quotient, n, sum);
            means[t] = quotient + metal::precise::divide(remainder + (carry + residual), n);
        """.replace("ACCUMULATE", accumulate),
    ))


def _sphere_means(
    high: mx.array, low: mx.array | None, shape: tuple[int, ...], centers: NDArray[np.int64],
    rows: NDArray[np.int32], mode: _SphereSum = "compensated",
) -> mx.array:
    """Float32 sphere means at C-order flat voxel indices within the cropped box."""
    count = int(centers.shape[0])
    params = mx.array([count, rows.size // 3, *shape], dtype=mx.uint32)
    threads = ((count + _THREADS - 1) // _THREADS) * _THREADS
    return _sphere_kernel(mode)(
        inputs=[high, *([low] if low is not None else []),
                mx.array(centers, dtype=mx.int32),
                mx.array(rows, dtype=mx.int32), params],
        grid=(threads, 1, 1), threadgroup=(_THREADS, 1, 1), output_shapes=[(count,)],
        output_dtypes=[mx.float32],
    )[0]


def _kernel_admits(values: HostArray, sphere_voxels: int) -> bool:
    """Whether float-float sphere sums over ``values`` are finite and unflushed."""
    if values.dtype.kind in "iu":
        # Admitted grids hold fewer than 2**30 voxels. Integer samples therefore
        # give sphere sums below 2**94, with no underflowing source residuals.
        return True
    if not np.all(np.isfinite(values)):
        return False
    magnitude = np.abs(values)
    largest = float(magnitude.max(initial=0.0))
    if largest * sphere_voxels >= 2.0**_MAX_SUM_EXPONENT:
        return False
    nonzero = magnitude[magnitude > 0]
    return nonzero.size == 0 or float(nonzero.min()) >= 2.0**_MIN_EXPONENT


def _integer_sums_exact(values: HostArray, sphere_voxels: int) -> bool:
    """Every sphere partial sum and row prefix must be an exactly bounded integer.

    The float32 sum remains exact through 2**24, independent of signs/order. Row
    prefixes use signed int32, and the row-width bound prevents their overflow.
    """
    real = cast(NDArray[np.integer | np.floating], values)
    largest = max(abs(float(real.min())), abs(float(real.max())))
    if largest * sphere_voxels > 2**24 or largest * values.shape[-1] > 2**31 - 1:
        return False
    return values.dtype.kind in "iu" or bool(np.all(values == np.trunc(values)))


def local_intensity_statistics(
    image: HostArray,
    mask: NDArray[np.bool_],
    spacing: tuple[float, ...],
    scratch_mib: int,
    selected: Collection[str],
    *,
    sampled: NDArray[np.float64],
) -> dict[str, mx.array]:
    """Return ROI peaks using all available image voxels inside each physical sphere.

    Spacing is in millimetres. Image boundaries truncate the sphere and its denominator;
    ROI boundaries do not. Maximum-intensity ties use the validated ``sampled`` values
    in mask order, with signed zeros equal. Sphere means are evaluated at candidate centers by
    :func:`_sphere_means` when :func:`_kernel_admits` the ROI box plus sphere reach;
    otherwise by :func:`_convolution_peaks`. Exact integer and float32 sources
    stay compact until the selected kernel's resident buffer is built.
    """
    if image.ndim != 3:
        raise ValueError("local intensity features require a 3D image")
    half, rows, sphere_size, sphere_voxels = _geometry(image.shape, spacing)
    budget = scratch_mib * 1024**2
    if sphere_size * 4 > budget // 2:
        raise ValueError("scratch_mib cannot hold the physical local-intensity sphere")
    box = occupied_window(mask, list(half))
    # Admission uses the entire ROI's sphere support, even for local-only
    # requests that later restrict the support to tied maximum centers.
    if box is None or not _kernel_admits(image[box], sphere_voxels):
        return _convolution_peaks(
            np.asarray(image, dtype=np.float64), mask, spacing, scratch_mib, selected,
        )
    global_peak = "GlobalIntensityPeak" in selected
    is_maximum = sampled == sampled.max() if "LocalIntensityPeak" in selected else None
    if not global_peak and is_maximum is not None and not np.all(is_maximum):
        # The flat indexes and sampled values have the same C-order traversal.
        # Materialize coordinates only for the centers whose spheres will be used.
        candidates = np.flatnonzero(mask)[is_maximum]
        occupied = np.column_stack(np.unravel_index(candidates, mask.shape))
        lower = np.maximum(occupied.min(axis=0) - np.asarray(half), 0)
        upper = np.minimum(occupied.max(axis=0) + 1 + np.asarray(half), image.shape)
        box = tuple(slice(int(a), int(b)) for a, b in zip(lower, upper, strict=True))
        centers = np.asarray(np.ravel_multi_index(tuple((occupied - lower).T), image[box].shape))
    else:
        centers = np.flatnonzero(mask[box])
    values = image[box]
    mode: _SphereSum
    low: mx.array | None = None
    if _integer_sums_exact(values, sphere_voxels):
        if global_peak:
            mode = "prefix"
            high = mx.reshape(mx.cumsum(
                mx.array(np.ascontiguousarray(values, dtype=np.int32)), axis=2, dtype=mx.int32,
            ), (-1,))
        else:
            mode = "integer"
            high = mx.array(np.ascontiguousarray(values, dtype=np.float32).reshape(-1))
    elif (values.dtype.kind == "f" and values.dtype.itemsize <= 4) or (
        values.dtype.kind in "iu" and values.dtype.itemsize <= 2
    ):
        mode = "float32"
        high = mx.array(np.ascontiguousarray(values, dtype=np.float32).reshape(-1))
    else:
        values64 = np.asarray(values, dtype=np.float64)
        high32 = values64.astype(np.float32)
        low32 = (values64 - high32.astype(np.float64)).astype(np.float32)
        high = mx.array(high32.reshape(-1), dtype=mx.float32)
        mode = "float32"
        if np.any(low32):
            mode = "compensated"
            low = mx.array(low32.reshape(-1), dtype=mx.float32)
    shape = tuple(int(size) for size in values.shape)
    peaks: dict[str, mx.array] = {}
    if global_peak:
        means = _sphere_means(high, low, shape, centers, rows, mode)
        peaks["GlobalIntensityPeak"] = mx.max(means)
        if is_maximum is not None:
            peaks["LocalIntensityPeak"] = mx.max(
                mx.where(array_from_bool(is_maximum), means, float("-inf")),
            )
    elif "LocalIntensityPeak" in selected:
        peaks["LocalIntensityPeak"] = mx.max(
            _sphere_means(high, low, shape, centers, rows, mode),
        )
    evaluate(*peaks.values())
    return {f"localintensity_{name}": mx.reshape(peaks[name], (1,)) for name in selected}


def _convolution_peaks(
    image: NDArray[np.float64],
    mask: NDArray[np.bool_],
    spacing: tuple[float, ...],
    scratch_mib: int,
    selected: Collection[str],
) -> dict[str, mx.array]:
    """Tiled-convolution peaks for inputs the sphere kernel does not admit.

    Convolution is performed with the installed MLX 3-D primitive in bounded tiles.
    Values are power-of-two scaled before the sum so common large intensities cannot
    overflow it; values that the scaling would flush to zero are summed unscaled, so an
    unrelated extreme elsewhere in the tile cannot change a sphere's representable mean.
    """
    half, sphere_mask = _sphere(image.shape, spacing)
    kernel_shape = tuple(2 * value + 1 for value in half)
    budget = scratch_mib * 1024**2
    sphere = np.asarray(sphere_mask, dtype=np.float32)
    weight = mx.array(sphere)[None, ..., None]
    sign = mx.array(1, dtype=mx.uint64) << 63

    def source_keys(samples: NDArray[np.float64]) -> mx.array:
        bits = mx.array(np.ascontiguousarray(samples).view(np.uint64))
        keys = mx.where((bits & sign) != 0, ~bits, bits ^ sign)
        # Signed source zeros denote the same intensity and candidate set.
        return mx.where((bits & ~sign) == 0, sign, keys)

    maximum_key = mx.array(0, dtype=mx.uint64)
    if "LocalIntensityPeak" in selected:
        # Stream the exact source maximum instead of uploading volume-sized key,
        # value and mask arrays outside the convolution scratch budget.
        flat_image, flat_mask = image.reshape(-1), mask.reshape(-1)
        chunk = max(1, budget // 64)
        for begin in range(0, image.size, chunk):
            end = min(image.size, begin + chunk)
            mask_slice = flat_mask[begin:end]
            if not np.any(mask_slice):
                continue
            keys = source_keys(flat_image[begin:end])
            valid = array_from_bool(mask_slice)
            maximum_key = mx.maximum(
                maximum_key,
                mx.max(mx.where(valid, keys, mx.array(0, dtype=mx.uint64))),
            )
            if end < image.size:
                evaluate(maximum_key)
    tile = list(image.shape)
    while (
        prod(
            min(size, block + 2 * halo)
            for size, block, halo in zip(image.shape, tile, half, strict=True)
        )
        * 64
        > budget - prod(kernel_shape) * 4
    ):
        axis = max(range(3), key=lambda k: tile[k])
        if tile[axis] == 1:
            raise ValueError("scratch_mib cannot hold one local-intensity convolution tile")
        tile[axis] = (tile[axis] + 1) // 2
    peaks = {name: mx.array(float("-inf")) for name in selected}
    has_invalid = mx.array(False, dtype=mx.bool_)
    padding = (half[0], half[1], half[2])
    for start in product(
        *(range(0, size, block) for size, block in zip(image.shape, tile, strict=True))
    ):
        stop = tuple(
            min(size, offset + block)
            for size, offset, block in zip(image.shape, start, tile, strict=True)
        )
        source_start = tuple(
            max(0, offset - halo) for offset, halo in zip(start, half, strict=True)
        )
        source_stop = tuple(
            min(size, end + halo) for size, end, halo in zip(image.shape, stop, half, strict=True)
        )
        source = tuple(slice(a, b) for a, b in zip(source_start, source_stop, strict=True))
        interior = tuple(
            slice(a - lo, b - lo) for a, b, lo in zip(start, stop, source_start, strict=True)
        )
        target = tuple(slice(a, b) for a, b in zip(start, stop, strict=True))
        if not np.any(mask[target]):
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            uploaded = image[source].astype(np.float32)
            source_residual = (image[source] - uploaded.astype(np.float64)).astype(np.float32)
        block = mx.array(uploaded)
        has_residual = bool(np.any(source_residual))
        finite_np = np.isfinite(uploaded)
        all_finite = bool(np.all(finite_np))
        roi = array_from_bool(mask[target])
        local_centers = (
            roi & (source_keys(image[target]) == maximum_key)
            if "LocalIntensityPeak" in selected else roi
        )
        finite = mx.isfinite(block)
        # Power-of-two scaling avoids a new division-rounding error before sums
        # cancel. Host magnitude tells whether any finite nonzero value or residual
        # could flush to zero on Metal (|x|/scale < 2**-126), skipping GPU syncs otherwise.
        peak_np = float(np.abs(uploaded[finite_np]).max(initial=0.0))
        scale_exp = min(frexp(max(peak_np, 1.0))[1] - 1, 127)
        scale_val = ldexp(1.0, scale_exp)
        scale = mx.array(scale_val, dtype=mx.float32)
        scaled = mx.where(finite, block / scale, 0)
        conv_inputs: list[mx.array] = [scaled, mx.ones_like(block)]
        if has_residual:
            residual = mx.array(source_residual)
            scaled_low = mx.where(finite, residual / scale, 0)
            conv_inputs.append(scaled_low)
        else:
            residual = None
            scaled_low = None
        if not all_finite:
            conv_inputs.append((~finite).astype(mx.float32))
        convolved = mx.conv3d(
            mx.stack(conv_inputs, axis=0)[..., None], weight, padding=padding,
        )[:, ..., 0][(slice(None), *interior)]
        numerator = convolved[0]
        denominator = convolved[1]
        next_slot = 2
        if has_residual:
            low_numerator = convolved[next_slot]
            next_slot += 1
        else:
            low_numerator = mx.zeros_like(numerator)
        if not all_finite:
            invalid = convolved[next_slot]
            candidates = roi if "GlobalIntensityPeak" in selected else local_centers
            has_invalid = has_invalid | mx.any(candidates & (invalid > 0))

        flush_floor = ldexp(1.0, scale_exp - 125)
        abs_up = np.abs(uploaded)
        maybe_flushed_val = bool(np.any(finite_np & (abs_up > 0) & (abs_up < flush_floor)))
        maybe_flushed_res = has_residual and bool(
            np.any(finite_np & (source_residual != 0) & (np.abs(source_residual) < flush_floor))
        )
        if maybe_flushed_val or maybe_flushed_res:
            flushed = finite & (block != 0) & (scaled == 0)
            flushed_residual = (
                finite & (residual != 0) & (scaled_low == 0)
                if residual is not None and scaled_low is not None else None
            )
            flush_flags = np.asarray(mx.stack([
                mx.any(flushed),
                mx.any(flushed_residual) if flushed_residual is not None
                else mx.array(False, dtype=mx.bool_),
            ]), dtype=np.bool_)
            flushed_numerator = (
                mx.conv3d(mx.where(flushed, block, 0)[None, ..., None], weight, padding=padding)[
                    0, ..., 0
                ][interior]
                if flush_flags[0] else mx.zeros_like(numerator)
            )
            flushed_low = (
                mx.conv3d(
                    mx.where(flushed_residual, residual, 0)[None, ..., None],
                    weight,
                    padding=padding,
                )[0, ..., 0][interior]
                if flush_flags[1] and residual is not None and flushed_residual is not None
                else mx.zeros_like(low_numerator)
            )
        else:
            flushed_numerator = mx.zeros_like(numerator)
            flushed_low = mx.zeros_like(low_numerator)

        mean = (
            (numerator / denominator + low_numerator / denominator) * scale
            + flushed_numerator / denominator
            + flushed_low / denominator
        )
        for name in selected:
            centers = local_centers if name == "LocalIntensityPeak" else roi
            peaks[name] = mx.maximum(peaks[name], mx.max(mx.where(centers, mean, float("-inf"))))
        evaluate(has_invalid, *peaks.values())
    if bool(has_invalid.item()):
        raise ValueError("local-intensity spheres require finite float32-range samples")
    return {f"localintensity_{name}": mx.reshape(value, (1,)) for name, value in peaks.items()}
