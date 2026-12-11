"""Reusable Metal indexing and integer bin counts for voxel neighborhoods.

Coordinate addition, bounds tests and edge clamping are shared by every resident
input sampled at the same centers. Feature arithmetic and batch scheduling belong
to the caller. Histogram-only batches can count directly on the resident grid.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import cast

from mlxradiomics.numerics.protocols import MetalKernel
from mlxradiomics.numerics.runtime import mx


@dataclass(frozen=True)
class NeighborhoodIndex:
    """Clamped flat positions and the original, unclamped image-bounds mask."""

    flat: mx.array
    inside: mx.array

    def gather(self, source: mx.array) -> mx.array:
        """Sample a flat resident buffer, preserving its dtype and edge values."""
        return mx.take(source, self.flat)

    def valid(self, mask: mx.array) -> mx.array:
        """Require both image bounds and membership in the flat sampling mask."""
        return self.inside & self.gather(mask)


@lru_cache(maxsize=4)
def _index_kernel(ndim: int) -> MetalKernel:
    """Compile the ``ndim``-D neighborhood index kernel.

    One thread per ``(center, offset)`` performs an exact int32 bounds test, edge
    clamp and row-major index.
    """
    return cast(MetalKernel, mx.fast.metal_kernel(
        name="mlxradiomics_neighborhood_index",
        input_names=["centers", "offsets", "shape"], output_names=["flat", "inside"],
        source=f"""
        uint t = thread_position_in_grid.x;
        uint size = offsets_shape[0];
        if (t >= centers_shape[0] * size) return;
        uint center = t / size, offset = t % size;
        bool in_image = true;
        int index = 0;
        for (uint axis = 0; axis < {ndim}; ++axis) {{
            int extent = shape[axis];
            int coordinate = centers[center * {ndim} + axis] + offsets[offset * {ndim} + axis];
            in_image = in_image && coordinate >= 0 && coordinate < extent;
            index = index * extent + min(max(coordinate, 0), extent - 1);
        }}
        flat[t] = index;
        inside[t] = in_image;
        """,
    ))


@lru_cache(maxsize=8)
def _rolling_histogram(ndim: int, capacity: int) -> MetalKernel:
    """Count bins for short runs of centers, rebuilding at gaps and row boundaries."""
    return cast(MetalKernel, mx.fast.metal_kernel(
        name="mlxradiomics_local_histogram",
        input_names=["centers", "offsets", "shape", "bins", "params"],
        output_names=["histograms", "totals"],
        source=f"""
        constexpr int D = {ndim};
        int radius = params[0], levels = params[1], width = 2 * radius + 1;
        int cols = shape[D - 1];
        size_t first = size_t(thread_position_in_grid.x) * 4;
        uint counts[{capacity}];
        int total = 0;
        for (size_t row = first; row < min(first + 4, size_t(centers_shape[0])); ++row) {{
            int x = centers[row * D + D - 1];
            bool slide = row > first && x == centers[row * D - 1] + 1;
            for (int a = 0; slide && a < D - 1; ++a)
                slide = centers[row * D + a] == centers[(row - 1) * D + a];
            if (!slide) {{
                for (int i = 0; i < levels; ++i) counts[i] = 0;
                total = 0;
            }}
            // Offsets are a Cartesian product with the last axis varying fastest.
            for (int q = 0; q < offsets_shape[0]; q += width) {{
                int base = 0;
                bool inside = true;
                for (int a = 0; a < D - 1; ++a) {{
                    int v = centers[row * D + a] + offsets[q * D + a];
                    if (uint(v) >= uint(shape[a])) {{ inside = false; break; }}
                    base = base * shape[a] + v;
                }}
                if (!inside) continue;
                base *= cols;
                int departing = x - radius - 1;
                if (slide && departing >= 0) {{
                    int level = bins[base + departing];
                    if (level) {{ --counts[level - 1]; --total; }}
                }}
                int begin = slide ? x + radius : max(0, x - radius);
                int end = min(cols, x + radius + 1);
                for (int col = begin; col < end; ++col) {{
                    int level = bins[base + col];
                    if (level) {{ ++counts[level - 1]; ++total; }}
                }}
            }}
            for (int i = 0; i < levels; ++i) histograms[row * levels + i] = counts[i];
            totals[row] = total;
        }}
        """,
    ))


class NeighborhoodPlan:
    """Retain a grid's small integer constants during one voxel extraction.

    The caller constructs this plan inside its explicit GPU stream, once per input
    grid, then passes int32 centers ``(C,D)`` and offsets ``(K,D)`` to :meth:`index`.
    The plan retains no per-batch arrays. Each returned index can serve values,
    discretized bins, masks, source bits, residuals and error bounds until that
    batch completes. One Metal pass per index performs the int32 index arithmetic.
    """

    def __init__(self, image_shape: tuple[int, ...]) -> None:
        """Upload the grid ``image_shape`` as int32 constants."""
        self._ndim = len(image_shape)
        self._shape = mx.array(image_shape, dtype=mx.int32)

    def histogram(
        self, centers: mx.array, offsets: mx.array, bins: mx.array, radius: int, levels: int,
    ) -> tuple[mx.array, mx.array]:
        """Count a full-width last axis in a one-based lattice with zero outside the mask."""
        if not 1 <= levels <= 64:
            raise ValueError("rolling histograms require 1 to 64 gray levels")
        rows = centers.shape[0]
        capacity = 32 if levels <= 32 else 64
        histograms, totals = _rolling_histogram(self._ndim, capacity)(
            inputs=[centers, offsets, self._shape, bins, mx.array([radius, levels], mx.int32)],
            grid=((rows + 3) // 4, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(rows, levels), (rows,)],
            output_dtypes=[mx.uint32, mx.int32],
        )
        return histograms, totals

    def index(self, centers: mx.array, offsets: mx.array) -> NeighborhoodIndex:
        """Build one ``(C,K)`` lookup, marking out-of-image positions invalid.

        One Metal pass forms each position's coordinates, bounds test, edge clamp and
        row-major index in int32. Indexes stay below the 2**30-voxel image limit, so
        this equals the native coordinate, comparison, clamp and stride operations
        without their ``(C,K,D)`` intermediates.
        """
        flat, inside = _index_kernel(self._ndim)(
            inputs=[centers, offsets, self._shape],
            grid=(centers.shape[0] * offsets.shape[0], 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(centers.shape[0], offsets.shape[0])] * 2,
            output_dtypes=[mx.int32, mx.bool_],
        )
        return NeighborhoodIndex(flat, inside)
