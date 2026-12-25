"""Metal source and inputs for kernels that take the grid shape as data.

MLX compiles one Metal library per distinct kernel source. Passing sizes in a small
``dims`` input lets one compiled kernel serve every ROI shape of the same rank.
"""

from math import prod

from mlxradiomics.numerics.runtime import mx


def grid_code(rank: int, extra: tuple[str, ...] = ()) -> str:
    """Return Metal source declaring grid sizes ``d0..``, strides ``s0..`` and ``cells``.

    ``extra`` names the integers that follow the grid sizes in ``dims``.
    """
    lines = [f"const int d{axis} = dims[{axis}];" for axis in range(rank)]
    lines += [f"const int {name} = dims[{rank + i}];" for i, name in enumerate(extra)]
    lines.append(f"const int s{rank - 1} = 1;")
    lines += [
        f"const int s{axis} = s{axis + 1} * d{axis + 1};" for axis in reversed(range(rank - 1))]
    lines.append("const int cells = s0 * d0;")
    return "\n".join(lines)


def coordinate_code(rank: int) -> str:
    """Return Metal source declaring the coordinates ``c0..`` of ``position``."""
    return "\n".join(
        f"int c{axis} = (int(position) / s{axis}) % d{axis};" for axis in range(rank))


def step_code(offset: tuple[int, ...]) -> str:
    """Return the Metal expression for the flat index change of one ``offset`` step.

    The sum is 64-bit: along singleton axes a step can exceed int32 before the bounds
    check rejects it.
    """
    return " + ".join(
        f"long(s{axis}) * ({delta})" for axis, delta in enumerate(offset) if delta) or "0"


def inside_code(offset: tuple[int, ...], rank: int) -> str:
    """Return the Metal condition that ``c0..`` moved by ``offset`` stays in the grid."""
    if len(offset) != rank:
        raise ValueError(f"offset {offset} does not have {rank} axes")
    return " && ".join(
        f"c{axis} + ({delta}) >= 0 && c{axis} + ({delta}) < d{axis}"
        for axis, delta in enumerate(offset) if delta) or "true"


def grid_input(shape: tuple[int, ...], *extra: int) -> mx.array:
    """Return the ``dims`` input read by ``grid_code``."""
    if prod(shape) >= 2**31:
        raise ValueError(f"grid {shape} exceeds the int32 voxel index range")
    return mx.array([*shape, *extra], dtype=mx.int32)
