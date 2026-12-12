"""Split one mask label into connected lesions on the host.

Voxels of the label that touch by a face, an edge or a corner belong to one lesion
(26-connectivity in 3D, 8-connectivity in 2D), as in PySERA. Lesions are numbered from 1
by decreasing voxel count; equal counts keep the order of their first voxel in C order.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from mlxradiomics.contracts.types import HostArray
from mlxradiomics.imaging.preprocessing import occupied_window


@dataclass(frozen=True)
class LesionMap:
    """Lesion labels with each lesion's voxel count and index bounds, largest first.

    ``labels`` is 0 outside the kept lesions. ``voxels[i]``, ``lower[i]`` and
    ``upper[i]`` describe lesion ``i + 1``; ``upper`` is exclusive.
    """

    labels: NDArray[np.int32]
    voxels: tuple[int, ...]
    lower: tuple[tuple[int, ...], ...]
    upper: tuple[tuple[int, ...], ...]


def validate_selection(min_voxels: int, max_lesions: int | None) -> None:
    """Reject a lesion size floor or count limit that is not a positive integer."""
    if type(min_voxels) is not int or min_voxels < 1:
        raise ValueError("min_voxels must be a positive integer")
    if max_lesions is not None and (type(max_lesions) is not int or max_lesions < 1):
        raise ValueError("max_lesions must be a positive integer or None")


def _embed(
    labels: NDArray[np.int32], window: tuple[slice, ...], shape: tuple[int, ...],
) -> NDArray[np.int32]:
    """Restore cropped labels to the original grid without copying a full-size map."""
    if labels.shape == shape:
        return labels
    full = np.zeros(shape, dtype=np.int32)
    full[window] = labels
    return full


def find_lesions(
    mask: HostArray, *, label: int = 1, min_voxels: int = 1, max_lesions: int | None = None,
) -> LesionMap:
    """Label the connected lesions of ``label`` and describe the ones that are kept.

    Lesions smaller than ``min_voxels`` are dropped before ``max_lesions`` keeps the
    largest ones, so the map can be empty.

    Raises:
        ValueError: If the mask is not a nonempty 2D or 3D boolean or integer array, the
            label is not a positive integer or is absent, or a selection argument is not
            a positive integer.
    """
    validate_selection(min_voxels, max_lesions)
    if mask.ndim not in (2, 3) or mask.size == 0:
        raise ValueError("mask must be a nonempty 2D or 3D array")
    if mask.dtype.kind not in "biu":
        raise ValueError("mask must contain integer labels")
    # As in ``Settings``: label 0 would split the background into lesions.
    if type(label) is not int or label <= 0:
        raise ValueError("label must be a positive integer")
    selected = np.asarray(mask == label, dtype=np.bool_)
    # Empty margins cannot connect components. Cropping preserves the C-order
    # tie break while keeping the temporary int32 component map local to the ROI.
    window = occupied_window(selected, [0] * mask.ndim)
    if window is None:
        raise ValueError("selected label is absent from mask")
    components, count = ndimage.label(
        selected[window], structure=np.ones((3,) * mask.ndim, dtype=np.bool_),
    )
    del selected
    origin = tuple(axis.start for axis in window)
    if count == 1:
        # The occupied window already bounds this lesion; there is nothing to sort.
        size = int(np.count_nonzero(components))
        if size < min_voxels:
            return LesionMap(np.zeros(mask.shape, dtype=np.int32), (), (), ())
        upper_bound = tuple(axis.stop for axis in window)
        return LesionMap(_embed(components, window, mask.shape), (size,), (origin,), (upper_bound,))
    flat = components.ravel()
    occupied = np.flatnonzero(flat)
    # ``occupied`` ascends, so a component's first entry is its first voxel in C order.
    _, first, sizes = np.unique(flat[occupied], return_index=True, return_counts=True)
    order = np.lexsort((occupied[first], -sizes))
    order = order[sizes[order] >= min_voxels][:max_lesions]
    renumber = np.zeros(count + 1, dtype=np.int32)
    renumber[order + 1] = np.arange(1, order.size + 1, dtype=np.int32)
    cropped = renumber[components]
    lower: list[tuple[int, ...]] = []
    upper: list[tuple[int, ...]] = []
    for box in ndimage.find_objects(cropped):
        # Kept lesions are numbered 1..n without gaps, so every number has a box.
        assert box is not None
        lower.append(tuple(o + axis.start for o, axis in zip(origin, box, strict=True)))
        upper.append(tuple(o + axis.stop for o, axis in zip(origin, box, strict=True)))
    labels = _embed(cropped, window, mask.shape)
    return LesionMap(
        labels, tuple(int(size) for size in sizes[order]), tuple(lower), tuple(upper),
    )


def label_lesions(
    mask: HostArray, *, label: int = 1, min_voxels: int = 1, max_lesions: int | None = None,
) -> NDArray[np.int32]:
    """Number the connected lesions of one mask label, largest first.

    The result has the mask's shape: 0 outside the kept lesions, 1 for the largest
    lesion, 2 for the next. Voxels that touch by a face, an edge or a corner belong to
    one lesion. Equal-sized lesions keep the order of their first voxel in C order. Pass
    the map as ``mask`` with ``Settings(label=k)`` to extract or export lesion ``k``.

    Args:
        mask: Boolean or integer label array with 2 or 3 axes.
        label: Mask label to split.
        min_voxels: Smallest lesion to keep, in voxels.
        max_lesions: Keep only this many of the largest lesions; ``None`` keeps all.

    Returns:
        An int32 lesion map. It is all zero when no lesion reaches ``min_voxels``.

    Raises:
        ValueError: If the mask is not a nonempty 2D or 3D boolean or integer array, the
            label is not a positive integer or is absent, or a selection argument is not
            a positive integer.
    """
    return find_lesions(
        mask, label=label, min_voxels=min_voxels, max_lesions=max_lesions,
    ).labels
