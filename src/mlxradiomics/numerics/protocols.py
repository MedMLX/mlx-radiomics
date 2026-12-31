"""Typed interfaces for indexed updates and custom Metal kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from medmlx_core.typing import MetalKernel as MetalKernel

if TYPE_CHECKING:
    from mlx.core import array


class IndexedAddition(Protocol):
    """The ``array.at[indices]`` view used for scatter-add."""

    def add(self, value: array) -> array:
        """Return a copy with ``value`` added at the indexed positions."""
        ...


class IndexedMinimum(Protocol):
    """The ``array.at[indices]`` view used for scatter-minimum."""

    def minimum(self, value: array) -> array:
        """Return a copy holding the minimum of each indexed position and ``value``."""
        ...
