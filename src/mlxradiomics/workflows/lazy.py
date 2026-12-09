"""Extract voxel features once and reconstruct individual maps from compact scratch."""

from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mlxradiomics.config.settings import Settings
from mlxradiomics.config.spatial import ImageSettings
from mlxradiomics.config.transforms import TransformSettings
from mlxradiomics.contracts.metadata import file_metadata
from mlxradiomics.contracts.results import Result
from mlxradiomics.contracts.types import HostArray, VoxelSink
from mlxradiomics.imaging.spatial import load_image_pair
from mlxradiomics.voxel.storage import VoxelMapStore, voxel_map_store
from mlxradiomics.workflows.extraction import extract


class _LazyMaps(Mapping[str, NDArray[np.float32]]):
    def __init__(self, columns: dict[str, tuple[VoxelMapStore, int]]) -> None:
        self._columns = columns

    def __len__(self) -> int:
        return len(self._columns)

    def __iter__(self) -> Iterator[str]:
        return iter(self._columns)

    def __getitem__(self, name: str) -> NDArray[np.float32]:
        store, column = self._columns[name]
        if store.spool.closed:
            raise ValueError("voxel map result is closed")
        values = np.zeros(store.shape, dtype=np.float32)
        store.read_into(column, values)
        return values

    def __contains__(self, key: object) -> bool:
        return key in self._columns


@contextmanager
def extract_lazy(
    image: HostArray, mask: HostArray, *, settings: Settings | None = None,
    transforms: TransformSettings | None = None, spacing: tuple[float, ...] | None = None,
    scratch_dir: str | Path | None = None, max_scratch_mib: int | None = None,
) -> Generator[Result[NDArray[np.float32]]]:
    """Extract voxel maps from aligned arrays into a context-managed result.

    Iterating feature names allocates no dense arrays. Each lookup creates one owned
    float32 map with zero background. Retrieved arrays survive context exit, which
    closes the compact scratch file. The optional MiB budget covers the shared spool
    for every derived image plus one float32 map.
    """
    options = settings or Settings()
    if max_scratch_mib is not None and (type(max_scratch_mib) is not int or max_scratch_mib <= 0):
        raise ValueError("max_scratch_mib must be a positive integer")
    limit = None if max_scratch_mib is None else max_scratch_mib * 1024**2
    columns: dict[str, tuple[VoxelMapStore, int]] = {}
    with voxel_map_store(image.shape, options.features, temporary_dir=scratch_dir,
                         max_temporary_bytes=limit) as base:
        @contextmanager
        def collect(prefix: str) -> Generator[VoxelSink]:
            names = tuple(f"{prefix}_{name}" for name in options.features)
            store = replace(base, names=names, spool_offset=base.spool.tell())
            yield store.append
            columns.update((name, (store, i)) for i, name in enumerate(names))

        result = extract(image, mask, settings=options, transforms=transforms, spacing=spacing,
                         mode="voxel", map_dtype="float32", sink_factory=collect)
        yield Result(_LazyMaps(columns), result.metadata)


@contextmanager
def extract_lazy_files(
    image_path: str | Path, mask_path: str | Path, *, settings: Settings | None = None,
    image_settings: ImageSettings | None = None, transforms: TransformSettings | None = None,
    scratch_dir: str | Path | None = None, max_scratch_mib: int | None = None,
) -> Generator[Result[NDArray[np.float32]]]:
    """Read aligned volumes and open lazy float32 maps on their processed image grid."""
    options = settings or Settings()
    spatial = image_settings or ImageSettings()
    pair = load_image_pair(Path(image_path).expanduser(), Path(mask_path).expanduser(),
                           settings=options, image_settings=spatial)
    with extract_lazy(pair.image.array, pair.mask.array,
                      settings=replace(options, normalize=False, remove_outliers=None),
                      transforms=transforms, spacing=pair.image.spacing,
                      scratch_dir=scratch_dir, max_scratch_mib=max_scratch_mib) as result:
        metadata = file_metadata(result.metadata, pair.image, settings=options,
                                 source_geometry=pair.source_geometry, image_settings=spatial)
        yield Result(result.features, metadata)
