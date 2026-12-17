"""NIfTI/NRRD volume I/O with explicit value and geometry contracts.

SimpleITK determines physical geometry. NiBabel also checks NIfTI image values before
extraction because SimpleITK replaces stored non-finite voxels with zero, and every
NIfTI file is checked for completeness and gzip integrity because SimpleITK returns
voxels from a truncated or damaged file without an error.
"""

from __future__ import annotations

import dataclasses
import gzip
import struct
from collections.abc import Mapping
from math import isfinite, prod
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from mlxradiomics.contracts.types import HostArray

if TYPE_CHECKING:
    import SimpleITK as sitk

_VOLUME_SUFFIXES = (".nii", ".nii.gz", ".nrrd", ".nhdr")
# Block size of the forward-only validation reads. Requests of 16 MiB from a gzip stream
# that compresses well (a mask, an image with a zero background) were not returned to
# the system after the file closed on CPython 3.13, about 20 MiB per file read; requests
# of 8 MiB and below were.
_NIFTI_VALIDATION_BYTES = 1024 * 1024


class _NiftiProxy(Protocol):
    """Public NiBabel proxy metadata and scaled slicing used for validation."""

    shape: tuple[int, ...]
    dtype: np.dtype[np.generic]
    offset: int
    slope: float
    inter: float

    def __getitem__(self, key: slice, /) -> HostArray:
        """Read one scaled contiguous storage-order block."""
        ...


class _NiftiProxyFactory(Protocol):
    def __call__(
        self, file_like: object,
        spec: tuple[tuple[int, ...], np.dtype[np.generic], int, float, float],
        *, mmap: bool,
    ) -> _NiftiProxy:
        """Construct the standard proxy over an explicitly owned file stream."""
        ...


class _NiftiImage(Protocol):
    @property
    def dataobj(self) -> _NiftiProxy:
        """Expose the scaling and storage metadata for the voxel payload."""
        ...


class _NiftiReader(Protocol):
    """The part of the ``nibabel`` module used to load NIfTI images."""

    def load(self, filename: str) -> _NiftiImage:
        """Load an image with its on-disk voxel values intact."""
        ...


@dataclasses.dataclass(frozen=True)
class Volume:
    """A 2D/3D volume in this package's array-axis convention (NumPy order).

    ``array`` is indexed in NumPy order and ``spacing`` (mm) has one entry per array axis,
    i.e. it is the reverse of ITK's x-first spacing. ``origin`` (mm) and ``direction`` keep
    the ITK physical x/y/z order; ``direction`` is the flattened row-major direction
    matrix and must be orthonormal.

    Raises:
        ValueError: On construction, if the array is empty, not 2-D or 3-D, or not real
            numeric, or if spacing, origin or direction are non-finite, have the wrong
            length, or (for spacing) are not positive.
    """

    array: HostArray
    spacing: tuple[float, ...]
    origin: tuple[float, ...]
    direction: tuple[float, ...]

    def __post_init__(self) -> None:
        """Reject arrays, spacing, origin or direction outside the documented contract."""
        ndim = self.array.ndim
        if ndim not in (2, 3) or any(size == 0 for size in self.array.shape):
            raise ValueError("volume must have a nonempty 2D or 3D shape")
        if self.array.dtype.kind not in "biuf":
            raise ValueError("volume must contain real numeric values")
        if len(self.spacing) != ndim or any(not np.isfinite(v) or v <= 0 for v in self.spacing):
            raise ValueError("volume requires finite positive spacing per axis")
        if len(self.origin) != ndim or not np.all(np.isfinite(self.origin)):
            raise ValueError("volume requires a finite origin per physical axis")
        if len(self.direction) != ndim**2 or not np.all(np.isfinite(self.direction)):
            raise ValueError("volume requires a finite square direction matrix")
        matrix = np.asarray(self.direction).reshape(ndim, ndim)
        if not np.allclose(matrix.T @ matrix, np.eye(ndim), rtol=0, atol=1e-5):
            raise ValueError("volume direction must be orthonormal")


def _require_volume_path(path: str | Path) -> Path:
    """Return ``path`` if it names an existing NIfTI or NRRD file, else raise ``ValueError``."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"missing input volume: {source}")
    if not source.name.lower().endswith(_VOLUME_SUFFIXES):
        raise ValueError(f"expected a {'/'.join(_VOLUME_SUFFIXES)} file: {source}")
    return source


def _require_single_file_nifti(source: Path) -> bool:
    """Reject paired NIfTI/Analyze headers disguised as single-file ``.nii`` inputs.

    Return whether this is a NIfTI-1 header with standard offset and identity scaling.
    SimpleITK reads header bytes as voxels for these names, so they must
    be converted to a single-file image or a supported NRRD before extraction.
    """
    with (
        gzip.open(source, "rb") if source.name.lower().endswith(".gz") else source.open("rb")
    ) as stream:
        header = stream.read(348)
    magic1, magic2 = header[344:348], header[4:8]
    little = header[:4] == b"\x5c\x01\0\0"
    header1 = little or header[:4] == b"\0\0\x01\x5c"
    header2 = header[:4] in (b"\x1c\x02\0\0", b"\0\0\x02\x1c")
    analyze = header1 and magic1 not in (b"n+1\0", b"ni1\0")
    if (header1 and magic1 == b"ni1\0") or (header2 and magic2 == b"ni2\0") or analyze:
        raise ValueError(f"detached NIfTI/Analyze input is unsupported: {source}")
    # A missing or zero slope can hide a nonzero intercept in a NiBabel proxy.
    # In that case SimpleITK still applies the intercept, even to float storage.
    if not header1 or magic1 != b"n+1\0":
        return False
    return struct.unpack_from("<fff" if little else ">fff", header, 108) == (352.0, 1.0, 0.0)


def _image_information(source: Path) -> sitk.ImageFileReader:
    """Inspect the file metadata without loading its pixels."""
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(source.as_posix())
    reader.ReadImageInformation()
    return reader


def _read(path: str | Path, *, integer: bool) -> Volume:
    """Read a volume with SimpleITK under mask (``integer``) or image rules.

    Masks must hold integer labels. Images must be finite; NIfTI images are also
    checked through NiBabel because SimpleITK zeroes stored non-finite voxels. Every
    NIfTI file, mask or image, must be complete and pass its gzip checksum.
    """
    import SimpleITK as sitk

    source = _require_volume_path(path)
    direct = None
    if source.name.lower().endswith((".nii", ".nii.gz")):
        plain = _require_single_file_nifti(source)
        reader = _image_information(source)
        pixels = _validate_nifti_storage(source, values=not integer, reader=reader, plain=plain)
        if pixels is not None:
            direct = pixels, reader
    if direct is not None:
        raw, metadata = direct
        # The image setters preserve the sign of zero differently from the
        # file reader. Apply them to one pixel to retain identical map headers.
        image = sitk.Image([1] * raw.ndim, sitk.sitkUInt8)
        image.SetSpacing(metadata.GetSpacing())
        image.SetOrigin(metadata.GetOrigin())
        image.SetDirection(metadata.GetDirection())
    else:
        image = sitk.ReadImage(source.as_posix())
        if image.GetDimension() not in (2, 3):
            raise ValueError(f"expected a 2D or 3D volume: {source}")
        if image.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError(f"expected a single-channel volume: {source}")
        raw = sitk.GetArrayFromImage(image)
    spacing, origin, direction = tuple(reversed(image.GetSpacing())), image.GetOrigin(), (
        image.GetDirection()
    )
    # GetArrayFromImage owns its pixels. Release ITK's copy before the finite scan.
    del image
    _check_pixels(raw, source, integer)
    return Volume(
        array=raw,
        # SimpleITK orders spacing/origin/direction x-first; this package's arrays
        # follow NumPy axis order, so spacing (but not origin/direction) is reversed.
        spacing=spacing,
        origin=origin,
        direction=direction,
    )


def _check_pixels(array: HostArray, source: Path, integer: bool) -> None:
    """Use the same mask and finite-value rules for direct and converted data."""
    if integer and array.dtype.kind not in "biu":
        # A 0/1 float mask or a NIfTI mask with scl_slope/scl_inter reaches here with
        # integral values, so name the pixel type rather than the values.
        raise ValueError(
            "mask must contain integer labels stored as an integer pixel type without "
            f"intensity scaling (read as {array.dtype}): {source}"
        )
    # Integer pixels are finite by type, so only floating-point arrays are scanned.
    if not integer and array.dtype.kind == "f":
        flat = array.reshape(-1)
        count = max(1, _NIFTI_VALIDATION_BYTES // max(array.itemsize, 8))
        for start in range(0, array.size, count):
            if not np.all(np.isfinite(flat[start:start + count])):
                raise ValueError(f"image contains non-finite voxels: {source}")


def _validate_nifti_storage(
    source: Path, *, values: bool, reader: sitk.ImageFileReader, plain: bool,
) -> HostArray | None:
    """Validate the stream and retain unscaled scalar pixels when both readers agree.

    SimpleITK returns voxels from a NIfTI file that ends early, or whose gzip stream is
    damaged, without raising, so a cut-off mask would silently shrink the ROI. One
    forward-only pass checks that the file holds every voxel byte its header declares
    and reads a gzip stream to its end, where gzip compares the stored CRC-32 and
    length. Uncompressed NIfTI carries no checksum, so damage that keeps the file
    length cannot be detected there.

    With ``values`` the pass also rejects stored NaN/infinity, which SimpleITK zeroes.
    It preserves NiBabel's native dtype and scaling, but validates a flat storage-order
    proxy over the same owned stream so gzip decompression never restarts between
    blocks. NiBabel 5.4's ``reshape`` loses ``keep_file_open``, so construct its
    documented proxy from public metadata instead. Integer storage with a finite
    scaled range needs only the integrity check. For a scalar grid without
    scaling, read those bytes into the final NumPy array during the integrity pass.
    Other pixel types still use SimpleITK's conversions.

    Raises:
        ValueError: If the file is shorter than its header declares, its gzip stream
            ends early or fails its checksum, or an image stores nonfinite values.
    """
    import zlib

    import nibabel as nib
    import SimpleITK as sitk
    from nibabel.arrayproxy import ArrayProxy

    compressed = source.name.lower().endswith(".gz")
    try:
        proxy = cast(_NiftiReader, nib).load(source.as_posix()).dataobj
        size = prod(proxy.shape)
        declared = proxy.offset + size * proxy.dtype.itemsize
        if not compressed and source.stat().st_size < declared:
            raise ValueError(
                f"NIfTI file holds {source.stat().st_size} of the {declared} bytes its "
                f"header declares: {source}"
            )
        scan = values
        if scan and proxy.dtype.kind in "iu":
            # A finite bound on the scaled integer range removes the value scan.
            info = np.iinfo(proxy.dtype.str)
            magnitude = max(-int(info.min), int(info.max))
            scan = not isfinite(magnitude * abs(proxy.slope) + abs(proxy.inter))
        pixel_type = {
            sitk.sitkInt8: np.int8, sitk.sitkUInt8: np.uint8,
            sitk.sitkInt16: np.int16, sitk.sitkUInt16: np.uint16,
            sitk.sitkInt32: np.int32, sitk.sitkUInt32: np.uint32,
            sitk.sitkInt64: np.int64, sitk.sitkUInt64: np.uint64,
            sitk.sitkFloat32: np.float32, sitk.sitkFloat64: np.float64,
        }.get(reader.GetPixelID())
        direct = (
            plain and pixel_type is not None and proxy.dtype.newbyteorder("=") == pixel_type
            and proxy.slope == 1 and proxy.inter == 0
            and len(proxy.shape) in (2, 3) and reader.GetSize() == proxy.shape
        )
        if not compressed and not scan and not direct:
            return None
        # Scaling can promote to float64 (complex128 for a complex source, which the
        # volume contract later rejects). Bound both stored and scaled block payload.
        count = max(
            1, _NIFTI_VALIDATION_BYTES // np.result_type(proxy.dtype, np.float64).itemsize,
        )
        factory = cast(_NiftiProxyFactory, ArrayProxy)
        pixels = None
        with gzip.open(source, "rb") if compressed else source.open("rb") as stream:
            if direct:
                # X is fastest in NIfTI and last in a C-order SimpleITK array.
                pixels = np.empty(proxy.shape[::-1], dtype=proxy.dtype)
                raw = memoryview(pixels).cast("B")
                stream.seek(proxy.offset)
                for start in range(0, len(raw), _NIFTI_VALIDATION_BYTES):
                    block = raw[start:start + _NIFTI_VALIDATION_BYTES]
                    if stream.readinto(block) != len(block):
                        raise ValueError(
                            f"NIfTI file holds {stream.tell()} of the {declared} bytes its "
                            f"header declares: {source}"
                        )
                if not proxy.dtype.isnative:
                    pixels.byteswap(inplace=True)
                    pixels = pixels.view(proxy.dtype.newbyteorder("="))
            elif scan:
                flat = factory(
                    stream, ((size,), proxy.dtype, proxy.offset, proxy.slope, proxy.inter),
                    mmap=False,
                )
                for start in range(0, size, count):
                    if not np.all(np.isfinite(flat[start:start + count])):
                        raise ValueError(f"image contains non-finite voxels: {source}")
            if compressed:
                # gzip checks the CRC-32 and length only on the read after the last byte.
                discard = bytearray(_NIFTI_VALIDATION_BYTES)
                while stream.readinto(discard):
                    pass
                stored = stream.tell()
                if stored < declared:
                    raise ValueError(
                        f"NIfTI file holds {stored} of the {declared} bytes its header "
                        f"declares: {source}"
                    )
        return pixels
    except (EOFError, gzip.BadGzipFile, zlib.error) as error:
        raise ValueError(f"damaged gzip stream ({error}): {source}") from error


def read_image_dimension(path: str | Path) -> int:
    """Read image dimensionality from the header without loading or validating pixels.

    The runner needs this before parsing dimension-dependent parameters. Full image
    validation still belongs to ``read_image`` when spatial preprocessing loads pixels.
    """
    source = _require_volume_path(path)
    if source.name.lower().endswith((".nii", ".nii.gz")):
        _require_single_file_nifti(source)
    return _image_information(source).GetDimension()


def read_image(path: str | Path) -> Volume:
    """Read a 2D/3D NIfTI or NRRD image preserving pixel type and physical geometry.

    SimpleITK and NiBabel read errors propagate for unreadable files.

    Raises:
        ValueError: If the file is missing, has an unsupported suffix or detached NIfTI
            header, is not a single-channel 2-D or 3-D volume, contains non-finite values,
            or is a NIfTI file that is incomplete or has a damaged gzip stream.
    """

    return _read(path, integer=False)


def read_mask(path: str | Path) -> Volume:
    """Read a 2D/3D integer label mask preserving pixel type and physical geometry.

    SimpleITK and NiBabel read errors propagate, including ``RuntimeError`` for
    unreadable files.

    Raises:
        ValueError: If the file is missing, has an unsupported suffix or detached NIfTI
            header, is not a single-channel 2-D or 3-D volume, has a non-integer pixel
            type, or is a NIfTI file that is incomplete or has a damaged gzip stream.
    """

    return _read(path, integer=True)


def has_detached_data(source: Path) -> bool:
    """Detect detached NRRD and NIfTI data by header, including compressed headers.

    Raises:
        ValueError: If the file header cannot be inspected or recognized.
    """
    try:
        with (
            gzip.open(source, "rb") if source.name.lower().endswith(".gz") else source.open("rb")
        ) as header:
            prefix = header.read(348)
            if prefix.startswith(b"NRRD"):
                header.seek(0)
                for line in header:
                    if not line.strip():
                        break
                    field, separator, value = line.partition(b":")
                    if (separator and not value.startswith(b"=")
                            and field.strip().lower() in (b"data file", b"datafile")):
                        return True
                return False
            if prefix[344:348] in (b"n+1\0", b"ni1\0"):
                return prefix[344:348] == b"ni1\0"
            if prefix[4:8] in (b"n+2\0", b"ni2\0"):
                return prefix[4:8] == b"ni2\0"
            # SimpleITK also accepts Analyze 7.5 pairs renamed with a .nii suffix.
            if prefix[:4] in (b"\x5c\x01\0\0", b"\0\0\x01\x5c"):
                return True
    except (OSError, EOFError) as error:
        raise ValueError(f"cannot inspect volume header: {source}") from error
    raise ValueError(f"cannot inspect volume header: {source}")


class _NiftiMapHeader(Protocol):
    """The part of a NiBabel NIfTI-1 header written for feature maps."""

    def set_xyzt_units(self, xyz: str) -> None:
        """Set the spatial units code."""
        ...
    def set_slope_inter(self, slope: float, inter: float) -> None:
        """Set the stored value scaling."""
        ...


class _NiftiMap(Protocol):
    """The part of a NiBabel NIfTI-1 image written for feature maps."""

    @property
    def header(self) -> _NiftiMapHeader:
        """Return the image header."""
        ...

    def set_qform(self, affine: NDArray[np.float64], code: int) -> None:
        """Set the qform affine and code."""
        ...
    def set_sform(self, affine: NDArray[np.float64], code: int) -> None:
        """Set the sform affine and code."""
        ...
    def to_file_map(self, file_map: Mapping[str, object]) -> None:
        """Write the image to the given file holders."""
        ...


class _NiftiWriter(Protocol):
    """The part of the ``nibabel`` module used to write feature maps."""

    def Nifti1Image(
        self, dataobj: NDArray[np.float32] | NDArray[np.float64], affine: NDArray[np.float64],
        *, dtype: np.dtype[np.float32],
    ) -> _NiftiMap:
        """Create a NIfTI-1 image from data and an affine."""
        ...

    def FileHolder(self, *, fileobj: gzip.GzipFile) -> object:
        """Wrap an open file object for ``to_file_map``."""
        ...

    def save(self, image: _NiftiMap, filename: str) -> None:
        """Save ``image`` to ``filename``."""
        ...


def write_feature_map(
    path: str | Path,
    array: NDArray[np.float32] | NDArray[np.float64],
    *,
    reference: Volume,
) -> None:
    """Write one voxel-mode feature map as float32, reusing the reference volume's geometry.

    NIfTI uses NiBabel's slice writer over an array view, including disk-backed maps;
    it avoids SimpleITK's full-volume copy. ``.nii.gz`` streams through ISA-L deflate at
    level 1 instead of NiBabel's zlib stream; the
    gzip header keeps NiBabel's deterministic form (mtime 0, no stored filename), and
    the decompressed NIfTI bytes are unchanged. Other suffixes retain the SimpleITK writer.
    Missing parent directories are created. The SimpleITK NIfTI reader maps stored
    NaN and infinities to zero on read-back, even though those values are present in
    the written file; use a reader that preserves them when they matter.

    Raises:
        ValueError: If ``array`` does not have the shape of ``reference.array``.
    """

    if array.shape != reference.array.shape:
        raise ValueError("feature map shape must match the reference volume")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.name.lower().endswith((".nii", ".nii.gz")):
        import nibabel as nib

        ndim = array.ndim
        affine = np.eye(4)
        signs = np.array((-1.0, -1.0, 1.0))[:ndim]
        direction = np.asarray(reference.direction).reshape(ndim, ndim)
        # Reverse array axes for NIfTI storage, and convert ITK LPS physical axes to RAS.
        affine[:ndim, :ndim] = signs[:, None] * direction * np.asarray(reference.spacing[::-1])
        affine[:ndim, 3] = signs * reference.origin
        writer = cast(_NiftiWriter, nib)
        image = writer.Nifti1Image(array.T, affine, dtype=np.dtype(np.float32))
        image.set_qform(affine, code=1)
        image.set_sform(affine, code=1)
        image.header.set_xyzt_units("mm")
        image.header.set_slope_inter(1.0, 0.0)
        if not destination.name.lower().endswith(".gz"):
            writer.save(image, str(destination))
            return
        from isal.igzip import IGzipFile

        with (
            destination.open("wb") as raw,
            IGzipFile(filename="", mode="wb", compresslevel=1, fileobj=raw, mtime=0) as stream,
        ):
            image.to_file_map({"image": writer.FileHolder(fileobj=stream)})
        return

    import SimpleITK as sitk

    image = sitk.GetImageFromArray(np.asarray(array, dtype=np.float32))
    image.SetSpacing(tuple(reversed(reference.spacing)))
    image.SetOrigin(reference.origin)
    image.SetDirection(reference.direction)
    sitk.WriteImage(image, destination.as_posix())
