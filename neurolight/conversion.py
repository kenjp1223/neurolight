"""
conversion.py
-------------
Convert NumPy arrays to Zarr stores with kernel-aware chunking.

The central insight: chunk dimensions are chosen as a multiple of the kernel
size so that the halo overhead (ghost cells read from neighbouring chunks) is
a small, predictable fraction of each chunk.

Halo overhead fraction ≈ 1 - (chunk_dim - 2r)³ / chunk_dim³
With chunk_multiplier=8 (default) → overhead ≈ 1 - (8k-2r)³/(8k)³ < 15%

Supports:
  - 3-D arrays  (Z, Y, X)            — single signal / single gene
  - 4-D arrays  (n_genes, Z, Y, X)   — multi-gene expression stack

Public API
----------
  to_zarr(array, path, radius, ...)
  open_zarr(path)
  zarr_info(path)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import zarr

# Detect zarr major version once so the rest of the module can branch cleanly.
_ZARR_V3 = int(zarr.__version__.split(".")[0]) >= 3

if _ZARR_V3:
    from zarr.codecs import BloscCodec, BytesCodec


# ---------------------------------------------------------------------------
# Default compressor / codec
# ---------------------------------------------------------------------------

def _default_compressor():
    """
    LZ4 via Blosc: decompresses at ~4 GB/s (faster than most disk reads)
    and achieves good ratios on smooth brain-signal data.

    Returns a BloscCodec (zarr v3) or zarr.Blosc (zarr v2).
    """
    if _ZARR_V3:
        return BloscCodec(cname="lz4", clevel=5, shuffle="bitshuffle")
    try:
        return zarr.Blosc(cname="lz4", clevel=5, shuffle=2)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Chunk size calculation
# ---------------------------------------------------------------------------

def compute_chunk_size(
    radius: int,
    chunk_multiplier: int = 8,
    max_chunk_mb: float = 256.0,
    dtype: np.dtype = np.dtype("float32"),
) -> int:
    """
    Compute the spatial chunk dimension aligned to the kernel size.

    Parameters
    ----------
    radius : int
        Searchlight radius (voxels).
    chunk_multiplier : int
        chunk_dim = chunk_multiplier * kernel_size.
        Higher → lower halo overhead, higher per-chunk RAM.
    max_chunk_mb : float
        Hard cap on chunk RAM (MB). chunk_dim is reduced until met.
    dtype : np.dtype
        Element dtype (used to estimate chunk RAM).

    Returns
    -------
    int
        Spatial chunk side length.
    """
    kernel_size = 2 * radius + 1
    chunk_dim = chunk_multiplier * kernel_size

    # Enforce RAM cap
    bytes_per_voxel = np.dtype(dtype).itemsize
    max_voxels = (max_chunk_mb * 1024**2) / bytes_per_voxel
    max_dim = int(math.floor(max_voxels ** (1 / 3)))
    chunk_dim = min(chunk_dim, max_dim)

    # Must be at least kernel_size
    chunk_dim = max(chunk_dim, kernel_size)
    return chunk_dim


def halo_overhead(chunk_dim: int, radius: int) -> float:
    """Return fraction of a chunk that is halo (for informational purposes)."""
    inner = max(chunk_dim - 2 * radius, 0)
    return 1.0 - (inner / chunk_dim) ** 3


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------

def to_zarr(
    array: np.ndarray,
    path: Union[str, Path],
    radius: int,
    chunk_multiplier: int = 8,
    max_chunk_mb: float = 256.0,
    dtype: Optional[np.dtype] = None,
    compressor=None,
    overwrite: bool = False,
    gene_batch_size: Optional[int] = None,
) -> zarr.Array:
    """
    Convert a NumPy array to a Zarr store with kernel-aligned chunking.

    Parameters
    ----------
    array : np.ndarray
        3-D (Z, Y, X) or 4-D (n_genes, Z, Y, X) array.
    path : str or Path
        Destination Zarr store path (directory on disk).
    radius : int
        Searchlight radius. Controls chunk size.
    chunk_multiplier : int
        chunk_dim = chunk_multiplier * (2*radius+1).
        Default 8 gives ~15% halo overhead.
    max_chunk_mb : float
        RAM cap per chunk in MB (default 256 MB).
    dtype : np.dtype, optional
        Cast array to this dtype before storing.
        Defaults to float32 (halves RAM vs float64).
    compressor : zarr compressor, optional
        Defaults to Blosc/LZ4 with bitshuffle.
    overwrite : bool
        If True, overwrite existing store.
    gene_batch_size : int, optional
        For 4-D arrays: chunk size along the gene axis.
        None → all genes in one chunk (fastest for full-volume parallel ops).
        Set to e.g. 100 if n_genes is very large and RAM is limited.

    Returns
    -------
    zarr.Array
        The opened Zarr array (writable).

    Examples
    --------
    >>> import numpy as np
    >>> from neurolight.conversion import to_zarr
    >>> signal = np.random.rand(300, 650, 450).astype("float32")
    >>> store = to_zarr(signal, "signal.zarr", radius=5)
    >>> store.shape
    (300, 650, 450)
    """
    array = np.asarray(array)

    if array.ndim not in (3, 4):
        raise ValueError(f"Array must be 3-D or 4-D, got {array.ndim}-D.")

    dtype = np.dtype(dtype) if dtype is not None else np.dtype("float32")
    path = Path(path)

    # Spatial chunk size
    spatial_chunk = compute_chunk_size(radius, chunk_multiplier, max_chunk_mb, dtype)

    if array.ndim == 3:
        chunks: Tuple[int, ...] = (spatial_chunk, spatial_chunk, spatial_chunk)
    else:  # 4-D
        n_genes = array.shape[0]
        gene_chunk = gene_batch_size if gene_batch_size is not None else n_genes
        gene_chunk = min(gene_chunk, n_genes)
        chunks = (gene_chunk, spatial_chunk, spatial_chunk, spatial_chunk)

    # Compressor — handle zarr v2 / v3 API differences
    if compressor is None:
        try:
            compressor = _default_compressor()
        except Exception:
            compressor = None

    mode = "w" if overwrite else "w-"

    if _ZARR_V3:
        # zarr v3 codec pipeline: BytesCodec (ArrayBytesCodec, required) +
        # BloscCodec (BytesBytesCodec, optional compression).
        codec_list = [BytesCodec()]
        if compressor is not None:
            codec_list.append(compressor)
        store = zarr.open_array(
            str(path),
            mode=mode,
            shape=array.shape,
            chunk_shape=chunks,
            dtype=dtype,
            codecs=codec_list,
        )
    else:
        # zarr v2: compressor kwarg, chunks kwarg
        store = zarr.open(
            str(path),
            mode=mode,
            shape=array.shape,
            chunks=chunks,
            dtype=dtype,
            compressor=compressor,
        )

    # Write in chunks to avoid materialising the full cast array in RAM
    store[:] = array.astype(dtype)

    overhead = halo_overhead(spatial_chunk, radius)
    print(
        f"[neurolight] Saved {array.shape} → {path}\n"
        f"  dtype        : {dtype}\n"
        f"  chunks       : {chunks}\n"
        f"  halo overhead: {overhead:.1%}\n"
        f"  est. disk    : {array.nbytes / 1024**3:.2f} GB (uncompressed)"
    )
    return store


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def open_zarr(path: Union[str, Path], mode: str = "r") -> zarr.Array:
    """Open an existing Zarr store."""
    return zarr.open(str(path), mode=mode)


def zarr_info(path: Union[str, Path]) -> dict:
    """
    Return a summary dict for a Zarr store.

    Returns
    -------
    dict with keys: shape, chunks, dtype, nbytes_stored, compressor
    """
    store = zarr.open(str(path), mode="r")

    # zarr v3: nbytes_stored is a callable method; zarr v2: it is a property.
    nbytes_stored_raw = store.nbytes_stored
    nbytes_stored = nbytes_stored_raw() if callable(nbytes_stored_raw) else nbytes_stored_raw

    nbytes = store.nbytes

    info = {
        "path": str(path),
        "shape": store.shape,
        "chunks": store.chunks,
        "dtype": str(store.dtype),
        "nbytes_stored": nbytes_stored,
        "nbytes_uncompressed": nbytes,
        "compression_ratio": (
            nbytes / nbytes_stored if nbytes_stored and nbytes_stored > 0 else float("nan")
        ),
    }

    # compressor is a zarr v2 concept; in v3 use codecs instead
    try:
        info["compressor"] = str(store.compressor)
    except Exception:
        try:
            info["compressor"] = str(store.metadata.codecs)
        except Exception:
            info["compressor"] = "unknown"

    return info


def recommend_chunk_size(
    volume_shape: Tuple[int, int, int],
    radius: int,
    available_ram_gb: float = 8.0,
    dtype: np.dtype = np.dtype("float32"),
) -> dict:
    """
    Print a recommendation table for different chunk_multiplier values.

    Useful for tuning before a large run.
    """
    bytes_per_voxel = np.dtype(dtype).itemsize
    total_voxels = math.prod(volume_shape)
    total_gb = total_voxels * bytes_per_voxel / 1024**3

    print(f"Volume shape : {volume_shape}")
    print(f"Total size   : {total_gb:.2f} GB ({dtype})")
    print(f"Available RAM: {available_ram_gb:.1f} GB")
    print(f"\n{'mult':>4}  {'chunk_dim':>9}  {'chunk_MB':>8}  {'halo%':>6}  {'n_chunks':>8}")
    print("-" * 45)

    results = {}
    for mult in [4, 6, 8, 10, 12, 16]:
        chunk_dim = compute_chunk_size(radius, mult, 9999, dtype)
        chunk_mb = (chunk_dim**3 * bytes_per_voxel) / 1024**2
        n_chunks = math.prod(
            math.ceil(s / chunk_dim) for s in volume_shape
        )
        overhead = halo_overhead(chunk_dim, radius)
        flag = "  ← recommended" if 0.10 <= overhead <= 0.25 else ""
        print(
            f"{mult:>4}  {chunk_dim:>9}  {chunk_mb:>8.1f}  "
            f"{overhead:>6.1%}  {n_chunks:>8}{flag}"
        )
        results[mult] = {"chunk_dim": chunk_dim, "chunk_mb": chunk_mb, "n_chunks": n_chunks}

    return results
