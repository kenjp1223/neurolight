"""
searchlight.py
--------------
Core searchlight correlation engine.

Algorithm
---------
For each voxel v, compute Pearson r between the neural signal and gene
expression within a local neighbourhood N(v) defined by a kernel.

The naive loop over ~88 M voxels is replaced by decomposing Pearson r into
sliding-window sums that can be evaluated for ALL voxels simultaneously:

    r = cov(X, Y) / sqrt(var(X) * var(Y))

    where every term is a local mean computable via
        - uniform_filter   (box kernel,    O(V),        separable)
        - convolve         (sphere kernel, O(V * K),    C-level loop)
        - fftconvolve      (sphere kernel, O(V log V),  for large radii)

Dask map_overlap parallelises the computation across spatial chunks.
The gene dimension is vectorised inside each chunk (no Python loop over genes).

Public API
----------
    SearchlightCorrelation   – main class
    run_searchlight()        – functional convenience wrapper
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional, Tuple, Union

import dask.array as da
import numpy as np
import zarr
from scipy.ndimage import convolve, uniform_filter
from scipy.signal import fftconvolve

_ZARR_V3 = int(zarr.__version__.split(".")[0]) >= 3

from .kernels import BaseKernel, BoxKernel, SphereKernel, make_kernel


# ---------------------------------------------------------------------------
# Low-level chunk functions (called by Dask map_overlap)
# ---------------------------------------------------------------------------

def _pearson_from_moments(
    mu_x: np.ndarray,
    mu_y: np.ndarray,
    mu_xy: np.ndarray,
    mu_x2: np.ndarray,
    mu_y2: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Assemble Pearson r from pre-computed local means."""
    cov   = mu_xy - mu_x * mu_y
    var_x = mu_x2 - mu_x**2
    var_y = mu_y2 - mu_y**2
    r = cov / np.sqrt(var_x * var_y + eps)
    return np.clip(r, -1.0, 1.0).astype(np.float32)


def _sliding_pearson_box_3d(
    neuro: np.ndarray,
    gene: np.ndarray,
    kernel_size: int,
) -> np.ndarray:
    """
    Box-kernel searchlight for a single gene pair (3-D chunks).

    uniform_filter is separable → O(V) regardless of kernel_size.
    """
    X = neuro.astype(np.float64)
    Y = gene.astype(np.float64)
    k = kernel_size

    mu_x  = uniform_filter(X,    size=k)
    mu_x2 = uniform_filter(X**2, size=k)
    mu_y  = uniform_filter(Y,    size=k)
    mu_xy = uniform_filter(X * Y, size=k)
    mu_y2 = uniform_filter(Y**2, size=k)

    return _pearson_from_moments(mu_x, mu_y, mu_xy, mu_x2, mu_y2)


def _sliding_pearson_box_4d(
    neuro: np.ndarray,
    genes: np.ndarray,
    kernel_size: int,
) -> np.ndarray:
    """
    Box-kernel searchlight for ALL genes simultaneously (4-D).

    genes shape: (n_genes, Z, Y, X)
    size=(1, k, k, k) → filters spatial dims only, gene dim is identity.
    Returns: (n_genes, Z, Y, X)
    """
    X  = neuro.astype(np.float64)           # (Z, Y, X)
    Yg = genes.astype(np.float64)           # (n_genes, Z, Y, X)
    k  = kernel_size
    k4 = (1, k, k, k)

    mu_x  = uniform_filter(X,    size=k)[np.newaxis]   # (1, Z, Y, X)
    mu_x2 = uniform_filter(X**2, size=k)[np.newaxis]

    mu_y  = uniform_filter(Yg,        size=k4)
    mu_xy = uniform_filter(X * Yg,    size=k4)         # X broadcasts
    mu_y2 = uniform_filter(Yg**2,     size=k4)

    return _pearson_from_moments(mu_x, mu_y, mu_xy, mu_x2, mu_y2)


def _sliding_pearson_sphere_3d(
    neuro: np.ndarray,
    gene: np.ndarray,
    kernel_norm: np.ndarray,
) -> np.ndarray:
    """
    Sphere-kernel searchlight for a single gene pair.

    convolve() runs in C; for radius > 10 use fftconvolve (handled upstream).
    """
    X = neuro.astype(np.float64)
    Y = gene.astype(np.float64)
    kn = kernel_norm.astype(np.float64)

    mode = "reflect"
    mu_x  = convolve(X,    kn, mode=mode)
    mu_x2 = convolve(X**2, kn, mode=mode)
    mu_y  = convolve(Y,    kn, mode=mode)
    mu_xy = convolve(X * Y, kn, mode=mode)
    mu_y2 = convolve(Y**2, kn, mode=mode)

    return _pearson_from_moments(mu_x, mu_y, mu_xy, mu_x2, mu_y2)


def _sliding_pearson_sphere_4d(
    neuro: np.ndarray,
    genes: np.ndarray,
    kernel_norm: np.ndarray,
) -> np.ndarray:
    """
    Sphere-kernel searchlight for ALL genes simultaneously (4-D).

    Applies 3-D sphere convolution per-gene using a 4-D kernel with size=1
    along the gene axis (identity on that axis).
    genes shape: (n_genes, Z, Y, X)
    """
    X  = neuro.astype(np.float64)
    Yg = genes.astype(np.float64)
    kn = kernel_norm.astype(np.float64)

    # 4-D kernel: identity in gene dim, sphere in spatial dims
    kn4 = kn[np.newaxis]  # (1, d, d, d)  — identity along axis-0

    mode = "reflect"
    mu_x  = convolve(X,    kn, mode=mode)[np.newaxis]
    mu_x2 = convolve(X**2, kn, mode=mode)[np.newaxis]
    mu_y  = convolve(Yg,       kn4, mode=mode)
    mu_xy = convolve(X * Yg,   kn4, mode=mode)
    mu_y2 = convolve(Yg**2,    kn4, mode=mode)

    return _pearson_from_moments(mu_x, mu_y, mu_xy, mu_x2, mu_y2)


# ---------------------------------------------------------------------------
# Wrapper that Dask will call per chunk
# ---------------------------------------------------------------------------

def _chunk_fn_3d(neuro_block, gene_block, kernel, kernel_size, kernel_norm):
    """Dispatch to box or sphere 3-D chunk function."""
    if isinstance(kernel, BoxKernel):
        return _sliding_pearson_box_3d(neuro_block, gene_block, kernel_size)
    else:
        return _sliding_pearson_sphere_3d(neuro_block, gene_block, kernel_norm)


def _chunk_fn_4d(neuro_block, gene_block, kernel, kernel_size, kernel_norm):
    """Dispatch to box or sphere 4-D chunk function."""
    if isinstance(kernel, BoxKernel):
        return _sliding_pearson_box_4d(neuro_block, gene_block, kernel_size)
    else:
        return _sliding_pearson_sphere_4d(neuro_block, gene_block, kernel_norm)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class SearchlightCorrelation:
    """
    Spatial searchlight Pearson correlation between a neural signal volume
    and one or more gene expression volumes.

    Parameters
    ----------
    neuro_path : str, Path, or np.ndarray
        3-D neural signal. Can be a Zarr store path or a NumPy array.
    gene_path : str, Path, or np.ndarray
        Gene expression. 3-D (Z, Y, X) for single gene, or
        4-D (n_genes, Z, Y, X) for multi-gene. Zarr path or NumPy array.
    radius : int
        Searchlight radius in voxels (default 5).
    kernel : {'sphere', 'box'} or BaseKernel instance
        Kernel shape. 'sphere' is anatomically faithful; 'box' is faster.
    mask : np.ndarray or None
        Boolean brain mask (Z, Y, X). Voxels outside the mask are set to NaN
        in the output. Does not reduce computation in the vectorised path
        (use chunking for that), but greatly reduces output noise.
    n_workers : int
        Number of Dask workers (threads). -1 uses all available CPUs.
    scheduler : str
        Dask scheduler: 'synchronous', 'threads', 'processes'.
        'threads' is best for numpy/scipy workloads (GIL released in C).

    Examples
    --------
    >>> sl = SearchlightCorrelation("neuro.zarr", "genes.zarr", radius=5)
    >>> r_map, p_map = sl.run(output_path="results.zarr")
    """

    def __init__(
        self,
        neuro_path: Union[str, Path, np.ndarray],
        gene_path: Union[str, Path, np.ndarray],
        radius: int = 5,
        kernel: Union[str, BaseKernel] = "sphere",
        mask: Optional[np.ndarray] = None,
        n_workers: int = -1,
        scheduler: str = "threads",
    ) -> None:
        self.radius = radius
        self.mask = mask
        self.n_workers = n_workers
        self.scheduler = scheduler

        # Resolve kernel
        if isinstance(kernel, str):
            self.kernel = make_kernel(kernel, radius)
        elif isinstance(kernel, BaseKernel):
            self.kernel = kernel
        else:
            raise TypeError("kernel must be 'sphere', 'box', or a BaseKernel instance.")

        # Load arrays as Dask arrays
        self._neuro_da = self._load(neuro_path, expected_ndim=3)
        self._gene_da  = self._load(gene_path,  expected_ndim=(3, 4))

        # Validate shapes
        spatial_neuro = self._neuro_da.shape
        spatial_gene  = self._gene_da.shape[-3:]
        if spatial_neuro != spatial_gene:
            raise ValueError(
                f"Spatial shape mismatch: neuro={spatial_neuro}, gene={spatial_gene}"
            )

        self._is_multigene = self._gene_da.ndim == 4
        self._n_genes = self._gene_da.shape[0] if self._is_multigene else 1

    # -- loading helpers ----------------------------------------------------

    @staticmethod
    def _load(
        source: Union[str, Path, np.ndarray],
        expected_ndim: Union[int, tuple],
    ) -> da.Array:
        """Load a source (zarr path or numpy array) as a Dask array."""
        if isinstance(source, (str, Path)):
            z = zarr.open(str(source), mode="r")
            if _ZARR_V3:
                # da.from_zarr() uses the zarr v2 chunk-reading protocol and
                # silently returns zeros when passed a zarr v3 Array object.
                # da.from_array() uses the numpy-compatible __getitem__ interface
                # which works correctly with zarr v3.
                arr = da.from_array(z, chunks="auto")
            else:
                arr = da.from_zarr(z)
        elif isinstance(source, np.ndarray):
            arr = da.from_array(source, chunks="auto")
        elif isinstance(source, da.Array):
            arr = source
        else:
            raise TypeError(
                f"Expected str, Path, ndarray, or dask array; got {type(source)}"
            )

        ndims = (expected_ndim,) if isinstance(expected_ndim, int) else expected_ndim
        if arr.ndim not in ndims:
            raise ValueError(
                f"Expected {expected_ndim}-D array, got {arr.ndim}-D."
            )
        return arr

    # -- rechunking helpers -------------------------------------------------

    def _rechunk_for_overlap(self) -> Tuple[da.Array, da.Array]:
        """
        Rechunk arrays so spatial dims have uniform chunks and all genes
        are in a single gene-axis chunk (for maximum gene parallelism).
        """
        # Infer spatial chunk size from the neuro array
        spatial_chunks = self._neuro_da.chunks
        c0, c1, c2 = (
            int(np.median(c)) for c in spatial_chunks
        )

        neuro = self._neuro_da.rechunk({0: c0, 1: c1, 2: c2})

        if self._is_multigene:
            n_genes = self._gene_da.shape[0]
            gene = self._gene_da.rechunk({0: n_genes, 1: c0, 2: c1, 3: c2})
        else:
            gene = self._gene_da.rechunk({0: c0, 1: c1, 2: c2})

        return neuro, gene

    # -- main computation ---------------------------------------------------

    def run(
        self,
        output_path: Optional[Union[str, Path]] = None,
        compute_pvalues: bool = True,
        overwrite: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Execute the searchlight analysis.

        Parameters
        ----------
        output_path : str or Path, optional
            If given, write r_map (and p_map if compute_pvalues=True) to Zarr.
        compute_pvalues : bool
            Whether to compute p-values via t-distribution (adds minimal cost).
        overwrite : bool
            Overwrite existing output Zarr.

        Returns
        -------
        r_map : np.ndarray
            Correlation map. Shape (Z, Y, X) or (n_genes, Z, Y, X).
        p_map : np.ndarray or None
            Two-tailed p-value map, same shape as r_map. None if not requested.
        """
        from .stats import pvalues_from_r

        neuro, gene = self._rechunk_for_overlap()
        depth = {i: self.radius for i in range(-3, 0)}  # spatial dims

        kernel_size   = self.kernel.kernel_size
        kernel_norm   = self.kernel.normalized
        kernel_obj    = self.kernel

        # Build the map_overlap call
        if self._is_multigene:
            # gene: (n_genes, Z, Y, X) — halo only on spatial dims
            depth_4d = {0: 0, 1: self.radius, 2: self.radius, 3: self.radius}
            boundary  = {0: "none", 1: "reflect", 2: "reflect", 3: "reflect"}

            r_da = self._map_overlap_multigene(neuro, gene, kernel_obj, kernel_size, kernel_norm)
        else:
            r_da = da.map_overlap(
                lambda n, g: _chunk_fn_3d(n, g, kernel_obj, kernel_size, kernel_norm),
                neuro,
                gene,
                depth=self.radius,
                boundary="reflect",
                dtype=np.float32,
            )

        # Compute
        print(f"[neurolight] Running searchlight: kernel={self.kernel}, n_genes={self._n_genes}")
        import dask

        with dask.config.set(scheduler=self.scheduler):
            r_map = r_da.compute()

        # Apply brain mask
        if self.mask is not None:
            m = self.mask.astype(bool)
            if self._is_multigene:
                r_map[:, ~m] = np.nan
            else:
                r_map[~m] = np.nan

        # p-values
        p_map = None
        if compute_pvalues:
            p_map = pvalues_from_r(r_map, n=self.kernel.n_voxels)

        # Persist to disk
        if output_path is not None:
            self._save(r_map, p_map, output_path, overwrite)

        return r_map, p_map

    def _map_overlap_multigene(
        self,
        neuro: da.Array,
        genes: da.Array,
        kernel: BaseKernel,
        kernel_size: int,
        kernel_norm: np.ndarray,
    ) -> da.Array:
        """
        Handle the mixed 3-D neuro + 4-D gene case by broadcasting neuro
        to match the gene array's chunk structure.

        Strategy: tile neuro to (1, Z, Y, X), concatenate with genes along
        axis-0, then split inside the chunk function. This lets us use a
        single map_overlap call on a purely 4-D array.
        """
        # Expand neuro to 4-D: (1, Z, Y, X)
        neuro_4d = neuro[np.newaxis]  # dask supports this
        neuro_4d = neuro_4d.rechunk(
            {0: 1, 1: genes.chunks[1][0], 2: genes.chunks[2][0], 3: genes.chunks[3][0]}
        )

        # Stack along axis-0: (1 + n_genes, Z, Y, X)
        stacked = da.concatenate([neuro_4d, genes], axis=0)

        depth_4d = (0, self.radius, self.radius, self.radius)

        def _unpack_and_compute(block):
            n_block = block[0]           # (Z+halo, Y+halo, X+halo)
            g_block = block[1:]          # (n_genes, Z+halo, Y+halo, X+halo)
            r_genes = _chunk_fn_4d(n_block, g_block, kernel, kernel_size, kernel_norm)
            # Prepend a zero placeholder so axis-0 size stays (1 + n_genes).
            # map_overlap requires the function output to have the same axis-0
            # size as the input block; r_da[1:] removes it afterwards.
            dummy = np.zeros_like(r_genes[:1])
            return np.concatenate([dummy, r_genes], axis=0)

        r_da = da.map_overlap(
            _unpack_and_compute,
            stacked,
            depth={0: 0, 1: self.radius, 2: self.radius, 3: self.radius},
            boundary={0: "none", 1: "reflect", 2: "reflect", 3: "reflect"},
            dtype=np.float32,
            trim=True,
        )
        # Drop the placeholder neuro row; remaining rows are the gene r-maps.
        return r_da[1:]

    @staticmethod
    def _save(
        r_map: np.ndarray,
        p_map: Optional[np.ndarray],
        path: Union[str, Path],
        overwrite: bool,
    ) -> None:
        """Save r_map and optionally p_map to a Zarr group."""
        path = Path(path)
        mode = "w" if overwrite else "w-"
        root = zarr.open_group(str(path), mode=mode)
        if _ZARR_V3:
            # zarr v3: create_dataset removed; use create_array
            root.create_array("r_map", data=r_map, overwrite=overwrite)
            if p_map is not None:
                root.create_array("p_map", data=p_map, overwrite=overwrite)
        else:
            root.create_dataset("r_map", data=r_map, chunks=True, overwrite=overwrite)
            if p_map is not None:
                root.create_dataset("p_map", data=p_map, chunks=True, overwrite=overwrite)
        print(f"[neurolight] Results saved → {path}")

    # -- convenience --------------------------------------------------------

    @property
    def volume_shape(self) -> Tuple[int, ...]:
        return tuple(self._neuro_da.shape)

    @property
    def n_genes(self) -> int:
        return self._n_genes

    def __repr__(self) -> str:
        return (
            f"SearchlightCorrelation(\n"
            f"  volume      = {self.volume_shape},\n"
            f"  n_genes     = {self.n_genes},\n"
            f"  kernel      = {self.kernel},\n"
            f"  scheduler   = {self.scheduler},\n"
            f"  n_workers   = {self.n_workers}\n"
            f")"
        )


# ---------------------------------------------------------------------------
# Functional convenience wrapper
# ---------------------------------------------------------------------------

def run_searchlight(
    neuro: Union[str, Path, np.ndarray],
    gene: Union[str, Path, np.ndarray],
    radius: int = 5,
    kernel: str = "sphere",
    mask: Optional[np.ndarray] = None,
    output_path: Optional[Union[str, Path]] = None,
    compute_pvalues: bool = True,
    n_workers: int = -1,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    One-shot functional wrapper around SearchlightCorrelation.

    Parameters
    ----------
    neuro : path or array
        Neural signal, shape (Z, Y, X).
    gene : path or array
        Gene expression, shape (Z, Y, X) or (n_genes, Z, Y, X).
    radius : int
        Searchlight radius in voxels.
    kernel : {'sphere', 'box'}
        Kernel shape.
    mask : np.ndarray, optional
        Brain mask (Z, Y, X), boolean.
    output_path : path, optional
        Write results Zarr here.
    compute_pvalues : bool
        Also return a p-value map.
    n_workers : int
        Dask workers (-1 = all CPUs).

    Returns
    -------
    r_map : np.ndarray
    p_map : np.ndarray or None

    Examples
    --------
    >>> r, p = run_searchlight("neuro.zarr", "genes.zarr", radius=5)
    """
    sl = SearchlightCorrelation(
        neuro_path=neuro,
        gene_path=gene,
        radius=radius,
        kernel=kernel,
        mask=mask,
        n_workers=n_workers,
    )
    return sl.run(output_path=output_path, compute_pvalues=compute_pvalues)
