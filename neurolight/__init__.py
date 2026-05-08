"""
neurolight
==========
Spatial searchlight correlation analysis between neural signals and
gene expression in volumetric brain atlas space.

Inspired by the fMRI searchlight (Kriegeskorte et al., 2006), adapted for
paired 3-D volumes with a vectorised, Dask-parallel, Zarr-backed pipeline.

Quick start
-----------
>>> import numpy as np
>>> from neurolight import to_zarr, run_searchlight, SearchlightViz

>>> # 1. Convert raw arrays to Zarr (kernel-aligned chunking)
>>> neuro = np.random.rand(300, 650, 450).astype("float32")
>>> gene  = np.random.rand(300, 650, 450).astype("float32")
>>> to_zarr(neuro, "neuro.zarr", radius=5, overwrite=True)
>>> to_zarr(gene,  "gene.zarr",  radius=5, overwrite=True)

>>> # 2. Run searchlight
>>> r_map, p_map = run_searchlight("neuro.zarr", "gene.zarr", radius=5)

>>> # 3. Visualise
>>> viz = SearchlightViz(r_map, p_map)
>>> viz.slices(axis=2)
>>> viz.glass_brain()
"""

__version__ = "0.1.0"
__author__  = "Kentaro"

from .conversion  import to_zarr, open_zarr, zarr_info, recommend_chunk_size
from .kernels     import SphereKernel, BoxKernel, CustomKernel, make_kernel
from .searchlight import SearchlightCorrelation, run_searchlight
from .stats       import pvalues_from_r, fdr_correction, threshold_map
from .visualization import (
    SearchlightViz,
    # atlas-aware (brainvis-powered)
    plot_atlas_slice,
    plot_atlas_orthogonal,
    plot_region_profile,
    plot_atlas_interactive,
    # atlas-free (matplotlib)
    plot_slices,
    plot_orthogonal,
    plot_glass_brain,
    plot_gene_comparison,
    plot_histogram,
    # interactive (plotly)
    plot_interactive,
)

__all__ = [
    # Conversion
    "to_zarr",
    "open_zarr",
    "zarr_info",
    "recommend_chunk_size",
    # Kernels
    "SphereKernel",
    "BoxKernel",
    "CustomKernel",
    "make_kernel",
    # Searchlight
    "SearchlightCorrelation",
    "run_searchlight",
    # Stats
    "pvalues_from_r",
    "fdr_correction",
    "threshold_map",
    # Visualisation — atlas-aware (brainvis)
    "SearchlightViz",
    "plot_atlas_slice",
    "plot_atlas_orthogonal",
    "plot_region_profile",
    "plot_atlas_interactive",
    # Visualisation — atlas-free (matplotlib)
    "plot_slices",
    "plot_orthogonal",
    "plot_glass_brain",
    "plot_gene_comparison",
    "plot_histogram",
    # Visualisation — interactive (plotly)
    "plot_interactive",
]
