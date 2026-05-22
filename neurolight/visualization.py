"""
visualization.py
----------------
Plotting utilities for searchlight r-maps and p-maps.

Two rendering backends are supported and selected automatically:

  1. brainvis (kenjp1223/brainvis) — used when `brain_vis` is importable.
     Provides atlas-aware rendering via overlap_contour, set_transparency,
     and the interactive Dash sunburst explorer (create_dash_app).

  2. matplotlib / plotly — always-available fallback with full features.

brainvis is used for:
  - plot_atlas_slice()        overlap_contour() colorises the r-map slice
                              and overlays atlas region contours on top
  - plot_atlas_orthogonal()   same, three planes
  - plot_atlas_interactive()  create_dash_app() launches the full Dash
                              sunburst app linked to the r-map volume
  - set_transparency()        applies brain mask to RGBA outputs

matplotlib is used for everything else (and as a fallback when brainvis
is not installed).

Public API
----------
  # brainvis-powered (atlas-aware)
  plot_atlas_slice(r_map, atlas_img, ...)
  plot_atlas_orthogonal(r_map, atlas_img, center, ...)
  plot_region_profile(r_map, atlas_img, atlas_df, region_id, ...)
  plot_atlas_interactive(r_map, atlas_img, atlas_df, outputpath, ...)

  # matplotlib-powered (no atlas required)
  plot_slices(r_map, ...)
  plot_orthogonal(r_map, center, ...)
  plot_glass_brain(r_map, ...)
  plot_gene_comparison(r_maps, ...)
  plot_histogram(r_map, ...)

  # plotly interactive slider
  plot_interactive(r_map, ...)

  # OOP convenience wrapper
  SearchlightViz
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# brainvis imports  (kenjp1223/brainvis)
# ---------------------------------------------------------------------------
try:
    from brain_vis.overlay import overlap_contour          # slice coloriser + atlas contour
    from brain_vis.rgba   import set_transparency          # alpha-mask RGBA images
    from brain_vis.regions import (
        create_mask_for_region,                            # boolean mask per atlas region
        get_subregions,                                    # recursive region-tree traversal
    )
    from brain_vis.sunburst_app import create_dash_app     # interactive Dash explorer
    _HAS_BRAINVIS = True
except ImportError:
    _HAS_BRAINVIS = False

# ---------------------------------------------------------------------------
# matplotlib
# ---------------------------------------------------------------------------
try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from matplotlib.figure import Figure
    _HAS_MPL = True
except ImportError:                                        # pragma: no cover
    _HAS_MPL = False
    warnings.warn("matplotlib not found — install it for visualization support.")

# ---------------------------------------------------------------------------
# plotly (optional)
# ---------------------------------------------------------------------------
try:
    import plotly.graph_objects as go
    _HAS_PLOTLY = True
except ImportError:
    _HAS_PLOTLY = False


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

# Allen CCF convention: dim0 = A-P, dim1 = D-V, dim2 = L-R
# Slicing along axis i produces a 2-D plane perpendicular to that axis.
AXIS_NAMES  = {0: "Coronal",       1: "Horizontal",  2: "Sagittal"}
AXIS_LABELS = {0: ("D-V", "L-R"),  1: ("A-P", "L-R"), 2: ("A-P", "D-V")}
# For a (Z, Y, X) volume each slice already has the correct dim order for
# imshow WITHOUT transposing: axis-0 slice → (Y, X) = (D-V, L-R); etc.


def _diverging_norm(vmin: float = -1.0, vmax: float = 1.0):
    """Symmetric diverging normalisation centred at 0."""
    if not _HAS_MPL:
        return None, None
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    return "RdBu_r", norm


def _require_mpl():
    if not _HAS_MPL:
        raise ImportError("matplotlib is required. pip install matplotlib")


def _require_brainvis():
    if not _HAS_BRAINVIS:
        raise ImportError(
            "brain_vis is required for atlas-aware plots.\n"
            "  pip install git+https://github.com/kenjp1223/brainvis.git"
        )


def _take_slice(vol: np.ndarray, axis: int, index: int) -> np.ndarray:
    """Extract a 2-D slice from a 3-D volume."""
    return np.take(vol, index, axis=axis)


def _to_3d(arr: np.ndarray) -> np.ndarray:
    """If 4-D (n_genes, Z, Y, X), return gene-0 slice."""
    if arr.ndim == 4:
        warnings.warn(
            "4-D array detected — showing gene index 0. "
            "Pass r_map[gene_idx] to select a specific gene."
        )
        return arr[0]
    return arr


# ===========================================================================
# ── brainvis-powered functions (atlas-aware) ─────────────────────────────
# ===========================================================================

def plot_atlas_slice(
    r_map: np.ndarray,
    atlas_img: np.ndarray,
    axis: int = 2,
    index: Optional[int] = None,
    p_map: Optional[np.ndarray] = None,
    alpha_threshold: float = 0.05,
    cmin: float = -1.0,
    cmax: float = 1.0,
    colormap=None,
    brain_mask: Optional[np.ndarray] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> "Figure":
    """
    Render one slice of the r-map with atlas region contours overlaid,
    using brainvis's overlap_contour().

    The r-map slice is colourised with a diverging coolwarm colourmap
    (red = positive correlation, blue = negative).  The atlas annotation
    slice is rendered as a grey contour layer on top via overlap_contour().
    Non-significant voxels (p > alpha_threshold) are made transparent via
    set_transparency().

    Parameters
    ----------
    r_map : np.ndarray  (Z, Y, X)
        Correlation map.
    atlas_img : np.ndarray  (Z, Y, X)
        Integer-labelled atlas annotation volume (same spatial shape as r_map).
    axis : int
        Slicing axis: 0=coronal, 1=sagittal, 2=axial.
    index : int, optional
        Slice index. Defaults to the mid-plane.
    p_map : np.ndarray, optional
        P-value map. Non-significant voxels will be made transparent.
    alpha_threshold : float
        P-value threshold for significance (default 0.05).
    cmin, cmax : float
        Colour scale limits (default ±1 for Pearson r).
    colormap : matplotlib colormap, optional
        Defaults to plt.cm.coolwarm.
    brain_mask : np.ndarray (bool), optional
        Voxels outside the mask are made fully transparent.
    save_path : path, optional
        Save the rendered slice as a TIFF (passed directly to overlap_contour).
    show : bool
        Display via matplotlib imshow after rendering.

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_brainvis()
    _require_mpl()

    r_map = _to_3d(r_map)
    if colormap is None:
        colormap = plt.cm.coolwarm

    idx = index if index is not None else r_map.shape[axis] // 2

    # Extract 2-D slices
    r_slice     = _take_slice(r_map,    axis, idx).astype(np.float32)
    atlas_slice = _take_slice(atlas_img, axis, idx).astype(np.float32)

    # overlap_contour: colourises r_slice and overlays atlas contour on top
    # Returns: (base_adj [H,W], overlayed [H,W,4] RGBA float)
    outputpath = str(save_path) if save_path else False
    _, overlayed = overlap_contour(
        base_image    = r_slice,
        overlap_image = atlas_slice,
        cmin          = cmin,
        cmax          = cmax,
        outputpath    = outputpath,
        colormap      = colormap,
    )

    # Convert RGBA float [0,1] → uint8 for set_transparency
    rgba_uint8 = (np.clip(overlayed, 0, 1) * 255).astype(np.uint8)

    # Apply significance mask: transparent where p > threshold
    if p_map is not None:
        p_slice  = _take_slice(p_map, axis, idx)
        insig    = (p_slice > alpha_threshold) | np.isnan(p_slice)
        rgba_uint8 = set_transparency(rgba_uint8, insig)

    # Apply brain mask: transparent outside the brain
    if brain_mask is not None:
        m_slice    = _take_slice(brain_mask.astype(bool), axis, idx)
        rgba_uint8 = set_transparency(rgba_uint8, ~m_slice)

    # Render with matplotlib
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(rgba_uint8.swapaxes(0, 1), origin="lower", aspect="equal")
    ax.set_title(
        f"{AXIS_NAMES[axis]} slice {idx}  |  Searchlight r + atlas contours",
        fontsize=11,
    )
    ax.set_xlabel(AXIS_LABELS[axis][1], fontsize=9)
    ax.set_ylabel(AXIS_LABELS[axis][0], fontsize=9)

    # Colourbar (synthetic, since imshow already consumed RGBA)
    cmap_name, norm = _diverging_norm(cmin, cmax)
    sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
    fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.04, label="Pearson r")

    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_atlas_orthogonal(
    r_map: np.ndarray,
    atlas_img: np.ndarray,
    center: Optional[Tuple[int, int, int]] = None,
    p_map: Optional[np.ndarray] = None,
    alpha_threshold: float = 0.05,
    cmin: float = -1.0,
    cmax: float = 1.0,
    colormap=None,
    brain_mask: Optional[np.ndarray] = None,
    figsize: Tuple[float, float] = (16, 5),
    title: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> "Figure":
    """
    Three orthogonal planes (coronal / sagittal / axial) through `center`,
    each rendered with atlas contour overlay via brainvis overlap_contour().

    Parameters
    ----------
    r_map : np.ndarray  (Z, Y, X)
    atlas_img : np.ndarray  (Z, Y, X)
    center : (z, y, x), optional
        Defaults to volume mid-point.
    p_map, alpha_threshold, cmin, cmax, colormap, brain_mask : see plot_atlas_slice()
    figsize, title, save_path : standard plot parameters.

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_brainvis()
    _require_mpl()

    r_map = _to_3d(r_map)
    if colormap is None:
        colormap = plt.cm.coolwarm
    if center is None:
        center = tuple(s // 2 for s in r_map.shape)

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    cmap_name, norm = _diverging_norm(cmin, cmax)

    for ax_i, (axis, idx) in enumerate(zip([0, 1, 2], center)):
        r_slice     = _take_slice(r_map,     axis, idx).astype(np.float32)
        atlas_slice = _take_slice(atlas_img, axis, idx).astype(np.float32)

        _, overlayed = overlap_contour(
            base_image    = r_slice,
            overlap_image = atlas_slice,
            cmin          = cmin,
            cmax          = cmax,
            outputpath    = False,
            colormap      = colormap,
        )

        rgba_uint8 = (np.clip(overlayed, 0, 1) * 255).astype(np.uint8)

        if p_map is not None:
            p_slice    = _take_slice(p_map, axis, idx)
            insig      = (p_slice > alpha_threshold) | np.isnan(p_slice)
            rgba_uint8 = set_transparency(rgba_uint8, insig)

        if brain_mask is not None:
            m_slice    = _take_slice(brain_mask.astype(bool), axis, idx)
            rgba_uint8 = set_transparency(rgba_uint8, ~m_slice)

        axes[ax_i].imshow(rgba_uint8.swapaxes(0, 1), origin="lower", aspect="equal")
        axes[ax_i].set_title(
            f"{AXIS_NAMES[axis]}  idx={idx}", fontsize=10
        )
        axes[ax_i].axis("off")

    sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
    fig.colorbar(sm, ax=axes, fraction=0.018, pad=0.03, label="Pearson r")
    fig.suptitle(
        title or f"Orthogonal view  |  center={center}  |  r-map + atlas",
        fontsize=13,
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    return fig


def plot_region_profile(
    r_map: np.ndarray,
    atlas_img: np.ndarray,
    atlas_df,
    region_id: int,
    p_map: Optional[np.ndarray] = None,
    include_subregions: bool = True,
    id_col: str = "id",
    parent_id_col: str = "parent_id",
    figsize: Tuple[float, float] = (10, 4),
    title: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> "Figure":
    """
    Show the distribution and spatial profile of searchlight r-values
    within a specific brain atlas region (and optionally its sub-regions).

    Uses brainvis's create_mask_for_region() and get_subregions() to
    extract voxels belonging to the target region, then plots:
      - left  : histogram of r-values inside the region
      - right : mean r per axial slice through the region

    Parameters
    ----------
    r_map : np.ndarray  (Z, Y, X)
    atlas_img : np.ndarray  (Z, Y, X)
        Integer-labelled atlas volume.
    atlas_df : pd.DataFrame
        Region hierarchy table with at least `id_col` and `parent_id_col`.
    region_id : int
        Atlas region ID to profile.
    p_map : np.ndarray, optional
    include_subregions : bool
        If True, include all descendant regions (default True).
    id_col, parent_id_col : str
        Column names in atlas_df.
    figsize, title, save_path : standard plot parameters.

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_brainvis()
    _require_mpl()

    r_map = _to_3d(r_map)

    # Build boolean mask for the target region (+ sub-regions)
    region_mask = create_mask_for_region(
        atlas_id          = region_id,
        atlasimg          = atlas_img,
        atlas_df          = atlas_df,
        include_subregions= include_subregions,
        id_col            = id_col,
        parent_id_col     = parent_id_col,
    )

    r_region = r_map[region_mask]
    r_region = r_region[~np.isnan(r_region)]

    if r_region.size == 0:
        warnings.warn(f"No valid voxels found for region_id={region_id}.")
        return plt.figure()

    # Mean r per axial slice (axis=2) through the region
    n_slices    = r_map.shape[2]
    mean_r_per_slice = np.full(n_slices, np.nan)
    for z in range(n_slices):
        m = region_mask[:, :, z]
        if m.any():
            vals = r_map[:, :, z][m]
            mean_r_per_slice[z] = np.nanmean(vals)

    # Region name (if available in atlas_df)
    region_name = f"Region {region_id}"
    if "acronym" in atlas_df.columns:
        match = atlas_df.loc[atlas_df[id_col] == region_id, "acronym"]
        if not match.empty:
            region_name = match.iloc[0]

    fig, (ax_hist, ax_profile) = plt.subplots(1, 2, figsize=figsize)

    # Histogram
    ax_hist.hist(r_region, bins=50, color="#3d6fad", edgecolor="none", alpha=0.85)
    ax_hist.axvline(0,             color="black", lw=1, ls="--", alpha=0.6)
    ax_hist.axvline(r_region.mean(), color="#d62728", lw=1.5, ls="-",
                    label=f"mean r = {r_region.mean():.3f}")
    ax_hist.set_xlabel("Pearson r", fontsize=11)
    ax_hist.set_ylabel("Voxel count", fontsize=11)
    ax_hist.set_title(f"{region_name}  |  r distribution", fontsize=11)
    ax_hist.legend(fontsize=9)
    ax_hist.spines[["top", "right"]].set_visible(False)

    # Axial profile
    valid = ~np.isnan(mean_r_per_slice)
    ax_profile.plot(
        np.where(valid)[0],
        mean_r_per_slice[valid],
        color="#3d6fad", lw=1.8,
    )
    ax_profile.fill_between(
        np.where(valid)[0],
        mean_r_per_slice[valid],
        alpha=0.2, color="#3d6fad",
    )
    ax_profile.axhline(0, color="black", lw=1, ls="--", alpha=0.6)
    ax_profile.set_xlabel("Axial slice index", fontsize=11)
    ax_profile.set_ylabel("Mean Pearson r", fontsize=11)
    ax_profile.set_title(f"{region_name}  |  mean r per axial slice", fontsize=11)
    ax_profile.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        title or f"Region profile: {region_name}  (id={region_id})",
        fontsize=13,
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    return fig


def plot_atlas_interactive(
    r_map: np.ndarray,
    atlas_img: np.ndarray,
    atlas_df,
    outputpath: Union[str, Path],
    get_subregions_func: Optional[Callable] = None,
    colormap=None,
    tree_node_names: str = "acronym",
    tree_node_parents: str = "parent_acronym",
    data_variable: str = "mean_r",
    cmin: float = -1.0,
    cmax: float = 1.0,
    debug: bool = False,
):
    """
    Launch the brainvis interactive Dash sunburst explorer linked to the
    searchlight r-map.

    This creates a browser-based app where:
      - The sunburst chart shows the hierarchical atlas region tree.
      - Clicking a region highlights its voxels in the brain slice viewer.
      - The slice shows the r-map colourised with the atlas contour overlay.

    Before launching, the function computes the mean searchlight r per atlas
    region and adds it as a column in atlas_df (column name = data_variable),
    so the sunburst node colours reflect the average local correlation in each
    anatomical region.

    Parameters
    ----------
    r_map : np.ndarray  (Z, Y, X)
        Correlation map.
    atlas_img : np.ndarray  (Z, Y, X)
        Integer-labelled atlas annotation volume.
    atlas_df : pd.DataFrame
        Region hierarchy table. Must have columns for `tree_node_names`
        and `tree_node_parents`, plus an id column (default "id").
    outputpath : str or Path
        Directory for any output files written by the Dash app.
    get_subregions_func : callable, optional
        Custom subregion retrieval function. If None, uses brainvis's
        built-in get_subregions().
    colormap : matplotlib colormap, optional
        Defaults to plt.cm.coolwarm.
    tree_node_names : str
        Column in atlas_df holding region name/acronym (default "acronym").
    tree_node_parents : str
        Column in atlas_df holding parent region name (default "parent_acronym").
    data_variable : str
        Column name to add to atlas_df for the mean r per region (default "mean_r").
    cmin, cmax : float
        Colour scale limits for the r-map viewer.
    debug : bool
        Run Dash in debug mode.

    Returns
    -------
    The Dash app object (call .run() or .run_server() to launch).

    Examples
    --------
    >>> app = plot_atlas_interactive(
    ...     r_map, atlas_img, atlas_df,
    ...     outputpath="./dash_output",
    ... )
    >>> app.run(debug=True)
    """
    _require_brainvis()

    import pandas as pd

    r_map = _to_3d(r_map)

    # ── Compute mean r per atlas region ──────────────────────────────────
    atlas_df = atlas_df.copy()
    region_ids = atlas_df["id"].unique() if "id" in atlas_df.columns else []
    mean_r_per_region: Dict[int, float] = {}

    for rid in region_ids:
        mask = atlas_img == rid
        if mask.any():
            vals = r_map[mask]
            vals = vals[~np.isnan(vals)]
            mean_r_per_region[rid] = float(np.mean(vals)) if vals.size > 0 else np.nan
        else:
            mean_r_per_region[rid] = np.nan

    atlas_df[data_variable] = atlas_df["id"].map(mean_r_per_region)

    # ── Default subregion function ────────────────────────────────────────
    if get_subregions_func is None:
        def get_subregions_func(df, region_id):
            return get_subregions(df, region_id, return_original=True)

    if colormap is None:
        colormap = plt.cm.coolwarm

    Path(outputpath).mkdir(parents=True, exist_ok=True)

    # ── Launch Dash app ───────────────────────────────────────────────────
    app = create_dash_app(
        data_by_region       = atlas_df,
        data_by_img          = r_map,            # (Z, H, W) — the r-map volume
        annotated_atlas_img  = atlas_img,         # (Z, H, W) — atlas labels
        outputpath           = str(outputpath),
        get_subregions_func  = get_subregions_func,
        colormap             = colormap,
        tree_node_names      = tree_node_names,
        tree_node_parents    = tree_node_parents,
        data_variable        = data_variable,
        data_cmin            = cmin,
        data_cmax            = cmax,
        debug                = debug,
    )
    return app


# ===========================================================================
# ── matplotlib-powered functions (no atlas required) ─────────────────────
# ===========================================================================

def plot_slices(
    r_map: np.ndarray,
    p_map: Optional[np.ndarray] = None,
    axis: int = 0,
    indices: Optional[Sequence[int]] = None,
    n_slices: int = 12,
    alpha_threshold: float = 0.05,
    vmin: float = -1.0,
    vmax: float = 1.0,
    figsize: Optional[Tuple[float, float]] = None,
    title: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> "Figure":
    """
    Grid of 2-D slices through the r-map (matplotlib, no atlas required).

    Parameters
    ----------
    r_map : np.ndarray  (Z, Y, X) or (n_genes, Z, Y, X)
        If 4-D, only gene index 0 is shown.
    p_map : np.ndarray, optional
        Non-significant voxels are shaded grey.
    axis : int
        0=coronal, 1=sagittal, 2=axial.
    indices : sequence of int, optional
        Explicit slice indices. If None, n_slices evenly-spaced slices.
    n_slices : int
        Number of slices when indices is None (default 9 → 3×3 grid).
    alpha_threshold : float
        Significance threshold for p_map overlay.
    vmin, vmax : float
        Colour scale limits.
    figsize, title, save_path : standard plot parameters.

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()
    r_map = _to_3d(r_map)
    if p_map is not None and p_map.ndim == 4:
        p_map = p_map[0]

    vol_size = r_map.shape[axis]
    if indices is None:
        indices = np.linspace(0, vol_size - 1, n_slices, dtype=int).tolist()

    n   = len(indices)
    nc  = int(np.ceil(np.sqrt(n)))
    nr  = int(np.ceil(n / nc))
    figsize = figsize or (nc * 3.5, nr * 3.2)

    fig, axes = plt.subplots(nr, nc, figsize=figsize)
    axes = np.array(axes).ravel()
    cmap, norm = _diverging_norm(vmin, vmax)

    for ax, idx in zip(axes, indices):
        slc = _take_slice(r_map, axis, idx)
        # No transpose: a (Z,Y,X) slice already has the right axis order for
        # imshow.  axis=0 → (Y,X)=(D-V,L-R); axis=1 → (Z,X)=(A-P,L-R); etc.
        ax.imshow(slc, cmap=cmap, norm=norm, origin="lower", aspect="equal")

        if p_map is not None:
            insig   = _take_slice(p_map, axis, idx) > alpha_threshold
            overlay = np.ones((*slc.shape, 4))
            overlay[..., 3] = np.where(insig | np.isnan(slc), 0.45, 0)
            ax.imshow(overlay, origin="lower", aspect="equal")

        ax.set_xlabel(AXIS_LABELS[axis][1], fontsize=8)
        ax.set_ylabel(AXIS_LABELS[axis][0], fontsize=8)
        ax.set_title(f"slice {idx}", fontsize=9)
        ax.tick_params(labelsize=7)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes[:n], fraction=0.025, pad=0.04, label="Pearson r",
    )
    fig.suptitle(
        title or f"Searchlight r-map  |  {AXIS_NAMES[axis]} slices",
        fontsize=13, y=1.01,
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    return fig


def plot_orthogonal(
    r_map: np.ndarray,
    center: Optional[Tuple[int, int, int]] = None,
    p_map: Optional[np.ndarray] = None,
    alpha_threshold: float = 0.05,
    vmin: float = -1.0,
    vmax: float = 1.0,
    figsize: Tuple[float, float] = (14, 4),
    title: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> "Figure":
    """
    Three orthogonal slices (coronal / sagittal / axial) through `center`.

    Parameters
    ----------
    r_map : np.ndarray  (Z, Y, X)
    center : (z, y, x), optional. Defaults to volume mid-point.
    p_map, alpha_threshold, vmin, vmax, figsize, title, save_path : standard.

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()
    r_map = _to_3d(r_map)
    if p_map is not None and p_map.ndim == 4:
        p_map = p_map[0]
    if center is None:
        center = tuple(s // 2 for s in r_map.shape)

    cmap, norm = _diverging_norm(vmin, vmax)
    fig, axes  = plt.subplots(1, 3, figsize=figsize)

    for ax_i, (axis, idx) in enumerate(zip([0, 1, 2], center)):
        slc = _take_slice(r_map, axis, idx)
        axes[ax_i].imshow(slc, cmap=cmap, norm=norm, origin="lower", aspect="equal")

        if p_map is not None:
            insig   = _take_slice(p_map, axis, idx) > alpha_threshold
            overlay = np.ones((*slc.shape, 4))
            overlay[..., 3] = np.where(insig | np.isnan(slc), 0.45, 0)
            axes[ax_i].imshow(overlay, origin="lower", aspect="equal")

        axes[ax_i].set_title(f"{AXIS_NAMES[axis]}  idx={idx}", fontsize=10)
        axes[ax_i].axis("off")

    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes, fraction=0.02, pad=0.03, label="Pearson r",
    )
    fig.suptitle(title or f"Orthogonal view  |  center={center}", fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    return fig


def plot_glass_brain(
    r_map: np.ndarray,
    p_map: Optional[np.ndarray] = None,
    alpha_threshold: float = 0.05,
    vmin: float = -1.0,
    vmax: float = 1.0,
    figsize: Tuple[float, float] = (14, 4),
    title: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> "Figure":
    """
    Max-|r| projection through each axis ("glass brain" view).

    The sign of the max-|r| voxel is preserved. Non-significant voxels
    (after taking the min p across the projection axis) are set to NaN.

    Parameters
    ----------
    r_map : np.ndarray  (Z, Y, X)
    p_map, alpha_threshold, vmin, vmax, figsize, title, save_path : standard.

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()
    r_map = _to_3d(r_map)
    if p_map is not None and p_map.ndim == 4:
        p_map = p_map[0]

    cmap, norm = _diverging_norm(vmin, vmax)
    plane_names = ["Coronal projection", "Sagittal projection", "Axial projection"]

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for ax_i, axis in enumerate([0, 1, 2]):
        abs_map = np.abs(r_map)
        # Replace all-NaN slices (outside brain mask) with 0 so nanargmax
        # doesn't raise; those columns will project as 0/NaN anyway.
        safe_abs = np.where(np.isnan(abs_map), 0.0, abs_map)
        idx_max = np.argmax(safe_abs, axis=axis)
        proj    = np.take_along_axis(
            r_map, np.expand_dims(idx_max, axis=axis), axis=axis
        ).squeeze(axis=axis)
        # Voxels where the entire column was NaN stay NaN in the projection
        all_nan_col = np.all(np.isnan(r_map), axis=axis)
        proj = np.where(all_nan_col, np.nan, proj)

        if p_map is not None:
            p_proj      = np.nanmin(p_map, axis=axis)
            proj        = proj.copy()
            proj[p_proj > alpha_threshold] = np.nan

        axes[ax_i].imshow(proj, cmap=cmap, norm=norm, origin="lower", aspect="equal")
        axes[ax_i].set_title(plane_names[ax_i], fontsize=10)
        axes[ax_i].axis("off")

    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes, fraction=0.02, pad=0.03, label="Pearson r",
    )
    fig.suptitle(title or "Glass brain  |  max-|r| projection", fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    return fig


def plot_gene_comparison(
    r_maps: np.ndarray,
    gene_names: Optional[List[str]] = None,
    axis: int = 0,
    slice_index: Optional[int] = None,
    max_genes: int = 16,
    vmin: float = -1.0,
    vmax: float = 1.0,
    figsize: Optional[Tuple[float, float]] = None,
    title: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> "Figure":
    """
    Grid showing one slice from each gene's r-map side by side.

    Parameters
    ----------
    r_maps : np.ndarray  (n_genes, Z, Y, X)
    gene_names : list of str, optional.
    axis : int. Slicing axis.
    slice_index : int, optional. Defaults to mid-plane.
    max_genes : int. Cap the grid (default 16).
    vmin, vmax, figsize, title, save_path : standard.

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()

    if r_maps.ndim == 3:
        r_maps = r_maps[np.newaxis]

    n_genes  = min(r_maps.shape[0], max_genes)
    gene_names = gene_names or [f"Gene {i}" for i in range(n_genes)]
    idx      = slice_index if slice_index is not None else r_maps.shape[axis + 1] // 2
    cmap, norm = _diverging_norm(vmin, vmax)

    nc = int(np.ceil(np.sqrt(n_genes)))
    nr = int(np.ceil(n_genes / nc))
    figsize = figsize or (nc * 3.2, nr * 3.0)

    fig, axes = plt.subplots(nr, nc, figsize=figsize)
    axes = np.array(axes).ravel()

    for i in range(n_genes):
        slc = _take_slice(r_maps[i], axis, idx)
        axes[i].imshow(slc, cmap=cmap, norm=norm, origin="lower", aspect="equal")
        axes[i].set_title(gene_names[i], fontsize=9)
        axes[i].axis("off")

    for ax in axes[n_genes:]:
        ax.set_visible(False)

    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes[:n_genes], fraction=0.025, pad=0.04, label="Pearson r",
    )
    fig.suptitle(
        title or f"Gene comparison  |  {AXIS_NAMES[axis]} slice {idx}",
        fontsize=13,
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    return fig


def plot_histogram(
    r_map: np.ndarray,
    p_map: Optional[np.ndarray] = None,
    alpha_threshold: float = 0.05,
    bins: int = 100,
    figsize: Tuple[float, float] = (9, 4),
    title: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> "Figure":
    """
    Distribution of r-values, optionally split by significance.

    Parameters
    ----------
    r_map : np.ndarray  (any shape)
    p_map : np.ndarray, optional. Split distribution by significance.
    alpha_threshold : float.
    bins : int.
    figsize, title, save_path : standard.

    Returns
    -------
    matplotlib.figure.Figure
    """
    _require_mpl()

    r_flat = r_map.ravel()
    r_valid = r_flat[~np.isnan(r_flat)]

    fig, axes = plt.subplots(1, 2 if p_map is not None else 1, figsize=figsize)
    if p_map is None:
        axes = [axes]

    # Full distribution
    axes[0].hist(r_valid, bins=bins, color="#3d6fad", edgecolor="none", alpha=0.85)
    axes[0].axvline(0, color="black", lw=1, ls="--", alpha=0.6)
    axes[0].set_xlabel("Pearson r", fontsize=11)
    axes[0].set_ylabel("Voxel count", fontsize=11)
    axes[0].set_title("r-value distribution", fontsize=11)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Significant vs. non-significant split
    if p_map is not None:
        p_flat = p_map.ravel()
        valid  = ~np.isnan(r_flat) & ~np.isnan(p_flat)
        sig    = valid & (p_flat <= alpha_threshold)
        insig  = valid & (p_flat >  alpha_threshold)

        axes[1].hist(r_flat[sig],   bins=bins, color="#d62728",
                     alpha=0.75, label=f"p ≤ {alpha_threshold}")
        axes[1].hist(r_flat[insig], bins=bins, color="#aec7e8",
                     alpha=0.55, label=f"p > {alpha_threshold}")
        axes[1].axvline(0, color="black", lw=1, ls="--", alpha=0.6)
        axes[1].set_xlabel("Pearson r", fontsize=11)
        axes[1].set_title("Significant vs. non-significant voxels", fontsize=11)
        axes[1].legend(fontsize=9)
        axes[1].spines[["top", "right"]].set_visible(False)

    fig.suptitle(title or "Searchlight r-value distributions", fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    return fig


# ===========================================================================
# ── Plotly interactive slider viewer ─────────────────────────────────────
# ===========================================================================

def plot_interactive(
    r_map: np.ndarray,
    axis: int = 0,
    title: str = "Searchlight r-map",
) -> "go.Figure":
    """
    Browser-based interactive slice viewer with a play/pause slider (Plotly).

    Parameters
    ----------
    r_map : np.ndarray  (Z, Y, X)
    axis : int
    title : str

    Returns
    -------
    plotly.graph_objects.Figure  (call .show() to display)
    """
    if not _HAS_PLOTLY:
        raise ImportError("plotly is required. pip install plotly")

    r_map    = _to_3d(r_map)
    n_slices = r_map.shape[axis]
    vmax     = float(np.nanpercentile(np.abs(r_map), 99))
    vmin     = -vmax

    frames = [
        go.Frame(
            data=[go.Heatmap(
                z          = _take_slice(r_map, axis, i),
                colorscale = "RdBu_r",
                zmin       = vmin,
                zmax       = vmax,
                showscale  = False,
            )],
            name=str(i),
        )
        for i in range(n_slices)
    ]

    init_slc = _take_slice(r_map, axis, n_slices // 2)
    fig = go.Figure(
        data=[go.Heatmap(
            z          = init_slc,
            colorscale = "RdBu_r",
            zmin       = vmin,
            zmax       = vmax,
            colorbar   = dict(title="Pearson r"),
        )],
        frames=frames,
    )

    fig.update_layout(
        title    = title,
        sliders  = [dict(
            steps        = [
                dict(
                    method = "animate",
                    args   = [[str(i)], dict(mode="immediate")],
                    label  = str(i),
                )
                for i in range(n_slices)
            ],
            active       = n_slices // 2,
            y=0, x=0.1, len=0.8,
            currentvalue = dict(prefix=f"{AXIS_NAMES[axis]} slice: "),
        )],
        updatemenus=[dict(
            type        = "buttons",
            showactive  = False,
            buttons     = [
                dict(label="▶ Play",
                     method="animate",
                     args=[None, dict(frame=dict(duration=80), fromcurrent=True)]),
                dict(label="⏸ Pause",
                     method="animate",
                     args=[[None], dict(mode="immediate")]),
            ],
        )],
        yaxis=dict(scaleanchor="x", scaleratio=1),
    )
    return fig


# ===========================================================================
# ── OOP convenience wrapper ───────────────────────────────────────────────
# ===========================================================================

class SearchlightViz:
    """
    Convenience wrapper holding an r_map + p_map and exposing all plot methods.

    Automatically uses the brainvis backend (atlas-aware) when atlas data
    is provided; falls back to matplotlib for atlas-free views.

    Parameters
    ----------
    r_map : np.ndarray  (Z, Y, X) or (n_genes, Z, Y, X)
    p_map : np.ndarray, optional
    mask : np.ndarray (bool), optional
        Brain mask — voxels outside are set to NaN.
    gene_names : list of str, optional
    atlas_img : np.ndarray (Z, Y, X), optional
        Atlas annotation volume. Required for brainvis-powered methods.
    atlas_df : pd.DataFrame, optional
        Region hierarchy table. Required for plot_atlas_interactive() and
        plot_region_profile().

    Examples
    --------
    >>> viz = SearchlightViz(r_map, p_map,
    ...                      mask=brain_mask,
    ...                      atlas_img=atlas_img,
    ...                      atlas_df=atlas_df)
    >>>
    >>> # atlas-aware (brainvis)
    >>> viz.atlas_slice(axis=2, index=225)
    >>> viz.atlas_orthogonal(center=(150, 325, 225))
    >>> viz.region_profile(region_id=477)
    >>> app = viz.atlas_interactive("./dash_out"); app.run()
    >>>
    >>> # atlas-free (matplotlib)
    >>> viz.slices(axis=2)
    >>> viz.orthogonal()
    >>> viz.glass_brain()
    >>> viz.gene_comparison()
    >>> viz.histogram()
    >>> viz.interactive()
    """

    def __init__(
        self,
        r_map: np.ndarray,
        p_map: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
        gene_names: Optional[List[str]] = None,
        atlas_img: Optional[np.ndarray] = None,
        atlas_df=None,
    ) -> None:
        self.r_map      = r_map
        self.p_map      = p_map
        self.gene_names = gene_names
        self.atlas_img  = atlas_img
        self.atlas_df   = atlas_df

        # Apply brain mask
        if mask is not None:
            m = mask.astype(bool)
            if r_map.ndim == 3:
                self.r_map = np.where(m, r_map, np.nan)
            elif r_map.ndim == 4:
                self.r_map = np.where(m[np.newaxis], r_map, np.nan)

    # ── brainvis-powered ──────────────────────────────────────────────────

    def atlas_slice(self, **kwargs) -> "Figure":
        """plot_atlas_slice() using stored atlas_img."""
        if self.atlas_img is None:
            raise ValueError("atlas_img is required. Pass it to SearchlightViz().")
        return plot_atlas_slice(self.r_map, self.atlas_img, p_map=self.p_map, **kwargs)

    def atlas_orthogonal(self, **kwargs) -> "Figure":
        """plot_atlas_orthogonal() using stored atlas_img."""
        if self.atlas_img is None:
            raise ValueError("atlas_img is required. Pass it to SearchlightViz().")
        return plot_atlas_orthogonal(self.r_map, self.atlas_img, p_map=self.p_map, **kwargs)

    def region_profile(self, region_id: int, **kwargs) -> "Figure":
        """plot_region_profile() for a given atlas region ID."""
        if self.atlas_img is None or self.atlas_df is None:
            raise ValueError("atlas_img and atlas_df are required. Pass them to SearchlightViz().")
        return plot_region_profile(
            self.r_map, self.atlas_img, self.atlas_df,
            region_id=region_id, p_map=self.p_map, **kwargs,
        )

    def atlas_interactive(self, outputpath: Union[str, Path], **kwargs):
        """Launch the brainvis Dash sunburst explorer."""
        if self.atlas_img is None or self.atlas_df is None:
            raise ValueError("atlas_img and atlas_df are required. Pass them to SearchlightViz().")
        return plot_atlas_interactive(
            self.r_map, self.atlas_img, self.atlas_df,
            outputpath=outputpath, **kwargs,
        )

    # ── matplotlib-powered ────────────────────────────────────────────────

    def slices(self, **kwargs) -> "Figure":
        return plot_slices(self.r_map, self.p_map, **kwargs)

    def orthogonal(self, **kwargs) -> "Figure":
        return plot_orthogonal(self.r_map, p_map=self.p_map, **kwargs)

    def glass_brain(self, **kwargs) -> "Figure":
        return plot_glass_brain(self.r_map, p_map=self.p_map, **kwargs)

    def gene_comparison(self, **kwargs) -> "Figure":
        return plot_gene_comparison(self.r_map, gene_names=self.gene_names, **kwargs)

    def histogram(self, **kwargs) -> "Figure":
        return plot_histogram(self.r_map, p_map=self.p_map, **kwargs)

    def interactive(self, **kwargs) -> "go.Figure":
        return plot_interactive(self.r_map, **kwargs)

    # ── batch save ────────────────────────────────────────────────────────

    def save_all(
        self,
        out_dir: Union[str, Path],
        prefix: str = "searchlight",
        include_atlas: bool = True,
    ) -> None:
        """
        Save all static figures to a directory.

        Parameters
        ----------
        out_dir : path
        prefix : str. Filename prefix.
        include_atlas : bool
            Also save atlas-aware figures if atlas_img is available.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.slices(     save_path=out_dir / f"{prefix}_slices.png")
        self.orthogonal( save_path=out_dir / f"{prefix}_orthogonal.png")
        self.glass_brain(save_path=out_dir / f"{prefix}_glass_brain.png")
        self.histogram(  save_path=out_dir / f"{prefix}_histogram.png")

        if include_atlas and self.atlas_img is not None:
            self.atlas_slice(    save_path=out_dir / f"{prefix}_atlas_slice.png")
            self.atlas_orthogonal(save_path=out_dir / f"{prefix}_atlas_orthogonal.png")

        print(f"[neurolight] Figures saved to {out_dir}/")
