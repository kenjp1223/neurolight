"""
stats.py
--------
Statistical inference for searchlight correlation maps.

Functions
---------
  pvalues_from_r      – two-tailed p-values via t-distribution
  fdr_correction      – Benjamini-Hochberg FDR across the volume
  threshold_map       – zero out non-significant voxels
  permutation_pvalues – non-parametric null via label shuffling (optional)
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.stats import t as t_dist


# ---------------------------------------------------------------------------
# p-values from Pearson r
# ---------------------------------------------------------------------------

def pvalues_from_r(
    r_map: np.ndarray,
    n: int,
    two_tailed: bool = True,
) -> np.ndarray:
    """
    Compute p-values from a Pearson r map using the t-distribution.

    For each voxel:  t = r * sqrt(n-2) / sqrt(1 - r²)
    with df = n - 2 degrees of freedom.

    Parameters
    ----------
    r_map : np.ndarray
        Correlation map, any shape. Values in [-1, 1].
    n : int
        Number of observations per correlation (= kernel n_voxels).
    two_tailed : bool
        If True (default), p = 2 * P(T > |t|).

    Returns
    -------
    p_map : np.ndarray
        P-value map, same shape as r_map. NaN where r_map is NaN.
    """
    if n <= 2:
        raise ValueError(f"Need n > 2 to compute p-values, got n={n}.")

    df = n - 2
    r  = np.asarray(r_map, dtype=np.float64)

    # Clip to avoid sqrt of negative due to floating point
    r_sq = np.clip(r**2, 0.0, 1.0 - 1e-12)

    t_stat = r * np.sqrt(df) / np.sqrt(1.0 - r_sq)

    if two_tailed:
        p_map = 2.0 * t_dist.sf(np.abs(t_stat), df=df)
    else:
        p_map = t_dist.sf(t_stat, df=df)

    # Propagate NaN from r_map
    p_map[np.isnan(r)] = np.nan
    return p_map.astype(np.float32)


# ---------------------------------------------------------------------------
# FDR correction
# ---------------------------------------------------------------------------

def fdr_correction(
    p_map: np.ndarray,
    alpha: float = 0.05,
    method: str = "bh",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply False Discovery Rate correction to a p-value map.

    Parameters
    ----------
    p_map : np.ndarray
        P-value map (any shape). NaN voxels are excluded from correction.
    alpha : float
        FDR threshold (default 0.05).
    method : {'bh', 'by'}
        'bh' = Benjamini-Hochberg (independent tests, default)
        'by' = Benjamini-Yekutieli (arbitrary dependence, more conservative)

    Returns
    -------
    reject_map : np.ndarray (bool)
        True where H0 is rejected at the given FDR level.
    q_map : np.ndarray (float32)
        Adjusted p-values (q-values), same shape as p_map.
    """
    original_shape = p_map.shape
    flat = p_map.ravel().astype(np.float64)

    valid_mask = ~np.isnan(flat)
    p_valid = flat[valid_mask]
    m = len(p_valid)

    # Sort
    order   = np.argsort(p_valid)
    ranks   = np.empty_like(order)
    ranks[order] = np.arange(1, m + 1)

    if method == "bh":
        c_m = 1.0
    elif method == "by":
        c_m = np.sum(1.0 / np.arange(1, m + 1))
    else:
        raise ValueError(f"Unknown FDR method '{method}'. Choose 'bh' or 'by'.")

    # Adjusted p-values (q-values): cumulative minimum from right
    q_valid = np.minimum(1.0, p_valid * m * c_m / ranks)
    # Enforce monotonicity (cummin from largest rank down)
    for i in range(m - 2, -1, -1):
        q_valid[order[i]] = min(q_valid[order[i]], q_valid[order[i + 1]])

    reject_valid = q_valid <= alpha

    # Reconstruct full maps
    q_flat      = np.full(len(flat), np.nan)
    reject_flat = np.zeros(len(flat), dtype=bool)
    q_flat[valid_mask]      = q_valid.astype(np.float32)
    reject_flat[valid_mask] = reject_valid

    return reject_flat.reshape(original_shape), q_flat.reshape(original_shape).astype(np.float32)


# ---------------------------------------------------------------------------
# Thresholding
# ---------------------------------------------------------------------------

def threshold_map(
    r_map: np.ndarray,
    p_map: np.ndarray,
    alpha: float = 0.05,
    fdr: bool = True,
    fdr_method: str = "bh",
) -> np.ndarray:
    """
    Zero out (or NaN) voxels that do not survive significance thresholding.

    Parameters
    ----------
    r_map : np.ndarray
        Correlation map.
    p_map : np.ndarray
        Raw p-value map.
    alpha : float
        Significance level.
    fdr : bool
        If True, apply FDR correction before thresholding.
        If False, use uncorrected p-values (not recommended for large maps).
    fdr_method : str
        Passed to fdr_correction().

    Returns
    -------
    r_thresholded : np.ndarray
        r_map with non-significant voxels set to NaN.
    """
    if fdr:
        reject, _ = fdr_correction(p_map, alpha=alpha, method=fdr_method)
    else:
        reject = p_map <= alpha

    r_thresh = r_map.copy().astype(np.float32)
    r_thresh[~reject] = np.nan
    return r_thresh


# ---------------------------------------------------------------------------
# Permutation testing (optional, slow for full volumes)
# ---------------------------------------------------------------------------

def permutation_pvalues(
    neuro: np.ndarray,
    gene: np.ndarray,
    r_observed: np.ndarray,
    kernel,
    n_permutations: int = 1000,
    seed: int = 42,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Non-parametric p-values via permutation of gene expression labels.

    This shuffles the gene expression volume spatially and recomputes the
    searchlight map, building a null distribution per voxel.  This is
    computationally expensive — recommended only for small volumes or as
    validation on a subset of voxels.

    Parameters
    ----------
    neuro : np.ndarray  (Z, Y, X)
    gene  : np.ndarray  (Z, Y, X)
    r_observed : np.ndarray  (Z, Y, X)
        The observed r map.
    kernel : BaseKernel
        The kernel used for the observed map.
    n_permutations : int
        Number of shuffles (default 1000).
    seed : int
        Random seed.
    mask : np.ndarray, optional
        Brain mask.

    Returns
    -------
    p_perm : np.ndarray  (Z, Y, X)
        Permutation p-values.
    """
    from .searchlight import run_searchlight

    rng = np.random.default_rng(seed)
    shape = neuro.shape
    gene_flat = gene.ravel()

    null_exceeds = np.zeros(shape, dtype=np.float32)
    valid = ~np.isnan(r_observed)

    print(f"[neurolight] Running {n_permutations} permutations...")
    for i in range(n_permutations):
        perm_idx  = rng.permutation(len(gene_flat))
        gene_perm = gene_flat[perm_idx].reshape(shape)

        r_null, _ = run_searchlight(
            neuro, gene_perm,
            radius=kernel.radius,
            kernel="sphere" if "Sphere" in type(kernel).__name__ else "box",
            mask=mask,
            compute_pvalues=False,
        )

        # Count how often |null| >= |observed|
        null_exceeds[valid] += (np.abs(r_null[valid]) >= np.abs(r_observed[valid]))

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n_permutations} done")

    p_perm = null_exceeds / n_permutations
    p_perm[~valid] = np.nan
    return p_perm
