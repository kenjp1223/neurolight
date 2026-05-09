"""
mouse_brain_example.py
----------------------
End-to-end demonstration of neurolight on a synthetic mouse brain volume.

This script generates small synthetic arrays (not real data) that mimic
the spatial structure of a mouse brain atlas volume (300, 650, 450), runs
the full pipeline on a down-scaled version for speed, and saves outputs.

Usage
-----
    python examples/mouse_brain_example.py

To run on real data, replace the array construction section with your own
numpy arrays loaded from your preferred format (nifti, tiff, etc.).
"""

import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

import neurolight as nl
from neurolight.conversion import recommend_chunk_size
from neurolight.stats import fdr_correction, threshold_map

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Downscaled for the demo — change to (300, 650, 450) for real data
VOLUME_SHAPE = (60, 130, 90)
N_GENES      = 1        # set to 1 for single-gene, or more for multi-gene
RADIUS       = 5
KERNEL       = "sphere"
SEED         = 42
OUT_DIR      = Path("outputs")

OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Generate synthetic data
# ---------------------------------------------------------------------------

print("=" * 60)
print("  neurolight  |  Mouse brain searchlight demo")
print("=" * 60)

rng = np.random.default_rng(SEED)

# Neural signal: spatially smoothed random field
print("\n[1/5] Generating synthetic neural signal...")
neuro_raw = rng.standard_normal(VOLUME_SHAPE).astype("float32")
neuro_raw = gaussian_filter(neuro_raw, sigma=3).astype("float32")

# Brain mask: rough ellipsoid centred in the volume
z, y, x = np.ogrid[: VOLUME_SHAPE[0], : VOLUME_SHAPE[1], : VOLUME_SHAPE[2]]
cz, cy, cx = [s // 2 for s in VOLUME_SHAPE]
brain_mask = (
    ((z - cz) / (cz * 0.85)) ** 2
    + ((y - cy) / (cy * 0.85)) ** 2
    + ((x - cx) / (cx * 0.85)) ** 2
) <= 1.0

neuro_raw[~brain_mask] = 0.0

# Gene expression volumes
print(f"[1/5] Generating {N_GENES} synthetic gene expression volume(s)...")
gene_vols = []
for g in range(N_GENES):
    noise = rng.standard_normal(VOLUME_SHAPE).astype("float32")
    mix   = 0.6 * neuro_raw + 0.4 * noise
    mix   = gaussian_filter(mix, sigma=2).astype("float32")
    mix[~brain_mask] = 0.0
    gene_vols.append(mix)

if N_GENES == 1:
    genes_raw = gene_vols[0]                    # (Z, Y, X) — single-gene path
else:
    genes_raw = np.stack(gene_vols, axis=0)     # (N_GENES, Z, Y, X)

# ---------------------------------------------------------------------------
# 2. Chunk size recommendation
# ---------------------------------------------------------------------------

print("\n[2/5] Chunk size recommendations for real mouse brain (300, 650, 450):")
recommend_chunk_size(
    volume_shape=(300, 650, 450),
    radius=RADIUS,
    available_ram_gb=16.0,
)

# ---------------------------------------------------------------------------
# 3. Convert to Zarr
# ---------------------------------------------------------------------------

print("\n[3/5] Converting to Zarr with kernel-aligned chunking...")
t0 = time.perf_counter()

neuro_zarr = nl.to_zarr(
    neuro_raw, OUT_DIR / "neuro.zarr",
    radius=RADIUS, chunk_multiplier=8, overwrite=True,
)
genes_zarr = nl.to_zarr(
    genes_raw, OUT_DIR / "genes.zarr",
    radius=RADIUS, chunk_multiplier=8, overwrite=True,
)

info = nl.zarr_info(OUT_DIR / "neuro.zarr")
print(f"  Compression ratio: {info['compression_ratio']:.1f}x")
print(f"  Time: {time.perf_counter() - t0:.2f}s")

# ---------------------------------------------------------------------------
# 4. Run searchlight
# ---------------------------------------------------------------------------

mode_label = "multi-gene" if N_GENES > 1 else "single-gene"
print(f"\n[4/5] Running searchlight correlation ({mode_label})...")
t0 = time.perf_counter()

sl = nl.SearchlightCorrelation(
    neuro_path = OUT_DIR / "neuro.zarr",
    gene_path  = OUT_DIR / "genes.zarr",
    radius     = RADIUS,
    kernel     = KERNEL,
    mask       = brain_mask,
    scheduler  = "threads",
)
print(sl)

r_map, p_map = sl.run(
    output_path     = OUT_DIR / "results.zarr",
    compute_pvalues = True,
    overwrite       = True,
)

elapsed = time.perf_counter() - t0
print(f"  r_map shape : {r_map.shape}")
print(f"  Time        : {elapsed:.2f}s")

# Normalize to always have a gene axis (N_GENES, Z, Y, X) for the loops below.
# Single-gene returns (Z, Y, X); multi-gene already returns (N_GENES, Z, Y, X).
r_maps = r_map[np.newaxis] if r_map.ndim == 3 else r_map
p_maps = p_map[np.newaxis] if p_map.ndim == 3 else p_map

# Quick stats inside brain mask
for g in range(N_GENES):
    r_g = r_maps[g][brain_mask]
    p_g = p_maps[g][brain_mask]
    n_sig = (p_g < 0.05).sum()
    print(
        f"  Gene {g}: mean_r={r_g.mean():.3f}  "
        f"max_r={r_g.max():.3f}  "
        f"n_sig(p<.05)={n_sig}"
    )

# ---------------------------------------------------------------------------
# 5. FDR correction and thresholding
# ---------------------------------------------------------------------------

print("\n[5/5] Applying FDR correction (Benjamini-Hochberg, alpha=0.05)...")

for g in range(N_GENES):
    reject, q_map = fdr_correction(p_maps[g], alpha=0.05, method="bh")
    n_sig = reject[brain_mask].sum()
    print(f"  Gene {g}: {n_sig} significant voxels after FDR")

# Threshold the first gene's map
r_thresh = threshold_map(r_maps[0], p_maps[0], alpha=0.05, fdr=True)
print(f"\n  Thresholded r-map: {(~np.isnan(r_thresh)).sum()} surviving voxels")

# ---------------------------------------------------------------------------
# 6. Visualise
# ---------------------------------------------------------------------------

print("\n[6/5] Generating figures...")
gene_names = [f"Gene_{g}" for g in range(N_GENES)]

viz = nl.SearchlightViz(
    r_map      = r_map,
    p_map      = p_map,
    mask       = brain_mask,
    gene_names = gene_names,
)

# Grid of axial slices for gene 0
viz.slices(
    axis            = 2,
    n_slices        = 9,
    alpha_threshold = 0.05,
    title           = f"Searchlight r-map ({gene_names[0]})  |  axial slices",
    save_path       = OUT_DIR / "slices_gene0.png",
)

# Orthogonal view through the brain centre
viz.orthogonal(
    center     = (cz, cy, cx),
    title      = "Orthogonal view  |  brain centre",
    save_path  = OUT_DIR / "orthogonal_gene0.png",
)

# Glass brain
viz.glass_brain(
    title      = f"Glass brain  |  {gene_names[0]}",
    save_path  = OUT_DIR / "glass_brain_gene0.png",
)

# Gene comparison — only meaningful with multiple genes
if N_GENES > 1:
    viz.gene_comparison(
        axis       = 2,
        title      = "Gene comparison  |  axial midplane",
        save_path  = OUT_DIR / "gene_comparison.png",
    )

# Histogram
viz.histogram(
    title      = f"r-value distributions  |  {gene_names[0]}",
    save_path  = OUT_DIR / "histogram_gene0.png",
)

print(f"\n  Figures saved to {OUT_DIR}/")
print("\n[Done]  All outputs in:", OUT_DIR.resolve())
