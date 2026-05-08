# neurolight 🔦

**Spatial searchlight correlation between neural signals and gene expression in volumetric brain atlas space.**

Inspired by the fMRI searchlight (Kriegeskorte et al., 2006), `neurolight` adapts the method for paired 3-D volumetric arrays — such as a neural activity map and a gene expression map both registered to the Allen Mouse Brain Atlas. Instead of a single global correlation, it computes a **local correlation for every voxel**, preserving the full spatial structure of the signal–gene relationship.

---

## What it does

For every voxel **v** in a `(Z, Y, X)` volume, `neurolight` extracts a small spherical (or cubic) neighbourhood from both the neural signal and the gene expression array, then computes Pearson *r*. The result is a full-resolution **r-map** — one correlation value per voxel — that reveals where in the brain the two signals co-vary locally.

```
Neural signal  (Z, Y, X)  ─┐
                             ├─► Searchlight ─► r-map  (Z, Y, X)
Gene expression(Z, Y, X)  ─┘                   p-map  (Z, Y, X)
```

For **multi-gene** data `(n_genes, Z, Y, X)`, all genes are processed simultaneously without a Python loop — the gene axis is vectorised inside each spatial chunk.

---

## Key design decisions

| Challenge | Solution |
|-----------|----------|
| ~88 M voxels × ~500 kernel voxels = billions of ops | Decompose Pearson *r* into sliding-window sums (uniform_filter / convolve), reducing complexity from O(V·K) → O(V) |
| Large volumes exceed RAM | Zarr storage with kernel-aligned chunking + Dask `map_overlap` (halo/ghost-cell pattern) |
| Gene loop overhead | 4-D vectorised chunk function — `uniform_filter(size=(1,k,k,k))` processes all genes at once |
| Edge effects at chunk boundaries | `map_overlap` pads each chunk with a halo of width = radius; halo is trimmed after computation |
| Multiple comparisons (88 M voxels) | Benjamini-Hochberg FDR correction built in |

---

## Installation

```bash
git clone https://github.com/ken1223/neurolight.git
cd neurolight
pip install -e ".[dev]"          # editable install with dev tools
# or
pip install -e ".[all]"          # includes plotly for interactive plots
```

**Dependencies:** `numpy`, `scipy`, `zarr`, `dask[array]`, `matplotlib`

**Optional:** `plotly` (interactive viewer), `brainviz` (your custom 3-D renderer — see below)

---

## Quick start

```python
import numpy as np
import neurolight as nl

# ── 1. Load your arrays (replace with your actual data) ──────────────────
neuro = np.load("neural_signal.npy")          # shape (300, 650, 450)
gene  = np.load("gene_expression.npy")        # shape (300, 650, 450)
mask  = np.load("brain_mask.npy")             # boolean (300, 650, 450)

# ── 2. Convert to Zarr with kernel-aligned chunking ──────────────────────
nl.to_zarr(neuro, "neuro.zarr", radius=5, overwrite=True)
nl.to_zarr(gene,  "gene.zarr",  radius=5, overwrite=True)

# ── 3. Run searchlight ───────────────────────────────────────────────────
r_map, p_map = nl.run_searchlight(
    "neuro.zarr", "gene.zarr",
    radius=5,
    kernel="sphere",   # or "box" for speed
    mask=mask,
)

# ── 4. Visualise ─────────────────────────────────────────────────────────
viz = nl.SearchlightViz(r_map, p_map, mask=mask)
viz.slices(axis=2, n_slices=9)          # axial slice grid
viz.orthogonal(center=(150, 325, 225))  # three-plane view
viz.glass_brain()                       # max projection
viz.histogram()                         # r-value distribution
```

---

## Multi-gene usage

```python
# genes shape: (n_genes, Z, Y, X)
genes = np.load("all_genes.npy")
nl.to_zarr(genes, "genes.zarr", radius=5, overwrite=True)

sl = nl.SearchlightCorrelation(
    neuro_path = "neuro.zarr",
    gene_path  = "genes.zarr",   # 4-D automatically detected
    radius     = 5,
    kernel     = "sphere",
    mask       = mask,
    n_workers  = 8,
)
r_maps, p_maps = sl.run(output_path="results.zarr")
# r_maps shape: (n_genes, 300, 650, 450)

# Compare genes side by side
viz = nl.SearchlightViz(r_maps, p_maps, gene_names=gene_list)
viz.gene_comparison()
```

---

## API reference

### `neurolight.conversion`

| Function | Description |
|----------|-------------|
| `to_zarr(array, path, radius, ...)` | Convert numpy array to Zarr with kernel-aligned chunks |
| `open_zarr(path)` | Open an existing Zarr store |
| `zarr_info(path)` | Print shape, chunks, compression ratio |
| `recommend_chunk_size(shape, radius, ...)` | Print chunk size recommendation table |

### `neurolight.kernels`

| Class / function | Description |
|-----------------|-------------|
| `SphereKernel(radius)` | Euclidean-distance ball (anatomically faithful) |
| `BoxKernel(radius)` | Axis-aligned cube (fast separable filter) |
| `CustomKernel(mask)` | User-supplied boolean 3-D mask |
| `make_kernel(kind, radius)` | Factory: `'sphere'` or `'box'` |

### `neurolight.searchlight`

| Class / function | Description |
|-----------------|-------------|
| `SearchlightCorrelation(neuro, gene, radius, kernel, mask, ...)` | Main class |
| `.run(output_path, compute_pvalues)` | Execute and return `(r_map, p_map)` |
| `run_searchlight(neuro, gene, radius, ...)` | One-shot functional wrapper |

### `neurolight.stats`

| Function | Description |
|----------|-------------|
| `pvalues_from_r(r_map, n)` | Two-tailed p-values via *t*-distribution |
| `fdr_correction(p_map, alpha, method)` | Benjamini-Hochberg or BY FDR |
| `threshold_map(r_map, p_map, alpha, fdr)` | Zero non-significant voxels |
| `permutation_pvalues(...)` | Non-parametric null (slow, for validation) |

### `neurolight.visualization`

| Function / class | Description |
|-----------------|-------------|
| `SearchlightViz(r_map, p_map, mask, gene_names)` | OOP wrapper |
| `plot_slices(r_map, ...)` | Grid of 2-D slices |
| `plot_orthogonal(r_map, center, ...)` | Three-plane view |
| `plot_glass_brain(r_map, ...)` | Max-|r| projection |
| `plot_gene_comparison(r_maps, ...)` | Side-by-side gene panels |
| `plot_histogram(r_map, ...)` | r-value distribution |
| `plot_interactive(r_map, ...)` | Plotly slider viewer |

---

## Integrating your `brainviz` package

The visualization module contains stub hooks at the top of `neurolight/visualization.py`. Plug in your brainviz API there:

```python
# In neurolight/visualization.py — edit these two functions:

def _brainviz_slice(r_map, axis, index, **kwargs):
    return bv.plot_slice(r_map, axis=axis, idx=index, **kwargs)   # ← your API

def _brainviz_volume(r_map, **kwargs):
    return bv.plot_volume(r_map, **kwargs)                         # ← your API
```

Once wired up, pass `use_brainviz=True` (default) to `plot_slices()` and it will use your renderer automatically, falling back to matplotlib if brainviz is unavailable.

---

## Choosing a kernel

| Kernel | Speed | Accuracy | Use when |
|--------|-------|----------|----------|
| `BoxKernel` | ★★★★★ O(V) | Good | Fast iteration, large parameter sweeps |
| `SphereKernel` | ★★★☆☆ O(V·K) | Best | Final analysis, publication figures |

For `radius > 10`, `SphereKernel` automatically switches to FFT convolution (O(V log V)).

---

## Chunk size tuning

```python
from neurolight.conversion import recommend_chunk_size

recommend_chunk_size(
    volume_shape=(300, 650, 450),
    radius=5,
    available_ram_gb=16.0,
)
```

```
mult  chunk_dim   chunk_MB  halo%   n_chunks
   4         44       34.1   34%        735
   6         66      115.4   22%        220   ← recommended
   8         88      273.4   17%         90   ← recommended
  10        110      531.9   14%         48
  12        132      914.0   12%         27
```

Higher `chunk_multiplier` → lower halo overhead → fewer redundant reads, but larger per-chunk RAM. Start with 8 and tune based on your machine.

---

## Running the example

```bash
cd neurolight
python examples/mouse_brain_example.py
```

This generates synthetic data, runs the full pipeline on a downscaled volume, and saves figures to `outputs/`.

---

## Running tests

```bash
pytest                          # run all tests
pytest -v tests/test_kernels.py # specific module
pytest --cov=neurolight         # with coverage report
```

---

## Mathematical background

Pearson *r* inside a kernel decomposes into five sliding-window means:

```
r = cov(X, Y) / sqrt(var(X) · var(Y))

where:
  cov(X, Y) = E[XY] - E[X]·E[Y]
  var(X)    = E[X²] - E[X]²

Each E[·] is a local mean computed by uniform_filter (box) or convolve (sphere).
```

This allows the *entire* r-map to be computed without a Python loop over voxels — just five filter calls and element-wise arithmetic.

P-values are derived analytically:

```
t = r · sqrt(n - 2) / sqrt(1 - r²),   df = n - 2
```

where `n` = number of voxels in the kernel (constant for a fixed kernel shape).

---

## Citation

If you use `neurolight` in your research, please cite:

- Kriegeskorte, N., Goebel, R., & Bandettini, P. (2006). Information-based functional brain mapping. *PNAS*, 103(10), 3863–3868.

---

## License

MIT © Kentaro
