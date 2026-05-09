# P-value Methods for Searchlight Correlation — Research Memo

*Date: 2026-05-08*

---

## Current approach: analytic t-distribution

`pvalues_from_r` converts each Pearson r to a t-statistic:

```
t = r * sqrt(n−2) / sqrt(1−r²)
```

where `n` = number of voxels in the searchlight kernel. P-values are looked up from a t-distribution with `n−2` degrees of freedom.

**Weakness:** Assumes kernel voxels are i.i.d. Brain imaging data is spatially autocorrelated by nature — neighboring voxels are not independent. The effective sample size is much smaller than `n`, so t-statistics are inflated, p-values are too small, and you get far more "significant" voxels than you should. This is the classical spatial pseudoreplication problem in neuroimaging (Nichols & Holmes 2002, Worsley et al.).

**Use case:** Fine for fast exploration and hypothesis generation. Not appropriate for publication claims.

---

## What the original searchlight used

Kriegeskorte et al. (2006) used **permutation testing** — label shuffling across conditions (subjects or time points) to build a null distribution for the dissimilarity measure at each location. In the RSA framing that followed, permuting rows/columns of the RDM became standard. For continuous neural-gene correlation (our case), the analogue is spatial permutation of one volume.

---

## Why flat label shuffling (current `permutation_pvalues`) is still naive

The existing `permutation_pvalues` in `stats.py` randomly shuffles voxel values across the whole brain. This **destroys spatial autocorrelation** in the permuted volume. The null distribution is built from a gene map that looks like white noise rather than a smooth brain image. Real gene expression has long-range smooth structure; a shuffled one doesn't. So null r-values are systematically lower than they should be, making it easier to exceed the threshold — the null is anti-conservative and false positives are still inflated.

---

## Phase randomization — the right approach

The standard fix for spatially autocorrelated volumetric data is **phase randomization** (Fourier surrogate method).

### Algorithm

1. Take the 3D FFT of the gene expression volume (or neural volume).
2. Add random phases drawn uniformly from [0, 2π) to each complex Fourier coefficient — using conjugate symmetry so the inverse transform is real-valued.
3. Inverse FFT back to image space.

The surrogate has **exactly the same spatial autocorrelation structure and marginal distribution** as the original (power spectrum preserved). Only the phase relationships — i.e., the specific spatial locations of high/low values — are scrambled, destroying the signal-gene correlation.

### Usage

Repeat N=500–1000 times. Run the full searchlight on each surrogate. The p-value at each voxel = fraction of surrogate r-maps that exceeded the observed r there.

### References

- Burt et al. (2020) *Nature Neuroscience* — recommended for brain-gene spatial analysis specifically
- BrainSMASH Python package implements this for surface and volumetric brain maps

### Computational cost

500 full searchlight runs is expensive for a (300, 650, 450) volume. Mitigations:
- Run surrogates on a coarser spatial grid and interpolate p-values
- Use a **global max null**: take the max r across the brain for each surrogate → gives a single FWER-corrected threshold (more principled than per-voxel correction, and much faster to collect)

---

## Bootstrap — why it doesn't help here

Bootstrapping would resample voxels within each kernel with replacement and recompute r. This estimates the **sampling variance** of r given those voxels, but it doesn't address the core issue: those voxels aren't independent observations in the first place. Confidence intervals from bootstrap are just as overconfident as the analytic ones. Bootstrap addresses uncertainty about the distribution of a statistic; here the problem is spatial pseudoreplication, not an unknown distribution.

---

## Practical recommendation

| Method | Speed | Validity | Use case |
|---|---|---|---|
| Analytic t-distribution (current) | Fast | Inflated FP | Exploration, hypothesis generation |
| Flat label shuffle (current `permutation_pvalues`) | Slow | Anti-conservative | Avoid |
| **Phase randomization** | Slow but parallelizable | Correct for spatial data | Publication / rigorous claims |

- Keep analytic as the fast default (`compute_pvalues=True`).
- Add phase-randomization permutation as an optional rigorous mode (e.g., `permutation_pvalues(method="phase", n_permutations=500)`).
- FDR correction (BH) stays regardless — it handles multiple comparisons across voxels; phase randomization handles the spatial autocorrelation problem. They address different things and should both be applied.

### Which volume to randomize?

Convention in the brain-gene literature: randomize the **gene expression map** (the "predictor"), since it has smoother spatial structure. If the neural signal also has strong autocorrelation, consider randomizing both and taking the more conservative result.

---

## Implementation sketch (not yet implemented)

```python
def phase_randomize_3d(volume: np.ndarray, rng=None) -> np.ndarray:
    """Return a phase-randomized surrogate of a 3D volume."""
    if rng is None:
        rng = np.random.default_rng()
    F = np.fft.rfftn(volume)
    # Random phases, conjugate-symmetric by construction via rfftn
    phases = rng.uniform(0, 2 * np.pi, F.shape)
    F_rand = np.abs(F) * np.exp(1j * phases)
    return np.fft.irfftn(F_rand, s=volume.shape).astype(volume.dtype)
```

This would live in `stats.py` and be called inside a new `permutation_pvalues(method="phase", ...)` branch.
