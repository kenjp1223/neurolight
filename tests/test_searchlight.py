"""Tests for neurolight.searchlight."""

import numpy as np
import pytest

from neurolight.kernels import BoxKernel, SphereKernel
from neurolight.searchlight import (
    SearchlightCorrelation,
    _sliding_pearson_box_3d,
    _sliding_pearson_box_4d,
    _sliding_pearson_sphere_3d,
    run_searchlight,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def synthetic_pair(shape=(20, 20, 20), seed=0):
    rng = np.random.default_rng(seed)
    neuro = rng.standard_normal(shape).astype("float32")
    gene  = rng.standard_normal(shape).astype("float32")
    return neuro, gene


def perfect_correlation_pair(shape=(20, 20, 20)):
    """Gene = Neuro → r should be 1 everywhere (within kernel)."""
    neuro = np.random.rand(*shape).astype("float32")
    gene  = neuro.copy()
    return neuro, gene


def perfect_anticorrelation_pair(shape=(20, 20, 20)):
    neuro = np.random.rand(*shape).astype("float32")
    gene  = -neuro
    return neuro, gene


# ---------------------------------------------------------------------------
# Unit tests for chunk functions
# ---------------------------------------------------------------------------

class TestSlidingPearsonBox3D:
    def test_output_shape(self):
        X, Y = synthetic_pair((15, 15, 15))
        r = _sliding_pearson_box_3d(X, Y, kernel_size=5)
        assert r.shape == (15, 15, 15)

    def test_range(self):
        X, Y = synthetic_pair((15, 15, 15))
        r = _sliding_pearson_box_3d(X, Y, kernel_size=5)
        assert np.all(r >= -1.0 - 1e-6)
        assert np.all(r <= +1.0 + 1e-6)

    def test_perfect_correlation(self):
        X, Y = perfect_correlation_pair((15, 15, 15))
        r = _sliding_pearson_box_3d(X, Y, kernel_size=5)
        # Interior voxels (away from border) should be ~1
        interior = r[3:-3, 3:-3, 3:-3]
        np.testing.assert_allclose(interior, 1.0, atol=1e-4)

    def test_anticorrelation(self):
        X, Y = perfect_anticorrelation_pair((15, 15, 15))
        r = _sliding_pearson_box_3d(X, Y, kernel_size=5)
        interior = r[3:-3, 3:-3, 3:-3]
        np.testing.assert_allclose(interior, -1.0, atol=1e-4)

    def test_dtype_float32(self):
        X, Y = synthetic_pair()
        r = _sliding_pearson_box_3d(X, Y, kernel_size=5)
        assert r.dtype == np.float32


class TestSlidingPearsonBox4D:
    def test_output_shape(self):
        X, _ = synthetic_pair((12, 12, 12))
        Y = np.random.rand(3, 12, 12, 12).astype("float32")
        r = _sliding_pearson_box_4d(X, Y, kernel_size=5)
        assert r.shape == (3, 12, 12, 12)

    def test_matches_3d_per_gene(self):
        X, _ = synthetic_pair((12, 12, 12))
        Y = np.random.rand(3, 12, 12, 12).astype("float32")
        r4d = _sliding_pearson_box_4d(X, Y, kernel_size=5)
        for g in range(3):
            r3d = _sliding_pearson_box_3d(X, Y[g], kernel_size=5)
            np.testing.assert_allclose(r4d[g], r3d, atol=1e-5)


class TestSlidingPearsonSphere3D:
    def test_output_shape(self):
        X, Y = synthetic_pair((15, 15, 15))
        kernel = SphereKernel(radius=3)
        r = _sliding_pearson_sphere_3d(X, Y, kernel.normalized)
        assert r.shape == (15, 15, 15)

    def test_range(self):
        X, Y = synthetic_pair()
        kernel = SphereKernel(radius=3)
        r = _sliding_pearson_sphere_3d(X, Y, kernel.normalized)
        assert np.all(r >= -1.0 - 1e-6) and np.all(r <= 1.0 + 1e-6)


# ---------------------------------------------------------------------------
# Integration tests for SearchlightCorrelation
# ---------------------------------------------------------------------------

class TestSearchlightCorrelation:
    @pytest.fixture
    def small_arrays(self):
        rng = np.random.default_rng(42)
        neuro = rng.standard_normal((20, 20, 20)).astype("float32")
        gene  = rng.standard_normal((20, 20, 20)).astype("float32")
        return neuro, gene

    def test_single_gene_run(self, small_arrays):
        neuro, gene = small_arrays
        sl = SearchlightCorrelation(neuro, gene, radius=3, kernel="box")
        r_map, p_map = sl.run(compute_pvalues=True)
        assert r_map.shape == (20, 20, 20)
        assert p_map.shape == (20, 20, 20)

    def test_r_range(self, small_arrays):
        neuro, gene = small_arrays
        r_map, _ = SearchlightCorrelation(neuro, gene, radius=3, kernel="box").run()
        valid = r_map[~np.isnan(r_map)]
        assert np.all(valid >= -1.0 - 1e-5)
        assert np.all(valid <= +1.0 + 1e-5)

    def test_mask_applied(self, small_arrays):
        neuro, gene = small_arrays
        mask = np.zeros((20, 20, 20), dtype=bool)
        mask[5:15, 5:15, 5:15] = True
        r_map, _ = SearchlightCorrelation(neuro, gene, radius=3, kernel="box",
                                           mask=mask).run()
        assert np.all(np.isnan(r_map[~mask]))

    def test_multigene(self, small_arrays):
        neuro, gene = small_arrays
        genes = np.stack([gene, gene * 0.5, -gene], axis=0)
        sl = SearchlightCorrelation(neuro, genes, radius=3, kernel="box")
        r_map, p_map = sl.run()
        assert r_map.shape == (3, 20, 20, 20)

    def test_zarr_input(self, small_arrays, tmp_path):
        from neurolight.conversion import to_zarr
        neuro, gene = small_arrays
        to_zarr(neuro, tmp_path / "n.zarr", radius=3, overwrite=True)
        to_zarr(gene,  tmp_path / "g.zarr", radius=3, overwrite=True)
        r_map, _ = SearchlightCorrelation(
            tmp_path / "n.zarr", tmp_path / "g.zarr", radius=3, kernel="box"
        ).run()
        assert r_map.shape == (20, 20, 20)

    def test_shape_mismatch_raises(self):
        neuro = np.ones((10, 10, 10), dtype="float32")
        gene  = np.ones((10, 10, 15), dtype="float32")
        with pytest.raises(ValueError):
            SearchlightCorrelation(neuro, gene, radius=2)


class TestRunSearchlight:
    def test_functional_api(self):
        rng   = np.random.default_rng(0)
        neuro = rng.standard_normal((15, 15, 15)).astype("float32")
        gene  = rng.standard_normal((15, 15, 15)).astype("float32")
        r, p  = run_searchlight(neuro, gene, radius=3, kernel="box")
        assert r.shape == (15, 15, 15)
        assert p.shape == (15, 15, 15)
