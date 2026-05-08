"""Tests for neurolight.stats."""

import numpy as np
import pytest

from neurolight.stats import fdr_correction, pvalues_from_r, threshold_map


class TestPvaluesFromR:
    def test_output_shape(self):
        r = np.random.uniform(-1, 1, (10, 10, 10)).astype("float32")
        p = pvalues_from_r(r, n=100)
        assert p.shape == r.shape

    def test_range(self):
        r = np.random.uniform(-1, 1, (10, 10, 10)).astype("float32")
        p = pvalues_from_r(r, n=100)
        valid = p[~np.isnan(p)]
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 1.0)

    def test_large_r_small_p(self):
        r = np.full((5, 5, 5), 0.99, dtype="float32")
        p = pvalues_from_r(r, n=1000)
        assert np.all(p < 0.01)

    def test_zero_r_large_p(self):
        r = np.zeros((5, 5, 5), dtype="float32")
        p = pvalues_from_r(r, n=100)
        assert np.all(p > 0.5)

    def test_nan_propagation(self):
        r = np.full((5, 5, 5), 0.5, dtype="float32")
        r[2, 2, 2] = np.nan
        p = pvalues_from_r(r, n=50)
        assert np.isnan(p[2, 2, 2])

    def test_small_n_raises(self):
        with pytest.raises(ValueError):
            pvalues_from_r(np.zeros((5, 5)), n=2)

    def test_dtype_float32(self):
        r = np.random.uniform(-1, 1, (5, 5, 5)).astype("float32")
        p = pvalues_from_r(r, n=50)
        assert p.dtype == np.float32


class TestFDRCorrection:
    def test_reject_true_positives(self):
        # Very significant voxels (tiny p) should be rejected
        p = np.full((10, 10, 10), 1.0)
        p[5, 5, 5] = 1e-10
        reject, q = fdr_correction(p, alpha=0.05)
        assert reject[5, 5, 5]

    def test_retain_non_significant(self):
        # All p = 0.5 → nothing should be rejected at alpha=0.05
        p = np.full((10, 10, 10), 0.5)
        reject, q = fdr_correction(p, alpha=0.05)
        assert not reject.any()

    def test_q_shape(self):
        p = np.random.uniform(0, 1, (8, 8, 8))
        reject, q = fdr_correction(p)
        assert q.shape == p.shape

    def test_nan_excluded(self):
        p = np.full((5, 5, 5), 0.5)
        p[2, 2, 2] = np.nan
        reject, q = fdr_correction(p, alpha=0.05)
        assert np.isnan(q[2, 2, 2])
        assert not reject[2, 2, 2]

    def test_bh_more_liberal_than_by(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 0.1, (20, 20, 20))
        reject_bh, _ = fdr_correction(p, alpha=0.05, method="bh")
        reject_by, _ = fdr_correction(p, alpha=0.05, method="by")
        assert reject_bh.sum() >= reject_by.sum()

    def test_invalid_method(self):
        with pytest.raises(ValueError):
            fdr_correction(np.ones((5, 5, 5)) * 0.5, method="bonferroni")


class TestThresholdMap:
    def test_non_sig_set_to_nan(self):
        r = np.random.uniform(-1, 1, (10, 10, 10)).astype("float32")
        p = np.full((10, 10, 10), 0.5, dtype="float32")
        p[5, 5, 5] = 0.0001
        r_thresh = threshold_map(r, p, alpha=0.05, fdr=False)
        # Non-significant should be NaN
        assert np.isnan(r_thresh[0, 0, 0])
        # Significant should not be NaN
        assert not np.isnan(r_thresh[5, 5, 5])
