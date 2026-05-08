"""Tests for neurolight.conversion."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import zarr

from neurolight.conversion import (
    compute_chunk_size,
    halo_overhead,
    open_zarr,
    to_zarr,
    zarr_info,
)


class TestComputeChunkSize:
    def test_basic(self):
        sz = compute_chunk_size(radius=5, chunk_multiplier=8)
        assert sz >= 11  # >= kernel_size
        assert isinstance(sz, int)

    def test_scales_with_radius(self):
        sz5 = compute_chunk_size(radius=5)
        sz10 = compute_chunk_size(radius=10)
        assert sz10 > sz5

    def test_max_mb_cap(self):
        # Very small cap should reduce chunk_dim
        sz_small = compute_chunk_size(radius=5, max_chunk_mb=1.0)
        sz_large = compute_chunk_size(radius=5, max_chunk_mb=512.0)
        assert sz_small <= sz_large


class TestHaloOverhead:
    def test_zero_radius(self):
        assert halo_overhead(chunk_dim=64, radius=0) == pytest.approx(0.0)

    def test_positive(self):
        oh = halo_overhead(chunk_dim=64, radius=5)
        assert 0.0 < oh < 1.0

    def test_large_radius(self):
        # radius >= chunk_dim/2 → overhead saturates at 1
        oh = halo_overhead(chunk_dim=10, radius=10)
        assert oh == pytest.approx(1.0)


class TestToZarr:
    def test_3d_roundtrip(self, tmp_path):
        arr = np.random.rand(30, 40, 50).astype("float32")
        store = to_zarr(arr, tmp_path / "test.zarr", radius=3, overwrite=True)
        assert store.shape == arr.shape
        np.testing.assert_allclose(store[:], arr, atol=1e-6)

    def test_4d_roundtrip(self, tmp_path):
        arr = np.random.rand(5, 30, 40, 50).astype("float32")
        store = to_zarr(arr, tmp_path / "test4d.zarr", radius=3, overwrite=True)
        assert store.shape == arr.shape

    def test_dtype_cast(self, tmp_path):
        arr = np.random.rand(10, 10, 10).astype("float64")
        store = to_zarr(arr, tmp_path / "cast.zarr", radius=2, dtype=np.float32, overwrite=True)
        assert store.dtype == np.float32

    def test_chunks_aligned(self, tmp_path):
        arr = np.random.rand(30, 30, 30).astype("float32")
        store = to_zarr(arr, tmp_path / "aligned.zarr", radius=5,
                        chunk_multiplier=4, overwrite=True)
        # chunk_dim = 4 * (2*5+1) = 44, capped to vol size
        assert all(c > 0 for c in store.chunks)

    def test_overwrite_false_raises(self, tmp_path):
        arr = np.ones((10, 10, 10), dtype="float32")
        to_zarr(arr, tmp_path / "ow.zarr", radius=2, overwrite=True)
        with pytest.raises(Exception):
            to_zarr(arr, tmp_path / "ow.zarr", radius=2, overwrite=False)

    def test_wrong_ndim_raises(self, tmp_path):
        arr = np.ones((10, 10), dtype="float32")
        with pytest.raises(ValueError):
            to_zarr(arr, tmp_path / "bad.zarr", radius=2, overwrite=True)


class TestZarrInfo:
    def test_returns_dict(self, tmp_path):
        arr = np.random.rand(20, 20, 20).astype("float32")
        to_zarr(arr, tmp_path / "info.zarr", radius=2, overwrite=True)
        info = zarr_info(tmp_path / "info.zarr")
        assert "shape" in info
        assert "chunks" in info
        assert info["shape"] == (20, 20, 20)
