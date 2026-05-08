"""Tests for neurolight.kernels."""

import numpy as np
import pytest

from neurolight.kernels import BoxKernel, CustomKernel, SphereKernel, make_kernel


class TestSphereKernel:
    def test_radius_1(self):
        k = SphereKernel(radius=1)
        assert k.kernel_size == 3
        assert k.mask.shape == (3, 3, 3)
        # Centre + 6 face neighbours = 7
        assert k.n_voxels == 7

    def test_radius_5(self):
        k = SphereKernel(radius=5)
        assert k.kernel_size == 11
        assert k.mask.shape == (11, 11, 11)
        assert k.n_voxels > 0

    def test_normalized_sums_to_one(self):
        k = SphereKernel(radius=3)
        assert np.isclose(k.normalized.sum(), 1.0)

    def test_mask_is_boolean(self):
        k = SphereKernel(radius=4)
        assert k.mask.dtype == bool

    def test_centre_voxel_always_included(self):
        for r in [1, 2, 5, 10]:
            k = SphereKernel(radius=r)
            c = r  # centre index
            assert k.mask[c, c, c]

    def test_symmetry(self):
        k = SphereKernel(radius=5)
        assert np.array_equal(k.mask, k.mask[::-1, :, :])
        assert np.array_equal(k.mask, k.mask[:, ::-1, :])
        assert np.array_equal(k.mask, k.mask[:, :, ::-1])

    def test_invalid_radius(self):
        with pytest.raises(ValueError):
            SphereKernel(radius=0)


class TestBoxKernel:
    def test_all_voxels_active(self):
        k = BoxKernel(radius=3)
        assert k.n_voxels == k.kernel_size**3
        assert k.mask.all()

    def test_normalized(self):
        k = BoxKernel(radius=2)
        assert np.isclose(k.normalized.sum(), 1.0)

    def test_radius_5(self):
        k = BoxKernel(radius=5)
        assert k.kernel_size == 11
        assert k.n_voxels == 11**3


class TestCustomKernel:
    def test_basic(self):
        mask = np.zeros((5, 5, 5), dtype=bool)
        mask[2, 2, 2] = True
        k = CustomKernel(mask)
        assert k.n_voxels == 1
        assert k.radius == 2

    def test_non_cubic_raises(self):
        with pytest.raises(ValueError):
            CustomKernel(np.ones((3, 5, 5), dtype=bool))

    def test_even_size_raises(self):
        with pytest.raises(ValueError):
            CustomKernel(np.ones((4, 4, 4), dtype=bool))

    def test_non_3d_raises(self):
        with pytest.raises(ValueError):
            CustomKernel(np.ones((5, 5), dtype=bool))


class TestMakeKernel:
    def test_sphere(self):
        k = make_kernel("sphere", radius=4)
        assert isinstance(k, SphereKernel)

    def test_box(self):
        k = make_kernel("box", radius=4)
        assert isinstance(k, BoxKernel)

    def test_invalid(self):
        with pytest.raises(ValueError):
            make_kernel("triangle", radius=4)
