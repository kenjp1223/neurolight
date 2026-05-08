"""
kernels.py
----------
Kernel (neighbourhood) definitions for searchlight analysis.

Provides two ready-made kernels and a base class for custom shapes:

  - SphereKernel  : anatomically faithful, Euclidean-distance ball
  - BoxKernel     : axis-aligned cube, enables fast separable filtering
  - CustomKernel  : bring-your-own boolean mask

All kernels expose:
  .mask        – boolean ndarray (d, d, d)
  .n_voxels    – number of True voxels in the mask
  .normalized  – float mask normalised to sum = 1 (for convolution → mean)
  .radius      – the radius that was passed at construction
  .kernel_size – side length of the bounding cube (2*radius + 1)
"""

from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseKernel(ABC):
    """Abstract base for all kernel types."""

    def __init__(self, radius: int) -> None:
        if radius < 1:
            raise ValueError(f"radius must be >= 1, got {radius}")
        self._radius = int(radius)
        self._mask: np.ndarray = self._build()

    # -- subclasses implement this ------------------------------------------
    @abstractmethod
    def _build(self) -> np.ndarray:
        """Return a boolean (d, d, d) mask."""

    # -- shared properties --------------------------------------------------
    @property
    def radius(self) -> int:
        return self._radius

    @property
    def kernel_size(self) -> int:
        """Side length of the bounding cube."""
        return 2 * self._radius + 1

    @property
    def mask(self) -> np.ndarray:
        """Boolean mask, shape (kernel_size, kernel_size, kernel_size)."""
        return self._mask

    @property
    def n_voxels(self) -> int:
        """Number of active voxels inside the kernel."""
        return int(self._mask.sum())

    @property
    def normalized(self) -> np.ndarray:
        """Float mask normalised to sum = 1 (use as convolution weights)."""
        return self._mask.astype(np.float64) / self.n_voxels

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(radius={self.radius}, "
            f"kernel_size={self.kernel_size}, n_voxels={self.n_voxels})"
        )


# ---------------------------------------------------------------------------
# Sphere kernel
# ---------------------------------------------------------------------------

class SphereKernel(BaseKernel):
    """
    Spherical neighbourhood: voxels within Euclidean distance <= radius.

    This matches the classical fMRI searchlight definition (Kriegeskorte 2006).
    Convolution with a sphere kernel is O(V * K) where K = n_voxels, but for
    large volumes scipy.ndimage.convolve runs in optimised C and is fast enough
    for typical radii (<= 10).  For radius > 10, consider FFT convolution
    (set kernel_type='sphere_fft' in SearchlightCorrelation).
    """

    def _build(self) -> np.ndarray:
        r = self._radius
        z, y, x = np.ogrid[-r : r + 1, -r : r + 1, -r : r + 1]
        return (x**2 + y**2 + z**2) <= r**2


# ---------------------------------------------------------------------------
# Box (cube) kernel
# ---------------------------------------------------------------------------

class BoxKernel(BaseKernel):
    """
    Cubic neighbourhood: all voxels within the bounding cube.

    The box kernel is **separable**, meaning it can be applied as three
    independent 1-D filters (one per axis).  scipy.ndimage.uniform_filter
    exploits this, giving O(V) complexity regardless of kernel size — the
    key computational win for large volumes.
    """

    def _build(self) -> np.ndarray:
        d = self.kernel_size
        return np.ones((d, d, d), dtype=bool)


# ---------------------------------------------------------------------------
# Custom kernel
# ---------------------------------------------------------------------------

class CustomKernel(BaseKernel):
    """
    User-supplied boolean mask.

    Parameters
    ----------
    mask : np.ndarray
        A boolean 3-D array.  Must be cubic and have odd side length.
    """

    def __init__(self, mask: np.ndarray) -> None:
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 3:
            raise ValueError("Custom kernel mask must be 3-D.")
        if mask.shape[0] != mask.shape[1] or mask.shape[1] != mask.shape[2]:
            raise ValueError("Custom kernel mask must be cubic (equal side lengths).")
        if mask.shape[0] % 2 == 0:
            raise ValueError("Custom kernel side length must be odd.")
        self._custom_mask = mask
        radius = (mask.shape[0] - 1) // 2
        super().__init__(radius)

    def _build(self) -> np.ndarray:
        return self._custom_mask


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def make_kernel(kind: str = "sphere", radius: int = 5) -> BaseKernel:
    """
    Factory function for quick kernel construction.

    Parameters
    ----------
    kind : {'sphere', 'box'}
    radius : int

    Returns
    -------
    BaseKernel subclass instance
    """
    kind = kind.lower()
    if kind == "sphere":
        return SphereKernel(radius)
    elif kind == "box":
        return BoxKernel(radius)
    else:
        raise ValueError(f"Unknown kernel kind '{kind}'. Choose 'sphere' or 'box'.")
