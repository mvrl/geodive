"""Compute the Blom scale used by variance-aware traversal."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri


def kappa_blom(subtree_size: np.ndarray | float) -> np.ndarray | float:
    """Return Blom's expected Normal maximum scale for sample size n."""
    values = np.asarray(subtree_size, dtype=np.float64)
    if np.any(values < 1.0):
        raise ValueError(f"subtree_size: expected values at least one, got {values.min()}")
    result = ndtri((values - 0.375) / (values + 0.25))
    result = np.where(values == 1.0, 0.0, result)
    if values.ndim == 0:
        return float(result)
    return np.asarray(result, dtype=np.float64)


__all__ = ["kappa_blom"]
