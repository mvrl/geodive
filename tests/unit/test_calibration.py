"""Verify the Blom scale used by variance-aware traversal."""

from __future__ import annotations

import numpy as np
import pytest

from geodive.bounds.calibration import kappa_blom


def test_kappa_blom_fixed_values_and_scalar_contract() -> None:
    sizes = np.asarray([1.0, 2.0, 5.0, 21.0, 341.0])
    expected = np.asarray([0.0, 0.5894558, 1.1797611, 1.8895099, 2.9058129])
    np.testing.assert_allclose(kappa_blom(sizes), expected, atol=1e-6, rtol=0)
    assert isinstance(kappa_blom(4), float)
    with pytest.raises(ValueError, match="expected values at least one"):
        kappa_blom(0)
