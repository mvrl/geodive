"""Test exact budget flooring and root floors."""

from __future__ import annotations

import pytest

from geodive.costs import budget_fraction_to_cap


def test_budget_fraction_uses_paper_floor() -> None:
    caps = budget_fraction_to_cap(1.5, n_nodes=20_608, n_roots=256)
    assert caps.requested_cap == 309
    assert caps.realized_cap == 309
    assert caps.requested_actual_percent == pytest.approx(100 * 309 / 20_608)


def test_budget_rejects_below_root_floor() -> None:
    with pytest.raises(ValueError, match="root floor"):
        budget_fraction_to_cap(1.0, n_nodes=20_608, n_roots=256)


@pytest.mark.parametrize("percent", [0.0, -1.0, 101.0, float("nan")])
def test_invalid_percent_is_rejected(percent: float) -> None:
    with pytest.raises(ValueError, match="percent: expected"):
        budget_fraction_to_cap(percent, n_nodes=100, n_roots=1)
