"""Test exact budget flooring, root floors, and cost conversions."""

from __future__ import annotations

import pytest

from geodive.costs import CostBasis, budget_fraction_to_cap, cost_from_caps


def test_budget_fraction_uses_paper_floor() -> None:
    caps = budget_fraction_to_cap(1.5, n_nodes=20_608, n_roots=256)
    assert caps.requested_cap == 309
    assert caps.realized_cap == 309
    assert caps.requested_actual_percent == pytest.approx(100 * 309 / 20_608)


def test_budget_rejects_below_root_floor() -> None:
    with pytest.raises(ValueError, match="root floor"):
        budget_fraction_to_cap(1.0, n_nodes=20_608, n_roots=256)


def test_requested_and_realized_costs_remain_distinct() -> None:
    caps = budget_fraction_to_cap(5.0, n_nodes=1000, n_roots=10).with_realized(64)
    basis = CostBasis(
        id="measured",
        forward_ms_per_tile=2.179,
        gflops_per_tile=125.68,
        hardware="accelerator",
        batch_size=64,
        tf32=True,
        definition="one tile forward",
    )
    estimate = cost_from_caps(caps, basis)
    assert estimate.requested_seconds == pytest.approx(50 * 2.179 / 1000)
    assert estimate.realized_seconds == pytest.approx(64 * 2.179 / 1000)
    assert estimate.requested_tflops == pytest.approx(50 * 125.68 / 1000)
    assert estimate.realized_tflops == pytest.approx(64 * 125.68 / 1000)


@pytest.mark.parametrize("percent", [0.0, -1.0, 101.0, float("nan")])
def test_invalid_percent_is_rejected(percent: float) -> None:
    with pytest.raises(ValueError, match="percent: expected"):
        budget_fraction_to_cap(percent, n_nodes=100, n_roots=1)
