"""Convert budget percentages into exact traversal caps."""

from __future__ import annotations

import math
from dataclasses import dataclass

PERCENT_DENOMINATOR = 100.0
FLOOR_EPSILON = 1e-12


@dataclass(frozen=True)
class CapAccounting:
    """Keep requested and realized node caps distinct."""

    requested_percent: float
    requested_cap: int
    realized_cap: int
    n_nodes: int
    n_roots: int

    @property
    def requested_actual_percent(self) -> float:
        """Return the integer requested cap as a gallery percentage."""
        return PERCENT_DENOMINATOR * self.requested_cap / self.n_nodes

    @property
    def realized_percent(self) -> float:
        """Return the realized cap as a gallery percentage."""
        return PERCENT_DENOMINATOR * self.realized_cap / self.n_nodes


def budget_percent_to_cap(percent: float, n_nodes: int, n_roots: int) -> CapAccounting:
    """Floor a requested percentage and enforce the all-roots floor."""
    if not math.isfinite(percent) or not 0.0 < percent <= PERCENT_DENOMINATOR:
        raise ValueError(f"percent: expected finite value in (0, 100], got {percent}")
    if n_nodes <= 0:
        raise ValueError(f"n_nodes: expected positive integer, got {n_nodes}")
    if not 0 < n_roots <= n_nodes:
        raise ValueError(f"n_roots: expected integer in [1, n_nodes], got {n_roots}")
    cap = math.floor((percent / PERCENT_DENOMINATOR) * n_nodes + FLOOR_EPSILON)
    if cap < n_roots:
        floor_percent = PERCENT_DENOMINATOR * n_roots / n_nodes
        raise ValueError(f"percent: expected at least root floor {floor_percent:.6f}, got {percent}")
    return CapAccounting(float(percent), int(cap), int(cap), int(n_nodes), int(n_roots))


def budget_fraction_to_cap(percent: float, n_nodes: int, n_roots: int) -> CapAccounting:
    """Call :func:`budget_percent_to_cap` under the compatibility name."""
    return budget_percent_to_cap(percent, n_nodes, n_roots)


def budget_label(value: float) -> str:
    """Return a stable decimal key for one requested percentage."""
    if math.isclose(value * 10.0, round(value * 10.0), abs_tol=1e-9):
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0")
