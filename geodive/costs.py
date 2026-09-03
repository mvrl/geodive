"""Represent traversal caps and convert them through an explicit cost basis."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

PERCENT_DENOMINATOR = 100.0
MILLISECONDS_PER_SECOND = 1000.0
GFLOPS_PER_TFLOP = 1000.0
FLOOR_EPSILON = 1e-12


@dataclass(frozen=True)
class CostBasis:
    """Name the measured constants used for cost conversion."""

    id: str
    forward_ms_per_tile: float
    gflops_per_tile: float
    hardware: str
    batch_size: int
    tf32: bool
    definition: str

    def __post_init__(self) -> None:
        if self.forward_ms_per_tile <= 0 or not math.isfinite(self.forward_ms_per_tile):
            raise ValueError(f"forward_ms_per_tile: expected positive finite value, got {self.forward_ms_per_tile}")
        if self.gflops_per_tile <= 0 or not math.isfinite(self.gflops_per_tile):
            raise ValueError(f"gflops_per_tile: expected positive finite value, got {self.gflops_per_tile}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size: expected positive integer, got {self.batch_size}")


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

    def with_realized(self, realized_cap: int) -> "CapAccounting":
        """Return accounting with a measured whole-batch realization."""
        if realized_cap < 0:
            raise ValueError(f"realized_cap: expected non-negative integer, got {realized_cap}")
        return replace(self, realized_cap=int(realized_cap))


@dataclass(frozen=True)
class TraversalCost:
    """Store one traversal's requested cap and realized node count."""

    requested_cap: int | None
    realized_cap: int

    def __post_init__(self) -> None:
        if self.requested_cap is not None and self.requested_cap < 0:
            raise ValueError(
                f"requested_cap: expected non-negative integer or None, got {self.requested_cap}"
            )
        if self.realized_cap < 0:
            raise ValueError(f"realized_cap: expected non-negative integer, got {self.realized_cap}")


@dataclass(frozen=True)
class CostEstimate:
    """Store requested and realized time and compute estimates."""

    requested_seconds: float
    realized_seconds: float
    requested_tflops: float
    realized_tflops: float


def budget_fraction_to_cap(percent: float, n_nodes: int, n_roots: int) -> CapAccounting:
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


def budget_label(value: float) -> str:
    """Return a stable decimal key for one requested percentage."""
    if math.isclose(value * 10.0, round(value * 10.0), abs_tol=1e-9):
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0")


def cost_from_caps(caps: CapAccounting, basis: CostBasis) -> CostEstimate:
    """Convert requested and realized caps to seconds and TFLOPs."""
    seconds_per_tile = basis.forward_ms_per_tile / MILLISECONDS_PER_SECOND
    tflops_per_tile = basis.gflops_per_tile / GFLOPS_PER_TFLOP
    return CostEstimate(
        requested_seconds=caps.requested_cap * seconds_per_tile,
        realized_seconds=caps.realized_cap * seconds_per_tile,
        requested_tflops=caps.requested_cap * tflops_per_tile,
        realized_tflops=caps.realized_cap * tflops_per_tile,
    )
