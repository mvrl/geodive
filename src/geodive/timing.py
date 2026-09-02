"""Provide device synchronization, timed blocks, and timing summaries."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class TimedBlock:
    """Store elapsed wall-clock seconds after a timed context exits."""

    seconds: float | None = None


@dataclass(frozen=True)
class TimingSummary:
    """Store standard per-query timing reductions."""

    n: int
    mean: float
    median: float
    p90: float
    minimum: float
    maximum: float

    def as_dict(self, suffix: str = "") -> dict[str, float | int]:
        """Return a stable metric mapping with an optional unit suffix."""
        return {
            "n": self.n,
            f"mean{suffix}": self.mean,
            f"median{suffix}": self.median,
            f"p90{suffix}": self.p90,
            f"min{suffix}": self.minimum,
            f"max{suffix}": self.maximum,
        }


def synchronize(device: str | torch.device | None) -> None:
    """Synchronize only CUDA devices."""
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))


@contextmanager
def timed_block(
    device: str | torch.device | None = None,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> Iterator[TimedBlock]:
    """Measure a block with CUDA synchronization at both boundaries."""
    result = TimedBlock()
    synchronize(device)
    started = clock()
    try:
        yield result
    finally:
        synchronize(device)
        result.seconds = float(clock() - started)


def percentiles(
    values: Sequence[float], levels: Sequence[float] = (50.0, 90.0), *, scale: float = 1.0
) -> dict[str, float]:
    """Return named NumPy percentiles over finite values."""
    array = np.asarray(values, dtype=np.float64) * float(scale)
    requested = np.asarray(levels, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError(f"values: expected non-empty finite one-dimensional values, got {array.shape}")
    if requested.ndim != 1 or np.any((requested < 0.0) | (requested > 100.0)):
        raise ValueError(f"levels: expected values in [0, 100], got {requested.tolist()}")
    computed = np.percentile(array, requested)
    return {f"p{level:g}": float(value) for level, value in zip(requested, computed)}


def summarize_timings(values: Sequence[float], *, scale: float = 1.0) -> TimingSummary:
    """Summarize non-negative finite timings after optional unit scaling."""
    array = np.asarray(values, dtype=np.float64) * float(scale)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all() or np.any(array < 0.0):
        raise ValueError(f"values: expected non-empty non-negative finite timings, got {array.tolist()}")
    return TimingSummary(
        n=len(array),
        mean=float(array.mean()),
        median=float(np.median(array)),
        p90=float(np.percentile(array, 90)),
        minimum=float(array.min()),
        maximum=float(array.max()),
    )


__all__ = ["TimedBlock", "TimingSummary", "percentiles", "summarize_timings", "synchronize", "timed_block"]
