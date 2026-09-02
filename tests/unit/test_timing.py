"""Test device-aware timed blocks and timing reductions."""

from __future__ import annotations

import pytest

from geodive.timing import percentiles, summarize_timings, synchronize, timed_block


def test_cpu_timed_block_uses_injected_clock() -> None:
    values = iter([4.0, 4.25])
    with timed_block("cpu", clock=lambda: next(values)) as result:
        assert result.seconds is None
    assert result.seconds == pytest.approx(0.25)


def test_cuda_synchronization_is_conditional(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr("geodive.timing.torch.cuda.synchronize", lambda device: calls.append(str(device)))
    synchronize("cpu")
    synchronize("cuda:0")
    assert calls == ["cuda:0"]


def test_percentiles_and_summary() -> None:
    assert percentiles([1, 2, 3, 4], (50, 90), scale=10) == pytest.approx({"p50": 25, "p90": 37})
    summary = summarize_timings([0.1, 0.2, 0.3])
    assert summary.n == 3
    assert summary.mean == pytest.approx(0.2)
    assert summary.median == pytest.approx(0.2)
    assert summary.p90 == pytest.approx(0.28)
    with pytest.raises(ValueError, match="values"):
        summarize_timings([])
