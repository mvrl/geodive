"""Test frozen fit-seed compatibility and reset hooks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from geodive.rng import fit_seed, seed_fit


@pytest.mark.parametrize(
    ("base_seed", "fold", "label", "expected"),
    [
        (0, 0, "sizeaware", 1185230892017051822),
        (0, 1, "direct_pinball", 7622380247942213821),
        (1, 2, "tdm", 4746338524881109364),
        (42, 0, "bound", 619531288523977505),
        (2147483647, 17, "text_s74", 6690577758460725091),
    ],
)
def test_fit_seed_matches_frozen_source_literals(base_seed: int, fold: int, label: str, expected: int) -> None:
    assert fit_seed(base_seed, fold, label) == expected


def test_seed_fit_replays_streams_and_invokes_hooks() -> None:
    calls: list[str] = []
    seed_fit(3, 1, "sizeaware", reset_hooks=(lambda: calls.append("reset"),))
    numpy_first = np.random.random()
    torch_first = torch.rand(1).item()
    seed_fit(3, 1, "sizeaware")
    assert np.random.random() == numpy_first
    assert torch.rand(1).item() == torch_first
    assert calls == ["reset"]
