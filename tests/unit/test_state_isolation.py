"""Test restoration of process-global random and thread state."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from tests.state_isolation import preserved_global_state


def _snapshot() -> tuple[object, tuple, torch.Tensor, int]:
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.get_num_threads(),
    )


def _assert_snapshot_matches(snapshot: tuple[object, tuple, torch.Tensor, int]) -> None:
    python_state, numpy_state, torch_state, thread_count = snapshot
    assert random.getstate() == python_state
    current_numpy = np.random.get_state()
    assert current_numpy[0] == numpy_state[0]
    np.testing.assert_array_equal(current_numpy[1], numpy_state[1])
    assert current_numpy[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert torch.get_num_threads() == thread_count


def _mutate_global_state(thread_count: int) -> None:
    random.seed(11)
    np.random.seed(12)
    torch.manual_seed(13)
    torch.set_num_threads(thread_count)


def test_preserved_global_state_restores_after_normal_exit() -> None:
    snapshot = _snapshot()
    alternate_threads = 1 if snapshot[3] != 1 else 2
    with preserved_global_state():
        _mutate_global_state(alternate_threads)
    _assert_snapshot_matches(snapshot)


def test_preserved_global_state_restores_after_exception() -> None:
    snapshot = _snapshot()
    alternate_threads = 1 if snapshot[3] != 1 else 2
    with pytest.raises(RuntimeError):
        with preserved_global_state():
            _mutate_global_state(alternate_threads)
            raise RuntimeError("test: expected an exception, got none")
    _assert_snapshot_matches(snapshot)


@pytest.fixture(scope="module")
def module_thread_count() -> int:
    """Set a non-default thread count for two function-scoped tests."""
    original = torch.get_num_threads()
    selected = 1 if original != 1 else 2
    torch.set_num_threads(selected)
    yield selected
    torch.set_num_threads(original)


def test_autouse_fixture_preserves_module_thread_count_first(module_thread_count: int) -> None:
    assert torch.get_num_threads() == module_thread_count


def test_autouse_fixture_preserves_module_thread_count_second(module_thread_count: int) -> None:
    assert torch.get_num_threads() == module_thread_count
