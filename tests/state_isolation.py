"""Snapshot and restore process-global random and thread state around test code."""

from __future__ import annotations

import contextlib
import random
from collections.abc import Iterator

import numpy as np
import torch


@contextlib.contextmanager
def preserved_global_state() -> Iterator[None]:
    """Preserve process-global random state and the Torch thread count."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    thread_count = torch.get_num_threads()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if torch.get_num_threads() != thread_count:
            torch.set_num_threads(thread_count)
        if cuda_state is not None and torch.cuda.is_initialized():
            torch.cuda.set_rng_state_all(cuda_state)
