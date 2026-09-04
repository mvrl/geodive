"""Create stable fit seeds and reset random generators."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Iterable

import numpy as np
import torch


def fit_seed(base_seed: int, fold: int, seed_label: str) -> int:
    """Derive the stable 63-bit seed for one labeled fit."""
    digest = hashlib.blake2b(
        f"{int(base_seed)}|{int(fold)}|{seed_label}".encode(),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF


def reset_rngs(seed: int) -> None:
    """Reset Python, NumPy, Torch, and available CUDA generators."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reset_fit_rngs(
    base_seed: int,
    fold: int,
    seed_label: str,
    *,
    reset_hooks: Iterable[Callable[[], None]] = (),
) -> int:
    """Reset fit random streams and invoke model reset hooks in order."""
    seed = fit_seed(base_seed, fold, seed_label)
    reset_rngs(seed)
    for reset in reset_hooks:
        reset()
    return seed


# seed_fit is the compatibility name for reset_fit_rngs.
seed_fit = reset_fit_rngs


__all__ = ["fit_seed", "reset_fit_rngs", "reset_rngs", "seed_fit"]
