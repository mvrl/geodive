"""Register descent policy names, their fit dependencies, and the depth-bias schedule."""

from collections.abc import Sequence

import numpy as np

from geodive.bounds.registry import HEAD_SPECS

ZOOMEYE_BIASES = {f"zoomeye_b{value:02d}": value / 10.0 for value in range(0, 11, 2)}
VARIANCE_KAPPAS = (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
BLOM_SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
VARIANCE_POLICIES = {"variance_fixedk", "variance_blom"}
FIT_FREE_POLICIES = {"cosine", "oracle"}


def is_registered_policy(policy: str) -> bool:
    return (
        policy in HEAD_SPECS or policy in FIT_FREE_POLICIES
        or policy in ZOOMEYE_BIASES or policy == "variance_blom"
    )


def fit_policy_names(policies: Sequence[str]) -> tuple[str, ...]:
    output: list[str] = []
    for policy in policies:
        candidate = "variance_fixedk" if policy == "variance_blom" else policy
        if policy in ZOOMEYE_BIASES:
            candidate = "direct_pinball"
        if candidate not in FIT_FREE_POLICIES and candidate not in output:
            output.append(candidate)
    return tuple(output)


def _zscore(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    return (values - values.mean(1, keepdims=True)) / (values.std(1, keepdims=True) + 1e-9)


def zoomeye_priority(
    cosine: np.ndarray, direct: np.ndarray, depth: np.ndarray, bias: float,
) -> np.ndarray:
    max_depth = float(depth.max())
    weight = (np.full_like(depth, bias) if max_depth == 0.0 else
              ((1.0 - bias) / max_depth**2) * depth**2 + bias)
    return (_zscore(cosine) * weight[None, :] + _zscore(direct) * (1.0 - weight[None, :])).astype(np.float32)


def requires_direct_scores(policies: Sequence[str]) -> bool:
    return any(policy in ZOOMEYE_BIASES for policy in policies)


def requires_variance_scores(policies: Sequence[str]) -> bool:
    return any(policy in VARIANCE_POLICIES for policy in policies)


def variance_grid(policy: str) -> tuple[float, ...]:
    return BLOM_SCALES if policy == "variance_blom" else VARIANCE_KAPPAS
