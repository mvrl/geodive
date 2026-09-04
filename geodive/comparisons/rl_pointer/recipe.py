"""Validate pointer recipe parameters against the checkpoint feature contract."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

from geodive.config import ConfigError, validate_positive_integer

CHECKPOINT_BUDGET_PCTS = (5, 10, 25)
CHECKPOINT_MAX_DEPTH = 4


def validate_feature_contract(budget_pcts=CHECKPOINT_BUDGET_PCTS, max_depth=CHECKPOINT_MAX_DEPTH):
    """Require the feature vocabulary encoded by the checkpoint weights."""
    if (
        not isinstance(budget_pcts, (list, tuple))
        or tuple(budget_pcts) != CHECKPOINT_BUDGET_PCTS
        or any(isinstance(value, bool) or not isinstance(value, int) for value in budget_pcts)
    ):
        raise ConfigError(
            f"parameters.budget_pcts: expected checkpoint order {CHECKPOINT_BUDGET_PCTS}, got {budget_pcts}"
        )
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth != CHECKPOINT_MAX_DEPTH:
        raise ConfigError(f"parameters.max_depth: expected checkpoint depth {CHECKPOINT_MAX_DEPTH}, got {max_depth}")


def validate_tie_threshold(threshold):
    """Require a finite prevalence threshold in the closed unit interval."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ConfigError(f"parameters.tie_prevalence_threshold: expected value in [0, 1], got {threshold}")


@dataclass(frozen=True)
class PointerRecipe:
    """Hold scientific defaults for pointer features and oracle demonstrations."""

    budget_pcts: tuple[int, ...] = CHECKPOINT_BUDGET_PCTS
    max_depth: int = CHECKPOINT_MAX_DEPTH
    states_per_bin: int = 32
    oracle_horizon_pct: float = 25
    tie_prevalence_threshold: float = 0.001

    def __post_init__(self) -> None:
        validate_feature_contract(self.budget_pcts, self.max_depth)
        object.__setattr__(self, "budget_pcts", tuple(self.budget_pcts))
        validate_positive_integer("parameters.states_per_bin", self.states_per_bin)
        horizon = self.oracle_horizon_pct
        if (
            isinstance(horizon, bool)
            or not isinstance(horizon, (int, float))
            or not math.isfinite(horizon)
            or not max(self.budget_pcts) <= horizon <= 100
        ):
            raise ConfigError(
                f"parameters.oracle_horizon_pct: expected value in [{max(self.budget_pcts)}, 100], got {horizon}"
            )
        validate_tie_threshold(self.tie_prevalence_threshold)

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, Any]) -> PointerRecipe:
        """Resolve supplied recipe keys with defaults for omitted keys."""
        return cls(**{field.name: parameters[field.name] for field in fields(cls) if field.name in parameters})


DEFAULT_RECIPE = PointerRecipe()


def recipe_defaults() -> dict[str, Any]:
    """Return parameter defaults for comparison preset registration."""
    return asdict(DEFAULT_RECIPE)
