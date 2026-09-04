"""Register comparison presets behind a flat ComparisonSpec surface."""

from __future__ import annotations

from geodive.comparisons import (
    adapter_overlap, baselines, cascade, mechanisms, otm, sampled_targets,
    synthetic_depth, systems, tdm, vas, zoomeye,
)
from geodive.comparisons.spec import ComparisonSpec, ComparisonOutput
from geodive.comparisons.rl_pointer import PRESETS as POINTER_PRESETS

_GROUPS = (
    baselines.PRESETS, tdm.PRESETS, mechanisms.PRESETS, otm.PRESETS, vas.PRESETS,
    POINTER_PRESETS, cascade.PRESETS, systems.PRESETS, zoomeye.PRESETS,
    adapter_overlap.PRESETS, synthetic_depth.PRESETS, sampled_targets.PRESETS,
)
COMPARISON_SPECS = {spec.name: spec for group in _GROUPS for spec in group}

if len(COMPARISON_SPECS) != sum(len(group) for group in _GROUPS):
    raise RuntimeError("comparison specs: expected unique names, got duplicate")


def get_comparison_spec(name: str) -> ComparisonSpec:
    """Return one registered comparison preset."""
    try:
        return COMPARISON_SPECS[str(name)]
    except KeyError as exc:
        raise ValueError(f"preset: expected one of {sorted(COMPARISON_SPECS)}, got {name!r}") from exc


__all__ = ["COMPARISON_SPECS", "ComparisonSpec", "ComparisonOutput", "get_comparison_spec"]
