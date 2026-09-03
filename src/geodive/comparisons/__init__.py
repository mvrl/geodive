"""Register maintained comparison presets behind a flat ArmSpec surface."""

from __future__ import annotations

from geodive.comparisons import (
    adapter_overlap, baselines, cascade, mechanisms, otm, sampled_targets,
    synthetic_depth, systems, tdm, vas, zoomeye,
)
from geodive.comparisons.common import ArmSpec, ComparisonOutput
from geodive.comparisons.rl_pointer import PRESETS as POINTER_PRESETS

_GROUPS = (
    baselines.PRESETS, tdm.PRESETS, mechanisms.PRESETS, otm.PRESETS, vas.PRESETS,
    POINTER_PRESETS, cascade.PRESETS, systems.PRESETS, zoomeye.PRESETS,
    adapter_overlap.PRESETS, synthetic_depth.PRESETS, sampled_targets.PRESETS,
)
ARM_SPECS = {spec.name: spec for group in _GROUPS for spec in group}

if len(ARM_SPECS) != sum(len(group) for group in _GROUPS):
    raise RuntimeError("arm specs: expected unique names, got duplicate")


def get_arm_spec(name: str) -> ArmSpec:
    """Return one maintained comparison preset."""
    try:
        return ARM_SPECS[str(name)]
    except KeyError as exc:
        raise ValueError(f"preset: expected one of {sorted(ARM_SPECS)}, got {name!r}") from exc


__all__ = ["ARM_SPECS", "ArmSpec", "ComparisonOutput", "get_arm_spec"]
