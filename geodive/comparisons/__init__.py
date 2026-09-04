"""Register comparison presets behind a flat ComparisonSpec surface."""

from __future__ import annotations

from importlib.util import find_spec

from geodive.comparisons import (
    baselines,
    cascade,
    mechanisms,
    otm,
    sampled_targets,
    tdm,
    vas,
    zoomeye,
)
from geodive.comparisons.spec import ComparisonSpec, ComparisonOutput
from geodive.comparisons.rl_pointer import PRESETS as POINTER_PRESETS

if find_spec("geodive.comparisons.studies") is not None:
    from geodive.comparisons.studies import (
        adapter_overlap as _overlap,
        synthetic_depth as _synthetic,
        systems as _systems,
    )

    _SYSTEMS_PRESETS = _systems.PRESETS
    _OVERLAP_PRESETS = _overlap.PRESETS
    _SYNTHETIC_PRESETS = _synthetic.PRESETS
else:
    _SYSTEMS_PRESETS = _OVERLAP_PRESETS = _SYNTHETIC_PRESETS = ()

_GROUPS = (
    baselines.PRESETS,
    tdm.PRESETS,
    mechanisms.PRESETS,
    otm.PRESETS,
    vas.PRESETS,
    POINTER_PRESETS,
    cascade.PRESETS,
    _SYSTEMS_PRESETS,
    zoomeye.PRESETS,
    _OVERLAP_PRESETS,
    _SYNTHETIC_PRESETS,
    sampled_targets.PRESETS,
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
