"""Describe comparison study presets without loading their implementations."""

from types import MappingProxyType

from geodive.comparisons.registry import PresetMetadata


PRESETS = (
    PresetMetadata(
        "systems.paper",
        frozenset(
            {
                "cache",
                "records",
                "latency_measurement",
                "ann_query_seconds",
                "warmup",
                "repeats",
                "budgets",
                "query_limit",
            }
        ),
    ),
    PresetMetadata(
        "adapter_overlap.paper",
        frozenset(
            {
                "canonical_records",
                "heldout_records",
                "heldout_pool",
                "arms",
                "budget_pcts",
                "k_values",
                "n_boot",
                "bootstrap_seed",
            }
        ),
        defaults=MappingProxyType({"bootstrap_seed": 0}),
    ),
    PresetMetadata(
        "synthetic_depth.paper",
        frozenset(
            {
                "dim",
                "n_trees",
                "depths",
                "rho",
                "query_mix",
                "n_queries",
                "seeds",
                "calibration_seed_offset",
                "budget_pcts",
                "quantile",
            }
        ),
    ),
)
