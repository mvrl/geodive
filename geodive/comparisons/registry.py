"""Register comparison preset metadata for configuration validation and dispatch."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class PresetMetadata:
    """Describe one registered comparison preset."""

    name: str
    required: frozenset[str]
    timed: bool = False
    defaults: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    dry_run_details: Callable[[], Mapping[str, Any]] | None = None


def _rl_pointer_details() -> dict[str, Any]:
    from geodive.comparisons.rl_pointer.train import (
        CANONICAL_TARGET_RULE, TIE_PREVALENCE_THRESHOLD, UNIFORM_TARGET_RULE,
    )

    return {
        "tie_targets": {
            "source": "measured_train_exact_vstar_tie_prevalence",
            "threshold": TIE_PREVALENCE_THRESHOLD,
            "below_or_equal_threshold": CANONICAL_TARGET_RULE,
            "above_threshold": UNIFORM_TARGET_RULE,
        },
    }


_PRESETS = (
    PresetMetadata("baselines.paper", frozenset({"cache", "seeds", "k", "val_frac", "draw_seed", "budget_pcts", "depth_levels", "k_values"})),
    PresetMetadata("tdm.paper", frozenset({"cache", "head_bundle", "seeds", "k", "val_frac", "budget_pcts", "k_values", "n_boot", "bootstrap_seed", "epochs", "learning_rate", "batch_pairs", "max_descendants", "query_limit"}), defaults=MappingProxyType({"bootstrap_seed": 0})),
    PresetMetadata("mechanisms.paper", frozenset({"cache", "head_bundle", "seeds", "k", "val_frac", "budget_pcts", "k_values", "beam_widths", "attention_temperature", "attention_level", "levelsync_topk", "zoom_thresholds", "zoom_depth_biases", "zoom_max_branches", "epochs", "query_limit"})),
    PresetMetadata("mechanisms.admissibility", frozenset({"cache", "head_bundle", "seeds", "k", "val_frac", "query_limit"})),
    PresetMetadata("otm.image_fullgrid", frozenset({"cache", "baseline_head_bundle", "seeds", "k", "val_frac", "rounds", "budget_fracs", "k_values", "epochs", "onpolicy_epochs", "quantile", "learning_rate", "batch_pairs", "max_descendants", "query_batch", "query_limit"}), timed=True),
    PresetMetadata("otm.image_sizeaware_control", frozenset({"cache", "baseline_head_bundle", "seeds", "k", "val_frac", "rounds", "budget_fracs", "k_values", "epochs", "onpolicy_epochs", "quantile", "learning_rate", "batch_pairs", "max_descendants", "query_batch", "query_limit"}), timed=True),
    PresetMetadata("otm.text_s74", frozenset({"cache", "baseline_head_bundle", "seeds", "k", "val_frac", "rounds", "budget_fracs", "k_values", "epochs", "onpolicy_epochs", "quantile", "learning_rate", "batch_pairs", "max_descendants", "query_batch", "query_limit"}), timed=True),
    PresetMetadata("vas.paper_fullgrid", frozenset({"cache", "seeds", "k", "val_frac", "budget_fracs", "k_values", "epochs", "baseline_epochs", "reward", "learning_rate", "gamma", "key_dim", "hidden", "batch_queries", "query_batch", "train_horizon", "query_limit"}), timed=True),
    PresetMetadata("rl_pointer.image_ninecell", frozenset({"cache", "head_bundle", "cells", "seeds", "k", "val_frac", "policy_val_frac", "head_epochs", "k_values", "hidden", "dropout", "bc_epochs", "patience", "batch_size", "microbatch_states", "learning_rate", "weight_decay", "query_limit"}), dry_run_details=_rl_pointer_details),
    PresetMetadata("rl_pointer.text_s74", frozenset({"cache", "head_bundle", "cells", "seeds", "k", "val_frac", "policy_val_frac", "head_epochs", "k_values", "hidden", "dropout", "bc_epochs", "patience", "batch_size", "microbatch_states", "learning_rate", "weight_decay", "query_limit"}), dry_run_details=_rl_pointer_details),
    PresetMetadata("cascade.paper", frozenset({"cache", "cheap_gallery", "cheap_queries", "shortlists", "cheap_flops", "backbone_flops", "seeds", "k", "val_frac", "k_values", "latency_ratio"})),
    PresetMetadata("systems.paper", frozenset({"cache", "records", "latency_measurement", "ann_query_seconds", "warmup", "repeats", "budgets", "query_limit"})),
    PresetMetadata("adapter_overlap.paper", frozenset({"canonical_records", "heldout_records", "heldout_pool", "arms", "budget_pcts", "k_values", "n_boot", "bootstrap_seed"}), defaults=MappingProxyType({"bootstrap_seed": 0})),
    PresetMetadata("synthetic_depth.paper", frozenset({"dim", "n_trees", "depths", "rho", "query_mix", "n_queries", "seeds", "calibration_seed_offset", "budget_pcts", "quantile"})),
    PresetMetadata("sampled_target_bias.paper", frozenset({"cache", "sampling_seed", "sensitivity_seeds", "k", "val_frac", "max_descendants"})),
    PresetMetadata("zoomeye.llava_caption_first_tiles4", frozenset({"api_key", "budget_pcts", "cache", "endpoint", "engine", "imagery", "k_values", "kind", "manifest", "model_revision", "query_concurrency", "query_indices", "request_concurrency", "tiles", "timeout_seconds"})),
    PresetMetadata("zoomeye.qwen3_caption_first_tiles4", frozenset({"api_key", "budget_pcts", "cache", "endpoint", "engine", "imagery", "k_values", "kind", "manifest", "model_revision", "query_concurrency", "query_indices", "request_concurrency", "tiles", "timeout_seconds"})),
)

COMPARISON_PRESETS: Mapping[str, PresetMetadata] = MappingProxyType(
    {metadata.name: metadata for metadata in _PRESETS}
)


def dry_run_details(config: Any) -> Mapping[str, Any]:
    """Return preset-specific protocol details for a resolved dry run."""
    metadata = COMPARISON_PRESETS.get(config.preset)
    if metadata is None or metadata.dry_run_details is None:
        return {}
    return metadata.dry_run_details()


__all__ = ["COMPARISON_PRESETS", "PresetMetadata", "dry_run_details"]
