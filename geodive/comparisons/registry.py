"""Register comparison preset metadata for configuration validation and dispatch."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.util import find_spec
from types import MappingProxyType
from typing import Any

from geodive.comparisons.rl_pointer.recipe import recipe_defaults


@dataclass(frozen=True)
class PresetMetadata:
    """Describe one registered comparison preset."""

    name: str
    required: frozenset[str]
    timed: bool = False
    defaults: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    dry_run_details: Callable[[Any], Mapping[str, Any]] | None = None


def _rl_pointer_details(config: Any) -> dict[str, Any]:
    from geodive.comparisons.rl_pointer.train import (
        CANONICAL_TARGET_RULE,
        UNIFORM_TARGET_RULE,
    )

    return {
        "tie_targets": {
            "source": "measured_train_exact_vstar_tie_prevalence",
            "threshold": config.parameters["tie_prevalence_threshold"],
            "below_or_equal_threshold": CANONICAL_TARGET_RULE,
            "above_threshold": UNIFORM_TARGET_RULE,
        },
    }


if find_spec("geodive.comparisons.studies") is not None:
    from geodive.comparisons.studies.registry import PRESETS as _STUDY_PRESETS
else:
    _STUDY_PRESETS = ()


_PRESETS = (
    PresetMetadata(
        "baselines.paper",
        frozenset({"cache", "seeds", "k", "val_frac", "draw_seed", "budget_pcts", "depth_levels", "k_values"}),
    ),
    PresetMetadata(
        "tdm.paper",
        frozenset(
            {
                "cache",
                "head_bundle",
                "seeds",
                "k",
                "val_frac",
                "budget_pcts",
                "k_values",
                "n_boot",
                "bootstrap_seed",
                "epochs",
                "learning_rate",
                "batch_pairs",
                "max_descendants",
                "query_limit",
            }
        ),
        defaults=MappingProxyType({"bootstrap_seed": 0}),
    ),
    PresetMetadata(
        "mechanisms.paper",
        frozenset(
            {
                "cache",
                "head_bundle",
                "seeds",
                "k",
                "val_frac",
                "budget_pcts",
                "k_values",
                "beam_widths",
                "attention_temperature",
                "attention_level",
                "levelsync_topk",
                "zoom_thresholds",
                "zoom_depth_biases",
                "zoom_max_branches",
                "epochs",
                "query_limit",
            }
        ),
    ),
    PresetMetadata(
        "mechanisms.admissibility",
        frozenset({"cache", "head_bundle", "seeds", "k", "val_frac", "query_limit", "epochs"}),
    ),
    PresetMetadata(
        "otm.image_fullgrid",
        frozenset(
            {
                "cache",
                "baseline_head_bundle",
                "seeds",
                "k",
                "val_frac",
                "rounds",
                "budget_fracs",
                "k_values",
                "epochs",
                "onpolicy_epochs",
                "quantile",
                "learning_rate",
                "batch_pairs",
                "max_descendants",
                "query_batch",
                "query_limit",
            }
        ),
        timed=True,
    ),
    PresetMetadata(
        "otm.image_sizeaware_control",
        frozenset(
            {
                "cache",
                "baseline_head_bundle",
                "seeds",
                "k",
                "val_frac",
                "rounds",
                "budget_fracs",
                "k_values",
                "epochs",
                "onpolicy_epochs",
                "quantile",
                "learning_rate",
                "batch_pairs",
                "max_descendants",
                "query_batch",
                "query_limit",
            }
        ),
        timed=True,
    ),
    PresetMetadata(
        "otm.text_s74",
        frozenset(
            {
                "cache",
                "baseline_head_bundle",
                "seeds",
                "k",
                "val_frac",
                "rounds",
                "budget_fracs",
                "k_values",
                "epochs",
                "onpolicy_epochs",
                "quantile",
                "learning_rate",
                "batch_pairs",
                "max_descendants",
                "query_batch",
                "query_limit",
            }
        ),
        timed=True,
    ),
    PresetMetadata(
        "vas.paper_fullgrid",
        frozenset(
            {
                "cache",
                "seeds",
                "k",
                "val_frac",
                "budget_fracs",
                "k_values",
                "epochs",
                "baseline_epochs",
                "reward",
                "learning_rate",
                "gamma",
                "key_dim",
                "hidden",
                "batch_queries",
                "query_batch",
                "train_horizon",
                "query_limit",
            }
        ),
        timed=True,
    ),
    PresetMetadata(
        "rl_pointer.image_ninecell",
        frozenset(
            {
                "cache",
                "head_bundle",
                "cells",
                "seeds",
                "k",
                "val_frac",
                "policy_val_frac",
                "head_epochs",
                "k_values",
                "hidden",
                "dropout",
                "bc_epochs",
                "patience",
                "batch_size",
                "microbatch_states",
                "learning_rate",
                "weight_decay",
                "query_limit",
            }
        )
        | frozenset(recipe_defaults()),
        defaults=MappingProxyType(recipe_defaults()),
        dry_run_details=_rl_pointer_details,
    ),
    PresetMetadata(
        "rl_pointer.text_s74",
        frozenset(
            {
                "cache",
                "head_bundle",
                "cells",
                "seeds",
                "k",
                "val_frac",
                "policy_val_frac",
                "head_epochs",
                "k_values",
                "hidden",
                "dropout",
                "bc_epochs",
                "patience",
                "batch_size",
                "microbatch_states",
                "learning_rate",
                "weight_decay",
                "query_limit",
            }
        )
        | frozenset(recipe_defaults()),
        defaults=MappingProxyType(recipe_defaults()),
        dry_run_details=_rl_pointer_details,
    ),
    PresetMetadata(
        "cascade.paper",
        frozenset(
            {
                "cache",
                "cheap_cache",
                "shortlists",
                "cheap_flops",
                "backbone_flops",
                "seeds",
                "k",
                "val_frac",
                "k_values",
                "latency_ratio",
            }
        ),
    ),
    *_STUDY_PRESETS,
    PresetMetadata(
        "sampled_target_bias.paper",
        frozenset({"cache", "sampling_seed", "sensitivity_seeds", "k", "val_frac", "max_descendants"}),
    ),
    PresetMetadata(
        "zoomeye.manifest",
        frozenset({"cache", "subset_size", "selection_seed"}),
    ),
    PresetMetadata(
        "zoomeye.llava_caption_first_tiles4",
        frozenset(
            {
                "api_key",
                "budget_pcts",
                "cache",
                "endpoint",
                "engine",
                "imagery",
                "k_values",
                "kind",
                "manifest",
                "model_revision",
                "query_concurrency",
                "query_indices",
                "request_concurrency",
                "tiles",
                "timeout_seconds",
            }
        ),
    ),
    PresetMetadata(
        "zoomeye.qwen3_caption_first_tiles4",
        frozenset(
            {
                "api_key",
                "budget_pcts",
                "cache",
                "endpoint",
                "engine",
                "imagery",
                "k_values",
                "kind",
                "manifest",
                "model_revision",
                "query_concurrency",
                "query_indices",
                "request_concurrency",
                "tiles",
                "timeout_seconds",
            }
        ),
    ),
)

COMPARISON_PRESETS: Mapping[str, PresetMetadata] = MappingProxyType({metadata.name: metadata for metadata in _PRESETS})


def dry_run_details(config: Any) -> Mapping[str, Any]:
    """Return preset-specific protocol details for a resolved dry run."""
    metadata = COMPARISON_PRESETS.get(config.preset)
    if metadata is None or metadata.dry_run_details is None:
        return {}
    return metadata.dry_run_details(config)


__all__ = ["COMPARISON_PRESETS", "PresetMetadata", "dry_run_details"]
