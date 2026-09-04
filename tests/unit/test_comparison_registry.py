"""Test that every comparison preset is registered once for validation and for dispatch."""

from pathlib import Path
from types import SimpleNamespace

from geodive.comparisons import COMPARISON_SPECS
from geodive.comparisons.registry import COMPARISON_PRESETS, dry_run_details


PRESET_NAMES = {
    "adapter_overlap.paper",
    "baselines.paper",
    "cascade.paper",
    "mechanisms.admissibility",
    "mechanisms.paper",
    "otm.image_fullgrid",
    "otm.image_sizeaware_control",
    "otm.text_s74",
    "rl_pointer.image_ninecell",
    "rl_pointer.text_s74",
    "sampled_target_bias.paper",
    "synthetic_depth.paper",
    "systems.paper",
    "tdm.paper",
    "vas.paper_fullgrid",
    "zoomeye.llava_caption_first_tiles4",
    "zoomeye.qwen3_caption_first_tiles4",
}

TIMED_NAMES = {
    "otm.image_fullgrid",
    "otm.image_sizeaware_control",
    "otm.text_s74",
    "vas.paper_fullgrid",
}

REQUIRED_KEYS = {
    "baselines.paper": {"cache", "seeds", "k", "val_frac", "draw_seed", "budget_pcts", "depth_levels", "k_values"},
    "tdm.paper": {"cache", "head_bundle", "seeds", "k", "val_frac", "budget_pcts", "k_values", "n_boot", "bootstrap_seed", "epochs", "learning_rate", "batch_pairs", "max_descendants", "query_limit"},
    "mechanisms.paper": {"cache", "head_bundle", "seeds", "k", "val_frac", "budget_pcts", "k_values", "beam_widths", "attention_temperature", "attention_level", "levelsync_topk", "zoom_thresholds", "zoom_depth_biases", "zoom_max_branches", "epochs", "query_limit"},
    "mechanisms.admissibility": {"cache", "head_bundle", "seeds", "k", "val_frac", "query_limit"},
    "otm.image_fullgrid": {"cache", "baseline_head_bundle", "seeds", "k", "val_frac", "rounds", "budget_fracs", "k_values", "epochs", "onpolicy_epochs", "quantile", "learning_rate", "batch_pairs", "max_descendants", "query_batch", "query_limit"},
    "otm.image_sizeaware_control": {"cache", "baseline_head_bundle", "seeds", "k", "val_frac", "rounds", "budget_fracs", "k_values", "epochs", "onpolicy_epochs", "quantile", "learning_rate", "batch_pairs", "max_descendants", "query_batch", "query_limit"},
    "otm.text_s74": {"cache", "baseline_head_bundle", "seeds", "k", "val_frac", "rounds", "budget_fracs", "k_values", "epochs", "onpolicy_epochs", "quantile", "learning_rate", "batch_pairs", "max_descendants", "query_batch", "query_limit"},
    "vas.paper_fullgrid": {"cache", "seeds", "k", "val_frac", "budget_fracs", "k_values", "epochs", "baseline_epochs", "reward", "learning_rate", "gamma", "key_dim", "hidden", "batch_queries", "query_batch", "train_horizon", "query_limit"},
    "rl_pointer.image_ninecell": {"cache", "head_bundle", "cells", "seeds", "k", "val_frac", "policy_val_frac", "head_epochs", "k_values", "hidden", "dropout", "bc_epochs", "patience", "batch_size", "microbatch_states", "learning_rate", "weight_decay", "query_limit"},
    "rl_pointer.text_s74": {"cache", "head_bundle", "cells", "seeds", "k", "val_frac", "policy_val_frac", "head_epochs", "k_values", "hidden", "dropout", "bc_epochs", "patience", "batch_size", "microbatch_states", "learning_rate", "weight_decay", "query_limit"},
    "cascade.paper": {"cache", "cheap_gallery", "cheap_queries", "shortlists", "cheap_flops", "backbone_flops", "seeds", "k", "val_frac", "k_values", "latency_ratio"},
    "systems.paper": {"cache", "records", "latency_measurement", "ann_query_seconds", "warmup", "repeats", "budgets", "query_limit"},
    "adapter_overlap.paper": {"canonical_records", "heldout_records", "heldout_pool", "arms", "budget_pcts", "k_values", "n_boot", "bootstrap_seed"},
    "synthetic_depth.paper": {"dim", "n_trees", "depths", "rho", "query_mix", "n_queries", "seeds", "calibration_seed_offset", "budget_pcts", "quantile"},
    "sampled_target_bias.paper": {"cache", "sampling_seed", "sensitivity_seeds", "k", "val_frac", "max_descendants"},
    "zoomeye.llava_caption_first_tiles4": {"api_key", "budget_pcts", "cache", "endpoint", "engine", "imagery", "k_values", "kind", "manifest", "model_revision", "query_concurrency", "query_indices", "request_concurrency", "tiles", "timeout_seconds"},
    "zoomeye.qwen3_caption_first_tiles4": {"api_key", "budget_pcts", "cache", "endpoint", "engine", "imagery", "k_values", "kind", "manifest", "model_revision", "query_concurrency", "query_indices", "request_concurrency", "tiles", "timeout_seconds"},
}

RL_POINTER_DETAILS = {
    "tie_targets": {
        "source": "measured_train_exact_vstar_tie_prevalence",
        "threshold": 0.001,
        "below_or_equal_threshold": "canonical_smaller_node_index",
        "above_threshold": "uniform_over_exact_argmax_set",
    }
}


def test_config_and_dispatch_register_the_same_presets() -> None:
    assert set(COMPARISON_SPECS) == PRESET_NAMES
    assert set(COMPARISON_PRESETS) == PRESET_NAMES
    assert {
        name: metadata.required for name, metadata in COMPARISON_PRESETS.items()
    } == {name: frozenset(keys) for name, keys in REQUIRED_KEYS.items()}


def test_timed_preset_names_are_frozen() -> None:
    assert {
        name for name, metadata in COMPARISON_PRESETS.items() if metadata.timed
    } == TIMED_NAMES


def test_dry_run_details_are_frozen() -> None:
    for preset in PRESET_NAMES:
        expected = RL_POINTER_DETAILS if preset.startswith("rl_pointer.") else {}
        assert dry_run_details(SimpleNamespace(preset=preset)) == expected


def test_bootstrap_recipes_resolve_explicit_and_default_seeds(tmp_path) -> None:
    from geodive.comparisons.config import load_compare_config

    recipes = (
        Path("run/configs/compare_adapter_overlap.yaml"),
        Path("run/configs/compare_tdm.yaml"),
    )
    for recipe in recipes:
        assert load_compare_config(recipe).parameters["bootstrap_seed"] == 0
        raw = recipe.read_text(encoding="utf-8")
        without_seed = raw.replace("  bootstrap_seed: 0\n", "")
        assert without_seed != raw
        omitted = tmp_path / recipe.name
        omitted.write_text(without_seed, encoding="utf-8")
        assert load_compare_config(omitted).parameters["bootstrap_seed"] == 0


def test_other_comparison_recipes_have_no_bootstrap_seed() -> None:
    from geodive.comparisons.config import load_compare_config

    recipes = sorted(Path("run/configs").glob("compare_*.yaml"))
    recipes.extend([
        Path("run/configs/text_compare_otm_s74.yaml"),
        Path("run/configs/text_compare_rl_s74.yaml"),
    ])
    bootstrap = {"compare_adapter_overlap.yaml", "compare_tdm.yaml"}
    assert len(recipes) == 17
    for recipe in recipes:
        present = "bootstrap_seed" in load_compare_config(recipe).parameters
        assert present == (recipe.name in bootstrap)
