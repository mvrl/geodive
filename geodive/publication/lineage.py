"""Declare which recipe or external source produces each publication input and which paper ids consume it."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from geodive.publication.assets import FIGURE_DISPLAY_FILES, PROSE_FIELDS, TABLE_INPUTS


_PRODUCERS = {
    "adaptive_records": "run/configs/descent_adaptive.yaml",
    "bound_cache": "run/configs/cache_image.yaml",
    "budget_records": "run/configs/descent_budget_sweep.yaml",
    "main_controls": "run/configs/compare_cascade.yaml",
    "mechanism_records": "run/configs/descent_mechanisms.yaml",
    "policy_otm": "run/configs/compare_otm.yaml",
    "policy_vas": "run/configs/compare_vas.yaml",
    "router_records": "run/configs/descent_router.yaml",
    "router_visited": "run/configs/descent_router_visited.yaml",
    "tdm_records": "run/configs/descent_tdm_paper.yaml",
}

# A recipe qualifies only when its emitted payload supports the bundle reader.
# Source-specific summaries and file families without such a writer are external.
# The main_controls recipe supplies cascade_cv.json; its other members are external.
BUNDLE_SOURCES: Mapping[str, str] = MappingProxyType(
    {
        key: _PRODUCERS.get(key, "")
        for key in (
            "ablation_text",
            "adapter_pool",
            "adaptive_maxsim",
            "adaptive_oracle",
            "adaptive_oracle_records",
            "adaptive_records",
            "adaptive_stopk",
            "adaptive_summary",
            "ann",
            "blom",
            "blom_gaps",
            "bound_admissibility",
            "bound_cache",
            "budget_records",
            "budget_summary",
            "closure",
            "direct_l2_control",
            "embargo_comparison",
            "encoders",
            "exhaustive_maxsim",
            "head_decomposition",
            "latency",
            "main_controls",
            "mechanism_beam",
            "mechanism_exact_cap",
            "mechanism_records",
            "mechanism_summary",
            "mechanisms_submitted",
            "n_counterfactual",
            "overlap",
            "policy_otm",
            "policy_otm_timing",
            "policy_pairs",
            "policy_vas",
            "policy_vas_timing",
            "rerank_canonical",
            "rerank_maxsim",
            "rerank_maxsim_records",
            "rerank_plain",
            "rl_pointer",
            "router_records",
            "router_summary",
            "router_visited",
            "sampled_target",
            "seed_variance",
            "strata_submitted_basis_depth",
            "strata_submitted_basis_size",
            "synthetic_depth",
            "tdm_records",
            "tdm_verification",
            "text_results",
            "training_recipe",
            "zoomeye",
            "mechanisms_levelsync",
        )
    }
)

_TABLE_BUNDLE_INPUTS = {
    "M-T1": ("router_records", "ablation_text"),
    "M-T2": ("rerank_canonical", "adaptive_maxsim", "exhaustive_maxsim"),
    "M-T3": ("bound_cache", "budget_records", "policy_otm", "policy_vas", "rl_pointer"),
    "S-T1": ("text_results",),
    "S-T2": ("text_results",),
    "S-T3": ("router_summary", "encoders"),
    "S-T4": (
        "strata_submitted_basis_size",
        "strata_submitted_basis_depth",
        "router_records",
        "bound_cache",
    ),
    "S-T5": (
        "router_summary",
        "tdm_verification",
        "router_records",
        "rerank_maxsim_records",
        "budget_summary",
        "adaptive_summary",
        "adaptive_oracle",
        "rerank_canonical",
        "adaptive_records",
        "adaptive_oracle_records",
        "tdm_records",
        "main_controls",
    ),
    "S-T6": ("blom", "blom_gaps"),
    "S-T7": ("zoomeye",),
    "S-T8": (
        "budget_records",
        "policy_otm",
        "policy_vas",
        "rl_pointer",
        "policy_otm_timing",
        "policy_vas_timing",
    ),
    "S-T9": (
        "mechanism_beam",
        "mechanisms_submitted",
        "mechanisms_levelsync",
        "mechanism_exact_cap",
    ),
    "S-T10": ("synthetic_depth",),
}

_UNIVERSAL_INPUTS = {
    "U-1": ("training_recipe",),
    "U-2": ("bound_cache",),
    "U-3": ("text_results",),
    "U-4": ("mechanism_records",),
    "U-5": ("router_records", "budget_records", "adaptive_records"),
}

ASSET_INPUTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        **{asset: () for asset in FIGURE_DISPLAY_FILES},
        **_TABLE_BUNDLE_INPUTS,
        **{asset: tuple(PROSE_FIELDS[asset]) for asset in PROSE_FIELDS},
        **_UNIVERSAL_INPUTS,
    }
)

UNCONSUMED_INPUTS: tuple[str, ...] = ("policy_pairs", "router_visited")


def lineage_rows() -> list[dict[str, str]]:
    """Render ordered paper-id and bundle-input lineage rows."""
    rows = []
    for asset, inputs in ASSET_INPUTS.items():
        normalized = TABLE_INPUTS.get(asset, "")
        if not inputs:
            rows.append(
                {
                    "asset": asset,
                    "normalized_input": normalized,
                    "bundle_inputs": "",
                    "producer": "external bundle",
                }
            )
            continue
        for key in inputs:
            rows.append(
                {
                    "asset": asset,
                    "normalized_input": normalized,
                    "bundle_inputs": key,
                    "producer": BUNDLE_SOURCES[key] or "external bundle",
                }
            )
    return rows


__all__ = [
    "ASSET_INPUTS",
    "BUNDLE_SOURCES",
    "UNCONSUMED_INPUTS",
    "lineage_rows",
]
