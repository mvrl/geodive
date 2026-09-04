"""Declare which recipe or external source produces each publication input and which paper ids consume it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from geodive.publication.assets import FIGURE_DISPLAY_FILES, PROSE_FIELDS, TABLE_INPUTS


@dataclass(frozen=True)
class BundleSource:
    """Describe one configured publication bundle input."""

    key: str
    producer: str
    role: str


_PRODUCERS = {
    "training_recipe": "train/config.yaml",
    "bound_cache": "run/configs/cache_image.yaml",
    "mechanism_records": "run/configs/fit_image.yaml",
    "router_records": "run/configs/descent_router.yaml",
    "budget_records": "run/configs/descent_router.yaml",
    "adaptive_records": "run/configs/descent_router.yaml",
}

_ROLES = {
    "ablation_text": "text ablation summary",
    "adapter_pool": "held-out adapter pool summary",
    "adaptive_maxsim": "adaptive late-interaction summary",
    "adaptive_oracle": "adaptive oracle summary",
    "adaptive_oracle_records": "adaptive oracle records",
    "adaptive_records": "adaptive descent records",
    "adaptive_stopk": "adaptive stopping sweep",
    "adaptive_summary": "adaptive descent summary",
    "ann": "ANN timing summary",
    "blom": "order-statistic calibration",
    "blom_gaps": "order-statistic gap summary",
    "bound_admissibility": "bound admissibility check",
    "bound_cache": "bound cache",
    "budget_records": "budget-sweep records",
    "budget_summary": "budget-sweep summary",
    "closure": "full-budget closure check",
    "direct_l2_control": "direct L2 control summary",
    "embargo_comparison": "embargo comparison summary",
    "encoders": "image encoder summaries",
    "exhaustive_maxsim": "exhaustive late-interaction summary",
    "head_decomposition": "bound-head decomposition",
    "latency": "latency summary",
    "main_controls": "main-table control summaries",
    "mechanism_beam": "beam mechanism summary",
    "mechanism_exact_cap": "exact-cap mechanism summary",
    "mechanism_records": "mechanism fit records",
    "mechanism_summary": "mechanism fit summary",
    "mechanisms_submitted": "mechanism comparison summaries",
    "n_counterfactual": "counterfactual size summary",
    "overlap": "overlap sensitivity summary",
    "policy_otm": "OTM policy records",
    "policy_otm_timing": "OTM timing summary",
    "policy_pairs": "paired-policy summary",
    "policy_vas": "VAS policy records",
    "policy_vas_timing": "VAS timing summary",
    "rerank_canonical": "canonical rerank summary",
    "rerank_maxsim": "late-interaction rerank summary",
    "rerank_maxsim_records": "late-interaction rerank records",
    "rerank_plain": "plain rerank summary",
    "rl_pointer": "pointer policy cells",
    "router_records": "router records",
    "router_summary": "router summary",
    "router_visited": "router visited records",
    "sampled_target": "sampled-target bias summary",
    "seed_variance": "training-seed comparison",
    "strata_submitted_basis_depth": "depth-stratified reference",
    "strata_submitted_basis_size": "size-stratified reference",
    "synthetic_depth": "synthetic-depth summary",
    "tdm_records": "TDM records",
    "tdm_verification": "TDM verification summary",
    "text_results": "text retrieval summaries",
    "training_recipe": "resolved training recipe",
    "zoomeye": "ZoomEye comparison summaries",
    "mechanisms_levelsync": "level-synchronous mechanism summary",
}

BUNDLE_SOURCES: Mapping[str, BundleSource] = MappingProxyType({
    key: BundleSource(key=key, producer=_PRODUCERS.get(key, ""), role=role)
    for key, role in _ROLES.items()
})

_TABLE_BUNDLE_INPUTS = {
    "M-T1": ("router_records", "ablation_text"),
    "M-T2": ("rerank_canonical", "adaptive_maxsim", "exhaustive_maxsim"),
    "M-T3": ("bound_cache", "budget_records", "policy_otm", "policy_vas", "rl_pointer"),
    "S-T1": ("text_results",),
    "S-T2": ("text_results",),
    "S-T3": ("router_summary", "encoders"),
    "S-T4": (
        "strata_submitted_basis_size", "strata_submitted_basis_depth",
        "router_records", "bound_cache",
    ),
    "S-T5": (
        "router_summary", "tdm_verification", "router_records", "rerank_maxsim_records",
        "budget_summary", "adaptive_summary", "adaptive_oracle", "rerank_canonical",
        "adaptive_records", "adaptive_oracle_records", "tdm_records", "main_controls",
    ),
    "S-T6": ("blom", "blom_gaps"),
    "S-T7": ("zoomeye",),
    "S-T8": (
        "budget_records", "policy_otm", "policy_vas", "rl_pointer",
        "policy_otm_timing", "policy_vas_timing",
    ),
    "S-T9": (
        "mechanism_beam", "mechanisms_submitted", "mechanisms_levelsync",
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

ASSET_INPUTS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    **{asset: () for asset in FIGURE_DISPLAY_FILES},
    **_TABLE_BUNDLE_INPUTS,
    **{asset: tuple(PROSE_FIELDS[asset]) for asset in PROSE_FIELDS},
    **_UNIVERSAL_INPUTS,
})

UNCONSUMED_INPUTS: tuple[str, ...] = ("policy_pairs", "router_visited")


def lineage_rows() -> list[dict[str, str]]:
    """Render ordered paper-id and bundle-input lineage rows."""
    rows = []
    for asset, inputs in ASSET_INPUTS.items():
        normalized = TABLE_INPUTS.get(asset, "")
        if not inputs:
            rows.append({
                "asset": asset, "normalized_input": normalized,
                "bundle_inputs": "", "producer": "external bundle",
            })
            continue
        for key in inputs:
            source = BUNDLE_SOURCES[key]
            rows.append({
                "asset": asset, "normalized_input": normalized,
                "bundle_inputs": key, "producer": source.producer or "external bundle",
            })
    return rows


__all__ = [
    "ASSET_INPUTS", "BUNDLE_SOURCES", "BundleSource", "UNCONSUMED_INPUTS",
    "lineage_rows",
]
