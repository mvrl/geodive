"""Define the publication asset inventory and derive routing maps from it."""

from __future__ import annotations

TABLE_ASSETS = {
    "M-T1": ("m_t1_ablation", "tab_ablation_joint"),
    "M-T2": ("m_t2_rerank", "tab_rerank"),
    "M-T3": ("m_t3_size_strata", None),
    "S-T1": ("s_t1_text_grid", None),
    "S-T2": ("s_t2_text_encoders", "supp_tab_text_encoders"),
    "S-T3": ("s_t3_image_encoders", "supp_tab_encoders"),
    "S-T4": ("s_t4_strata", "supp_tab_strata"),
    "S-T5": ("s_t5_main_full", "supp_tab_main_full"),
    "S-T6": ("s_t6_blom", None),
    "S-T7": ("s_t7_zoomeye", None),
    "S-T8": ("s_t8_policies", None),
    "S-T9": ("s_t9_mechanisms", None),
    "S-T10": ("s_t10_synthetic_depth", None),
}

FIGURE_DISPLAY_FILES = {
    "M-F1": "hierarchical_search.pdf",
    "M-F2": "geodive_arch.pdf",
    "M-F3": "pareto_pair.pdf",
    "M-F4": "qualitative_traversal.pdf",
    "M-F5": "rerank_frontier.pdf",
    "S-F1": "corpus_map_quadtree.pdf",
    "S-F2": "capability.pdf",
    "S-F3": "order_stats.pdf",
    "S-F4": "money_traversal.pdf",
}
FIGURE_ASSETS = FIGURE_DISPLAY_FILES

FIGURE_CUSTODY_INPUTS = {"S-F4": "s_f4_money_traversal"}
TABLE_SUPPORT_FILES = {"M-T1": ("submitted_values/tab_ablation_joint.json",)}

PROSE_FIELDS = {
    "S-P1": {"mechanism_summary": (("table",),),
             "head_decomposition": (("delta_sizeaware_minus_c_n",),),
             "n_counterfactual": (("delta_vs_true_n",),)},
    "S-P2": {"direct_l2_control": (("fit",),), "bound_admissibility": (("arms",),),
             "adaptive_summary": (("table",),), "adaptive_stopk": (("selection",),),
             "adaptive_oracle": (("val_selected",), ("tau0",)),
             "closure": (("metrics",), ("exact_rank_comparison",), ("tie_rate",)),
             "sampled_target": (("primary",),)},
    "S-P3": {"overlap": (("population",), ("headline_metrics",), ("verdict",)),
             "adapter_pool": (("metadata",), ("_systems_measurements_heldout_pool",)),
             "embargo_comparison": (("bootstrap",), ("rows",)),
             "seed_variance": (("summary",),), "training_recipe": (("config",),)},
    "S-P4": {"latency": (("latency_summary_seconds",),),
             "ann": (("amortized_seconds_convention",),)},
    "S-P5": {"router_summary": (("paired", "zoomeye_b00", "5.0"),)},
    "S-P6": {"rerank_canonical": (("table",), ("paired_maxsim_vs_plain",)),
             "rerank_maxsim": (("table",),), "rerank_plain": (("table",),)},
}

TABLE_INPUTS = {asset: values[0] for asset, values in TABLE_ASSETS.items()}
TABLE_FILES = {asset: values[1] for asset, values in TABLE_ASSETS.items() if values[1]}
TABLE_EMITTER_INPUTS = {filename: TABLE_INPUTS[asset] for asset, filename in TABLE_FILES.items()}
FIGURE_FILENAMES = {
    asset.lower().replace("-", "_"): filename
    for asset, filename in FIGURE_DISPLAY_FILES.items()
}

__all__ = [
    "FIGURE_ASSETS", "FIGURE_CUSTODY_INPUTS", "FIGURE_DISPLAY_FILES", "FIGURE_FILENAMES",
    "PROSE_FIELDS", "TABLE_ASSETS", "TABLE_EMITTER_INPUTS", "TABLE_FILES", "TABLE_INPUTS",
    "TABLE_SUPPORT_FILES",
]
