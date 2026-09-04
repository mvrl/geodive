"""Inventory the external artifact bundle entries required by the reference test tier."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Mapping


REFERENCE_ENTRIES: Mapping[str, Path] = MappingProxyType(
    {
        "bound_cache_stem": Path("results/bound_cache/cropmid_final_dense20k"),
        "router_head_bundle": Path("unified/router_all_arms.heads.pt"),
        "budget_head_bundle": Path("unified/budget_sweep.heads.pt"),
        "mechanism_head_bundle": Path("unified/mechanism_arms.heads.pt"),
        "router_summary": Path("unified/router_all_arms.json"),
        "router_records": Path("unified/router_all_arms.records.npz"),
        "tdm_verification": Path("results_pull/tdm_fix_verify/verification.json"),
        "otm_records": Path("results_pull/policy_fullgrid/otm_fullgrid.records.npz"),
        "vas_records": Path("results_pull/policy_fullgrid/vas_fullgrid.records.npz"),
        "zoomeye_manifest": Path("results_pull/zoomeye_system/zoomeye_500_manifest.jsonl"),
        "synthetic_depth": Path("figures/dev/D10_synthetic_depth/synthetic_depth_v1.json"),
        "figure_results": Path("results_pull"),
        "figure_unified": Path("results_pull/unified"),
        "figure_crop": Path("results_pull/crop_v3"),
        "figure_policy": Path("results_pull/policy_fullgrid"),
        "figure_text": Path("results_pull/text_probe_dan"),
        "figure_cases": Path("results_pull/qual_cases_*"),
        "figure_winners": Path("results_pull/qual_wins_bulk"),
        "figure_elite": Path("results_pull/qual_elite"),
    }
)

TEXT_REFERENCE_ENTRIES: Mapping[str, Path] = MappingProxyType(
    {
        "text_main_gallery": Path("gallery_s74_ext.json"),
        "text_main_adaptive": Path("adaptive_s74.json"),
        "text_ablation": Path("ablation_text_s74.json"),
        "text_encoder_clip": Path("tower_clip_vitl14_s74.json"),
        "text_encoder_openclip": Path("tower_openclip_vitl14_s74.json"),
        "text_encoder_remoteclip": Path("tower_remoteclip_vitl14_s74.json"),
        "text_encoder_georsclip": Path("tower_georsclip_vitl14_s74.json"),
        "text_encoder_siglip2": Path("siglip2_s74.json"),
        "text_pointer_aggregate": Path("rlp_text_s74.json"),
    }
)


def _relative_entry(name: str) -> Path:
    if name in REFERENCE_ENTRIES:
        return REFERENCE_ENTRIES[name]
    if name in TEXT_REFERENCE_ENTRIES:
        return TEXT_REFERENCE_ENTRIES[name]
    return Path(name.removeprefix("data:"))


def _matches_expected_kind(path: Path, relative: Path) -> bool:
    return path.is_file() if relative.suffix else path.is_dir()


def _unified_candidates(root: Path, relative: Path) -> tuple[Path, list[Path]] | None:
    if relative.parts[:1] == ("unified",):
        tail = Path(*relative.parts[1:])
    elif relative.parts[:2] == ("results_pull", "unified"):
        tail = Path(*relative.parts[2:])
    else:
        return None
    direct = root / "results_pull" / "unified" / tail
    alternatives = sorted((root / "results_pull").glob(f"unified_*/{tail}"))
    return direct, alternatives


def require(root: Path, name: str) -> Path:
    """Resolve one required entry or fail when the configured bundle is incomplete."""
    relative = _relative_entry(name)
    if name == "bound_cache_stem":
        stem = root / relative
        missing = next(
            (path for path in (stem.with_suffix(".npz"), stem.with_suffix(".json")) if not path.is_file()),
            None,
        )
        if missing is None:
            return stem
        path = missing
    elif unified := _unified_candidates(root, relative):
        direct, alternatives = unified
        if _matches_expected_kind(direct, relative):
            return direct
        if len(alternatives) == 1 and _matches_expected_kind(alternatives[0], relative):
            return alternatives[0]
        path = direct
    elif "*" in relative.as_posix():
        matches = sorted(root.glob(relative.as_posix()))
        if len(matches) == 1 and _matches_expected_kind(matches[0], relative):
            return matches[0]
        path = root / relative
    else:
        path = root / relative
        if _matches_expected_kind(path, relative):
            return path
    raise AssertionError(
        f"{name}: expected an entry under the configured reference root, got {path}"
    )
