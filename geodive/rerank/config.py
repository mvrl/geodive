"""Typed recipes for reranking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from geodive.config import ConfigError, ScriptConfig, load_typed_config

RERANK_DEFAULTS = {
    "shortlist": 200,
    "k_values": [1, 5, 10],
    "n_boot": 1000,
    "bootstrap_seed": 0,
    "gallery_batch": 256,
    "visited_batch": 32,
    "candidate_batch": 64,
    "reference_root": "data:references/rerank",
}


@dataclass(frozen=True, kw_only=True)
class RerankConfig(ScriptConfig):
    """Configure plain or MaxSim reranking."""

    preset: str
    candidate_universes: tuple[str, ...]
    arms: tuple[str, ...]
    shortlist: int
    budget_pcts: tuple[float, ...]
    records: str
    adaptive_records: str
    cache: str
    patch_cache: str
    k_values: tuple[int, ...]
    n_boot: int
    bootstrap_seed: int
    query_batch: int
    gallery_batch: int
    visited_batch: int
    candidate_batch: int
    gallery_residency: str
    allow_tf32: bool
    reference_root: str


def validate_rerank_config(config: Any) -> None:
    """Validate candidate universes, sources, and compute widths."""
    allowed = {"cosine_shortlist", "full_gallery"}
    unknown = sorted(set(config.candidate_universes).difference(allowed))
    has_records = bool(config.records or config.adaptive_records)
    if unknown:
        raise ConfigError(f"candidate_universes: expected registered names, got {unknown}")
    if not config.candidate_universes and not has_records:
        raise ConfigError(
            "candidate_universes: expected registered names or record sources, got empty"
        )
    if len(set(config.candidate_universes)) != len(config.candidate_universes):
        raise ConfigError(f"candidate_universes: expected unique names, got {config.candidate_universes}")
    if config.candidate_universes and not config.patch_cache:
        raise ConfigError("patch_cache: expected cache for MaxSim universes, got empty")
    if has_records and not config.arms:
        raise ConfigError("arms: expected names for visited replay, got empty")
    if config.records and not config.budget_pcts:
        raise ConfigError("budget_pcts: expected values for fixed replay, got empty")
    allowed_residency = {"device", "streaming"}
    if config.gallery_residency not in allowed_residency:
        raise ConfigError(
            f"gallery_residency: expected one of {sorted(allowed_residency)}, "
            f"got {config.gallery_residency!r}"
        )
    widths = (config.shortlist, config.n_boot, config.query_batch,
              config.gallery_batch, config.visited_batch, config.candidate_batch,
              *config.k_values)
    if any(value <= 0 for value in widths):
        raise ConfigError(f"compute widths: expected positive values, got {widths}")
    if config.bootstrap_seed < 0:
        raise ConfigError(
            f"bootstrap_seed: expected non-negative integer, got {config.bootstrap_seed}"
        )


def load_rerank_config(path: str | Path) -> RerankConfig:
    """Load and validate one reranking experiment."""
    config = load_typed_config(path, RerankConfig, defaults=RERANK_DEFAULTS)
    validate_rerank_config(config)
    return config


__all__ = ["RerankConfig", "load_rerank_config", "validate_rerank_config"]
