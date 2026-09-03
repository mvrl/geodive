"""Define and load typed reranking configurations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from geodive.config import ConfigError, ScriptConfig, load_typed_config

RERANK_DEFAULTS = {
    "shortlist": 200,
    "k_values": [1, 5, 10],
    "n_boot": 1000,
    "query_batch": 4,
    "gallery_batch": 256,
    "visited_batch": 32,
    "candidate_batch": 64,
    "allow_tf32": False,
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
    query_batch: int
    gallery_batch: int
    visited_batch: int
    candidate_batch: int
    allow_tf32: bool
    reference_root: str


def validate_rerank_config(config: Any) -> None:
    """Validate candidate universes, sources, and compute widths."""
    allowed = {"visited", "cosine_top_200", "full_gallery"}
    unknown = sorted(set(config.candidate_universes).difference(allowed))
    if not config.candidate_universes or unknown:
        raise ConfigError(f"candidate_universes: expected registered names, got {unknown or 'empty'}")
    if len(set(config.candidate_universes)) != len(config.candidate_universes):
        raise ConfigError(f"candidate_universes: expected unique names, got {config.candidate_universes}")
    visited = "visited" in config.candidate_universes
    has_records = bool(config.records or config.adaptive_records)
    if visited and not has_records:
        raise ConfigError("records: expected fixed or adaptive visited source, got neither")
    if has_records and not visited:
        raise ConfigError("candidate_universes: expected visited for record sources, got missing")
    if any(value != "visited" for value in config.candidate_universes) and not config.patch_cache:
        raise ConfigError("patch_cache: expected cache for MaxSim universes, got empty")
    if has_records and not config.arms:
        raise ConfigError("arms: expected names for visited replay, got empty")
    if config.records and not config.budget_pcts:
        raise ConfigError("budget_pcts: expected values for fixed replay, got empty")
    widths = (config.shortlist, config.n_boot, config.query_batch,
              config.gallery_batch, config.visited_batch, config.candidate_batch,
              *config.k_values)
    if any(value <= 0 for value in widths):
        raise ConfigError(f"compute widths: expected positive values, got {widths}")


def load_rerank_config(path: str | Path) -> RerankConfig:
    """Load and validate one reranking experiment."""
    config = load_typed_config(path, RerankConfig, defaults=RERANK_DEFAULTS)
    validate_rerank_config(config)
    return config


__all__ = ["RerankConfig", "load_rerank_config", "validate_rerank_config"]
