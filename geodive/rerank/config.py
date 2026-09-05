"""Typed recipes for reranking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from geodive.config import ConfigError, ScriptConfig, load_typed_config, validate_positive_integer

RERANK_DEFAULTS = {
    "adaptive_arms": [],
    "shortlist": 200,
    "k_values": [1, 5, 10],
    "n_boot": 1000,
    "bootstrap_seed": 0,
    "gallery_batch": 256,
    "visited_batch": 32,
    "candidate_batch": 64,
}


@dataclass(frozen=True, kw_only=True)
class RerankConfig(ScriptConfig):
    """Configure plain or MaxSim reranking."""

    preset: str
    candidate_universes: tuple[str, ...]
    arms: tuple[str, ...]
    adaptive_arms: tuple[str, ...]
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


def validate_rerank_config(config: Any) -> None:
    """Validate candidate universes, sources, and compute widths."""
    allowed = {"cosine_shortlist", "full_gallery"}
    unknown = sorted(set(config.candidate_universes).difference(allowed))
    has_records = bool(config.records or config.adaptive_records)
    if unknown:
        raise ConfigError(f"candidate_universes: expected registered names, got {unknown}")
    if not config.candidate_universes and not has_records:
        raise ConfigError("candidate_universes: expected registered names or record sources, got empty")
    if len(set(config.candidate_universes)) != len(config.candidate_universes):
        raise ConfigError(f"candidate_universes: expected unique names, got {config.candidate_universes}")
    if config.candidate_universes and not config.patch_cache:
        raise ConfigError("patch_cache: expected cache for MaxSim universes, got empty")
    for field, source in (("arms", config.records), ("adaptive_arms", config.adaptive_records)):
        names = getattr(config, field)
        if source and not names:
            raise ConfigError(f"{field}: expected names for visited replay, got empty")
        if len(set(names)) != len(names) or any(not name.strip() for name in names):
            raise ConfigError(f"{field}: expected unique non-empty names, got {names}")
    if config.records and not config.budget_pcts:
        raise ConfigError("budget_pcts: expected values for fixed replay, got empty")
    allowed_residency = {"device", "streaming"}
    if config.gallery_residency not in allowed_residency:
        raise ConfigError(
            f"gallery_residency: expected one of {sorted(allowed_residency)}, got {config.gallery_residency!r}"
        )
    for field in ("shortlist", "n_boot", "query_batch", "gallery_batch", "visited_batch", "candidate_batch"):
        validate_positive_integer(field, getattr(config, field))
    for index, value in enumerate(config.k_values):
        validate_positive_integer(f"k_values[{index}]", value)
    if config.bootstrap_seed < 0:
        raise ConfigError(f"bootstrap_seed: expected non-negative integer, got {config.bootstrap_seed}")


def load_rerank_config(path: str | Path) -> RerankConfig:
    """Load and validate one reranking experiment."""
    config = load_typed_config(path, RerankConfig, defaults=RERANK_DEFAULTS)
    validate_rerank_config(config)
    return config


__all__ = ["RerankConfig", "load_rerank_config", "validate_rerank_config"]
