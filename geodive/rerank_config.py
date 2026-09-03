"""Resolve and validate named reranking presets."""

from __future__ import annotations

from typing import Any


def _error(message: str) -> ValueError:
    from geodive.config import ConfigError

    return ConfigError(message)


def resolve_rerank_preset(raw: dict[str, Any]) -> dict[str, Any]:
    """Replace the reranking preset catalog with its selected block."""
    if raw.get("stage") != "rerank" or "presets" not in raw:
        return raw
    presets, selected = raw.get("presets"), raw.get("preset")
    if not isinstance(presets, dict):
        raise _error(f"presets: expected mapping, got {type(presets).__name__}")
    if selected not in presets:
        raise _error(f"preset: expected one of {sorted(presets)}, got {selected}")
    block = presets[selected]
    if not isinstance(block, dict):
        raise _error(f"presets.{selected}: expected mapping, got {type(block).__name__}")
    result = {key: value for key, value in raw.items() if key != "presets"}
    overlap = sorted(set(result).intersection(block))
    if overlap:
        raise _error(f"presets.{selected}: expected unique resolved keys, got {overlap}")
    result.update(block)
    return result


def validate_rerank_config(config: Any) -> None:
    """Validate candidate universes, sources, and compute widths."""
    allowed = {"visited", "cosine_top_200", "full_gallery"}
    unknown = sorted(set(config.candidate_universes).difference(allowed))
    if not config.candidate_universes or unknown:
        raise _error(f"candidate_universes: expected registered names, got {unknown or 'empty'}")
    if len(set(config.candidate_universes)) != len(config.candidate_universes):
        raise _error(f"candidate_universes: expected unique names, got {config.candidate_universes}")
    if "visited" in config.candidate_universes and not (config.records or config.adaptive_records):
        raise _error("records: expected fixed or adaptive visited source, got neither")
    if any(value != "visited" for value in config.candidate_universes) and not config.patch_cache:
        raise _error("patch_cache: expected cache for MaxSim universes, got empty")
    if config.records and (not config.arms or not config.budget_pcts):
        raise _error("fixed replay: expected arms and budgets, got empty values")
    widths = (config.shortlist, config.n_boot, config.query_batch,
              config.gallery_batch, config.candidate_batch, *config.k_values)
    if any(value <= 0 for value in widths):
        raise _error(f"compute widths: expected positive values, got {widths}")


__all__ = ["resolve_rerank_preset", "validate_rerank_config"]
