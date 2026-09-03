"""Dispatch the qualitative stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geodive.io import atomic_write
from geodive.qualitative.export_cases import export_case_pack
from geodive.qualitative.mine import mine_transition_cases
from geodive.qualitative_config import QualitativeConfig
from geodive.records import read_visited_records
from geodive.stages import validate_or_raise
from geodive.tree import tree_from_metadata

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _result_path(config: QualitativeConfig, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else config.paths.results_root / path


def _mine(config: QualitativeConfig, mode: str) -> None:
    metadata_path = _result_path(config, config.inputs.cache_metadata)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cache_metadata: expected readable JSON, got {metadata_path}") from exc
    with np.load(metadata_path.with_suffix(".npz"), allow_pickle=False) as archive:
        targets = np.asarray(archive["gt"])
    records = read_visited_records(_result_path(config, config.inputs.records))
    result = mine_transition_cases(
        records, tree_from_metadata(metadata), targets, arm=config.arm, seed=config.seed,
        caps=config.caps, limit=config.limit, min_tiles=config.min_tiles,
        min_pruned_size=config.min_pruned_size, case_ids=config.case_ids,
    )
    atomic_write(Path(config.output) / "selection.json", result, kind="json", mode=mode)


def _export(config: QualitativeConfig, mode: str) -> None:
    case_manifest = Path(config.inputs.cases)
    if not case_manifest.is_absolute():
        case_manifest = REPOSITORY_ROOT / case_manifest
    export_case_pack(
        case_manifest, _result_path(config, config.inputs.winners),
        _result_path(config, config.inputs.elite),
        tuple(_result_path(config, value) for value in config.inputs.tiles),
        Path(config.output), case_ids=config.case_ids, mode=mode,
    )


def execute(config, mode: str) -> None:
    """Mine or export qualitative cases from configured artifacts."""
    if not isinstance(config, QualitativeConfig):
        raise TypeError(f"config: expected QualitativeConfig, got {type(config).__name__}")
    if config.mode == "mine":
        _mine(config, mode)
    else:
        _export(config, mode)


def run(args: argparse.Namespace) -> int:
    """Validate configuration and execute qualitative processing."""
    return validate_or_raise("qualitative", args, execute)
