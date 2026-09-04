"""Export qualitative traversal cases."""

from __future__ import annotations

from pathlib import Path

from geodive.io import roots
from geodive.qualitative.export_cases import export_case_pack
from geodive.qualitative.config import QualitativeConfig

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _result_path(config: QualitativeConfig, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else roots().results / path


def execute(config, mode: str) -> None:
    """Export GeoDIVE qualitative cases from the configured manifest."""
    if not isinstance(config, QualitativeConfig):
        raise TypeError(f"config: expected QualitativeConfig, got {type(config).__name__}")
    case_manifest = Path(config.inputs.cases)
    if not case_manifest.is_absolute():
        case_manifest = REPOSITORY_ROOT / case_manifest
    export_case_pack(
        case_manifest,
        _result_path(config, config.inputs.winners),
        _result_path(config, config.inputs.elite),
        tuple(_result_path(config, value) for value in config.inputs.tiles),
        Path(config.output),
        case_ids=config.case_ids,
        mode=mode,
    )
