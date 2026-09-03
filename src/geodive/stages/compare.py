"""Dispatch the compare stage."""

from __future__ import annotations

import argparse
from pathlib import Path

from geodive.bounds.bundle import write_head_bundle
from geodive.comparisons import get_arm_spec
from geodive.config import CompareConfig
from geodive.io import artifact_sibling, atomic_write
from geodive.records import write_canonical_records
from geodive.reports.numbers_gate import comparison_source_map
from geodive.stages import validate_or_raise


def _artifact_path(output: Path, name: str, kind: str) -> Path:
    suffix = {"npz": ".npz", "torch": ".pt", "head_records": ".pt"}[kind]
    return artifact_sibling(output, f".{name}{suffix}")


def _write_artifacts(config: CompareConfig, result, output: Path, mode: str) -> dict[str, str]:
    paths = {}
    for name, (kind, payload) in result.artifacts.items():
        path = _artifact_path(output, name, kind)
        if kind == "head_records":
            write_head_bundle(
                path, payload["records"], cache_identity=payload["cache_identity"],
                config_identity={"preset": config.preset}, mode=mode,
            )
        else:
            atomic_write(path, payload, kind=kind, mode=mode)
        paths[name] = str(path)
    return paths


def execute(config: CompareConfig, mode: str) -> None:
    """Run one fixed comparison preset and atomically write its artifacts."""
    spec = get_arm_spec(config.preset)
    result = spec.evaluate(spec.prepare(config))
    output = Path(config.output)
    records_path = artifact_sibling(output, ".records.npz")
    write_canonical_records(records_path, result.records, mode=mode)
    artifacts = _write_artifacts(config, result, output, mode)
    summary = {**result.summary, "run_id": config.run.id, "records": str(records_path),
               "artifacts": artifacts, "arm_spec": {"name": spec.name,
               "seed_label": spec.seed_label, "cost_policy": spec.cost_policy},
               "source_map": comparison_source_map(config.preset)}
    atomic_write(output, summary, kind="json", mode=mode)


def run(args: argparse.Namespace) -> int:
    """Validate configuration and execute one comparison preset."""
    return validate_or_raise("compare", args, execute)
