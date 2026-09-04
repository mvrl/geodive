"""Run configured comparison experiments and write their artifacts."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

from geodive.bounds.bundle import write_head_bundle
from geodive.comparisons import get_comparison_spec
from geodive.comparisons.config import CompareConfig
from geodive.io import artifact_sibling, atomic_write, check_output_paths, preflight_torch_artifact
from geodive.records import write_canonical_records


def _artifact_path(output: Path, name: str, kind: str) -> Path:
    suffix = {"npz": ".npz", "torch": ".pt", "head_records": ".pt", "text": ".jsonl"}[kind]
    return artifact_sibling(output, f".{name}{suffix}")


def _arm_spec(spec) -> dict[str, str]:
    """Serialize randomness_source under the seed_label key."""
    return {
        "name": spec.name,
        "seed_label": spec.randomness_source,
        "cost_policy": spec.cost_policy,
    }


def _comparison_source_map(preset: str) -> list[dict[str, str]] | None:
    if find_spec("geodive.publication") is None:
        return None
    from geodive.publication.references import comparison_source_map

    return comparison_source_map(preset)


def _write_artifacts(config: CompareConfig, result, output: Path, mode: str) -> dict[str, str]:
    paths = {}
    for name, (kind, payload) in result.artifacts.items():
        path = _artifact_path(output, name, kind)
        if kind == "head_records":
            write_head_bundle(
                path,
                payload["records"],
                cache_identity=payload["cache_identity"],
                config_identity={"preset": config.preset},
                mode=mode,
            )
        else:
            atomic_write(path, payload, kind=kind, mode=mode)
        paths[name] = str(path)
    return paths


def execute(config: CompareConfig, mode: str) -> None:
    """Run one fixed comparison preset and atomically write its artifacts."""
    output = Path(config.output)
    siblings = (
        ".records.npz",
        ".heads.pt",
        ".bound_mats.npz",
        ".checkpoint.pt",
        ".queries.npz",
        ".trace.npz",
        ".manifest.jsonl",
    )
    check_output_paths((output, *(artifact_sibling(output, suffix) for suffix in siblings)), mode)
    spec = get_comparison_spec(config.preset)
    if config.preset.startswith("rl_pointer."):
        preflight_torch_artifact()
    result = spec.evaluate(spec.prepare(config))
    records_path = artifact_sibling(output, ".records.npz")
    write_canonical_records(records_path, result.records, mode=mode)
    artifacts = _write_artifacts(config, result, output, mode)
    summary = {
        **result.summary,
        "run_id": config.run_id,
        "records": str(records_path),
        "artifacts": artifacts,
        "arm_spec": _arm_spec(spec),
    }
    source_map = _comparison_source_map(config.preset)
    if source_map is not None:
        summary["source_map"] = source_map
    atomic_write(output, summary, kind="json", mode=mode)
