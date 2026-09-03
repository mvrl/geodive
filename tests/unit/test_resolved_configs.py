"""Compare every shipped configuration with its frozen resolved value."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from geodive.cache_config import CacheConfig, load_cache_config
from geodive.compare_config import load_compare_config
from geodive.config import config_to_dict
from geodive.descent_config import load_descent_config
from geodive.figure_config import load_figure_config
from geodive.fit_config import load_fit_config
from geodive.io import artifact_sibling
from geodive.qualitative_config import load_qualitative_config
from geodive.report_config import ReportConfig, load_report_config, load_verify_config
from geodive.rerank_config import load_rerank_config
from geodive.reports.aggregates import source_paths
from geodive.text_config import TextCacheConfig, TextSubsetConfig
from geodive.train_config import load_export_config, load_train_config

ROOT = Path(__file__).parents[2]
SHIPPED_CONFIGS = sorted([
    *(ROOT / "eval/configs").glob("*.yaml"),
    *(ROOT / "train").glob("*.yaml"),
    *(ROOT / "paper/configs").glob("*.yaml"),
])


def _loader(path: Path):
    name = path.name
    if path.parent.name == "train":
        return load_export_config if name == "export.yaml" else load_train_config
    if path.parent.parent.name == "paper":
        return {
            "figures.yaml": load_figure_config,
            "qualitative.yaml": load_qualitative_config,
            "verify.yaml": load_verify_config,
            "verify_camera_ready.yaml": load_verify_config,
        }.get(name, load_report_config)
    if name.startswith(("descent_", "text_descent_")):
        return load_descent_config
    if name.startswith(("rerank_", "text_rerank_")):
        return load_rerank_config
    if name.startswith(("compare_", "text_compare_")):
        return load_compare_config
    if name.startswith("fit_"):
        return load_fit_config
    return load_cache_config


def test_shipped_configs_match_frozen_resolutions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", "fixture-data")
    monkeypatch.setenv("GEODIVE_CKPT_ROOT", "fixture-data/checkpoints")
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", "fixture-data/results")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    frozen = json.loads((ROOT / "tests/fixtures/resolved_configs.json").read_text())
    relative_paths = [str(path.relative_to(ROOT)) for path in SHIPPED_CONFIGS]
    assert sorted(frozen) == relative_paths
    actual = {
        relative: config_to_dict(_loader(ROOT / relative)(ROOT / relative))
        for relative in relative_paths
    }
    assert actual == frozen


def test_comparison_outputs_are_unique(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", "fixture-data")
    configs = [
        load_compare_config(path) for path in SHIPPED_CONFIGS
        if path.name.startswith(("compare_", "text_compare_"))
    ]
    outputs = [config.output for config in configs]
    assert len(outputs) == len(set(outputs))


def test_primary_cache_workers_are_nested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", "fixture-data")
    for name in ("cache_image.yaml", "cache_patches.yaml"):
        config = load_cache_config(ROOT / "eval/configs" / name)
        assert "workers" not in config_to_dict(config)
        assert config.batch.workers == 8


def _named_strings(value: Any) -> Iterator[tuple[tuple[str, ...], str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            for names, path in _named_strings(item):
                yield (str(key), *names), path
    elif isinstance(value, list):
        for item in value:
            yield from _named_strings(item)
    elif isinstance(value, str) and value:
        yield (), value


def _configured_artifacts(config: Any) -> list[tuple[str, Path]]:
    values = config_to_dict(config)
    report_paths = source_paths(config) if isinstance(config, ReportConfig) else {}
    artifacts = []
    for names, value in _named_strings(values):
        key = names[-1]
        path = report_paths[key] if names[:1] == ("bundle_inputs",) else Path(value)
        if key in {"cache", "source_cache"}:
            artifacts.append(("bound", path))
        elif key == "patch_cache":
            artifacts.append(("patch", path))
        elif key.endswith("records") or key.endswith("head_bundle"):
            artifacts.append(("file", path))
        elif key == "bound_cache":
            artifacts.append(("file", path))
    if isinstance(config, (CacheConfig, TextCacheConfig, TextSubsetConfig)):
        kind = "patch" if getattr(config, "mode", "") == "patch" else "bound"
        artifacts.append((kind, Path(config.output)))
    return artifacts


def _contract_paths(kind: str, stem: Path) -> tuple[Path, ...]:
    suffixes = {
        "bound": (".npz", ".json"),
        "patch": (".gallery.npy", ".query.npy", ".patch.json"),
        "file": (),
    }[kind]
    return (stem,) if kind == "file" else tuple(Path(f"{stem}{suffix}") for suffix in suffixes)


def _loader_paths(kind: str, stem: Path) -> tuple[Path, ...]:
    suffixes = {
        "bound": (".npz", ".json"),
        "patch": (".gallery.npy", ".query.npy", ".patch.json"),
        "file": (),
    }[kind]
    return (stem,) if kind == "file" else tuple(artifact_sibling(stem, suffix) for suffix in suffixes)


def test_shipped_cache_like_paths_match_loader_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "data"
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(data))
    monkeypatch.setenv("GEODIVE_CKPT_ROOT", str(data / "checkpoints"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(data / "results"))
    for config_path in SHIPPED_CONFIGS:
        config = _loader(config_path)(config_path)
        for kind, stem in _configured_artifacts(config):
            expected = _contract_paths(kind, stem)
            for path in expected:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            actual = _loader_paths(kind, stem)
            assert actual == expected, config_path.relative_to(ROOT)
            assert all(path.is_file() for path in actual), config_path.relative_to(ROOT)
