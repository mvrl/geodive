"""Verify shipped descent and rerank recipes form a closed artifact graph."""

import json
from pathlib import Path

from geodive.config import load_mapping
from run.descent import main as descent_main

ROOT = Path(__file__).parents[2]
CONFIG_ROOT = ROOT / "run/configs"


def _configs(prefixes: tuple[str, ...]) -> list[tuple[Path, dict]]:
    return [
        (path, load_mapping(path))
        for path in sorted(CONFIG_ROOT.glob("*.yaml"))
        if path.name.startswith(prefixes)
    ]


def _descent_configs() -> list[tuple[Path, dict]]:
    return _configs(("descent_", "text_descent_"))


def _rerank_configs() -> list[tuple[Path, dict]]:
    return _configs(("rerank_", "text_rerank_"))


def _cache_configs() -> list[tuple[Path, dict]]:
    return [
        (path, load_mapping(path))
        for path in sorted(CONFIG_ROOT.glob("*.yaml"))
        if path.name.startswith(("cache_", "text_cache_"))
        or path.name == "text_subset_s74.yaml"
    ]


def _output_stem(config: dict) -> str:
    output = config["output"]
    assert output.endswith(".json")
    return output.removesuffix(".json")


def test_rerank_record_sources_have_one_visited_descent_producer() -> None:
    record_modes = {
        _output_stem(config): config["record_mode"]
        for _, config in _descent_configs()
    }
    assert len(record_modes) == len(_descent_configs())
    for path, config in _rerank_configs():
        for key in ("records", "adaptive_records"):
            value = config.get(key, "")
            if not value:
                continue
            matches = [
                stem for stem, mode in record_modes.items()
                if mode == "visited_csr" and value == f"results:{stem}.records.npz"
            ]
            assert len(matches) == 1, f"{path.name}.{key}: {value}"


def test_descent_dependencies_have_one_shipped_producer() -> None:
    descents = _descent_configs()
    stems = [_output_stem(config) for _, config in descents]
    for path, config in descents:
        head_bundle = config.get("head_bundle", "")
        tau_source = config.get("tau_source", "")
        if head_bundle:
            matches = [stem for stem in stems if head_bundle == f"results:{stem}.heads.pt"]
            assert len(matches) == 1, f"{path.name}.head_bundle: {head_bundle}"
        if tau_source:
            matches = [stem for stem in stems if tau_source == f"results:{stem}.json"]
            assert len(matches) == 1, f"{path.name}.tau_source: {tau_source}"


def test_stage_caches_have_one_shipped_producer() -> None:
    cache_outputs = [config["output"] for _, config in _cache_configs()]
    assert len(cache_outputs) == len(set(cache_outputs))
    for path, config in [*_descent_configs(), *_rerank_configs()]:
        for key in ("cache", "patch_cache"):
            value = config.get(key, "")
            if not value:
                continue
            matches = [output for output in cache_outputs if value == f"results:{output}"]
            assert len(matches) == 1, f"{path.name}.{key}: {value}"


def test_descent_and_rerank_outputs_are_unique() -> None:
    configs = [*_descent_configs(), *_rerank_configs()]
    outputs = [config["output"] for _, config in configs]
    assert len(outputs) == len(set(outputs))


def test_visited_router_recipe_dry_run(capsys) -> None:
    path = CONFIG_ROOT / "descent_router_visited.yaml"
    assert descent_main(["--config", str(path), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["config"]["record_mode"] == "visited_csr"
