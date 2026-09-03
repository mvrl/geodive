"""Compare every shipped configuration with the frozen pre-shape resolution."""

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
_COMPARISON_OUTPUTS = {
    "configs/compare.yaml::adapter_overlap.paper": "adapter_overlap.paper.json",
    "configs/compare.yaml::baselines.paper": "baselines.paper.json",
    "configs/compare.yaml::cascade.paper": "cascade.paper.json",
    "configs/compare.yaml::mechanisms.admissibility": "mechanisms.admissibility.json",
    "configs/compare.yaml::otm.image_fullgrid": "otm.image_fullgrid.json",
    "configs/compare.yaml::otm.image_sizeaware_control": "otm.image_sizeaware_control.json",
    "configs/compare.yaml::rl_pointer.image_ninecell": "rl_pointer.image_ninecell.json",
    "configs/compare.yaml::sampled_target_bias.paper": "sampled_target_bias.paper.json",
    "configs/compare.yaml::synthetic_depth.paper": "synthetic_depth.paper.json",
    "configs/compare.yaml::systems.paper": "systems.paper.json",
    "configs/compare.yaml::tdm.paper": "tdm.paper.json",
    "configs/compare.yaml::vas.paper_fullgrid": "vas.paper_fullgrid.json",
    "configs/compare.yaml::zoomeye.llava_caption_first_tiles4": "zoomeye.llava_caption_first_tiles4.json",
    "configs/compare.yaml::zoomeye.qwen3_caption_first_tiles4": "zoomeye.qwen3_caption_first_tiles4.json",
}
_NO_BOOTSTRAP = {
    "configs/compare.yaml::mechanisms.paper",
    "configs/compare.yaml::otm.image_fullgrid",
    "configs/compare.yaml::otm.image_sizeaware_control",
    "configs/compare.yaml::otm.text_s74",
    "configs/compare.yaml::vas.paper_fullgrid",
    "configs/compare_text.yaml::otm.text_s74",
}
_FIXED_POINTER_BUDGETS = {
    "configs/compare.yaml::rl_pointer.image_ninecell",
    "configs/compare.yaml::rl_pointer.text_s74",
    "configs/compare_text.yaml::rl_pointer.text_s74",
}


def _loader(path: Path):
    name = path.name
    if path.parent.name == "train":
        return load_export_config if name == "export.yaml" else load_train_config
    if path.parent.parent.name == "paper":
        return {
            "figures.yaml": load_figure_config,
            "qualitative.yaml": load_qualitative_config,
            "verify.yaml": load_verify_config,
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


def _comparison_shape(expected: dict, old_name: str) -> None:
    output = _COMPARISON_OUTPUTS.get(old_name)
    if output is not None:
        expected["output"] = str(Path("/tmp/geodive-data/results/compare") / output)
    if old_name in _NO_BOOTSTRAP:
        expected["parameters"].pop("n_boot")
    if old_name in _FIXED_POINTER_BUDGETS:
        expected["parameters"].pop("budget_pcts")


def _new_shape(value: dict, old_name: str) -> dict:
    expected = json.loads(json.dumps(value))
    run = expected.pop("run")
    expected.pop("schema_version")
    expected.pop("stage")
    expected.pop("paths")
    expected.update({
        "run_id": run["id"], "run_seed": run["seed"],
        "device": run["device"], "workers": run["workers"],
    })
    _comparison_shape(expected, old_name)
    if old_name == "configs/verify.yaml::default":
        expected["report_config"] = "paper/configs/tables.yaml"
        expected["references"]["source_root"] = "geodive"
        expected["references"]["artifact_root"] = "/tmp/geodive-data/results/paper/artifacts"
        expected["references"]["static_manifest"] = (
            "/tmp/geodive-data/results/paper/artifacts/static_manifest.json"
        )
    if old_name == "configs/report.yaml::default":
        inputs = expected["bundle_inputs"]
        inputs["mechanisms_levelsync"] = inputs.pop("mechanisms")
        expected["bundle_inputs"] = {
            key: value.replace("results_pull/unified/", "results_pull/unified_2026-08-28/")
            for key, value in inputs.items()
        }
        expected["output"] = "/tmp/geodive-data/results/paper/artifacts"
    if old_name == "configs/figures.yaml::default":
        expected["input_manifest"] = "/tmp/geodive-data/results/paper/artifacts/manifest.json"
        expected["inputs"]["corpus_dense"] = (
            "paper/assets/data/costcurve__dense20k_forest_nodes.csv"
        )
        expected["inputs"]["corpus_git"] = "paper/assets/data/git10m_lazy__w0_nodes.csv"
        expected["inputs"]["money_manifest"] = (
            "/tmp/geodive-data/results/paper/artifacts/inputs/s_f4_money_traversal.json"
        )
        expected["inputs"]["reference_root"] = (
            "/tmp/geodive-data/results/paper/artifacts/reference_figures"
        )
        expected["static_manifest"] = (
            "/tmp/geodive-data/results/paper/artifacts/static_manifest.json"
        )
        expected["static_root"] = "paper/assets/static"
    if old_name == "configs/qualitative.yaml::default":
        expected["inputs"]["cases"] = (
            "/tmp/geodive-data/results/paper/artifacts/inputs/m_f4_qualitative.json"
        )
    if old_name == "configs/compare.yaml::mechanisms.paper":
        expected["parameters"]["levelsync_topk"] = 512
    if old_name.startswith(("configs/rerank.yaml::", "configs/rerank_text.yaml::")):
        expected["visited_batch"] = 32
    return expected


def test_shipped_configs_match_frozen_resolutions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", "/tmp/geodive-data")
    monkeypatch.setenv("GEODIVE_CKPT_ROOT", "/tmp/geodive-data/checkpoints")
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", "/tmp/geodive-data/results")
    frozen = json.loads((ROOT / "tests/fixtures/resolved_configs.json").read_text())
    migration = json.loads((ROOT / "tests/fixtures/config_migration.json").read_text())
    assert len(migration["mapping"]) == 64
    assert len(migration["retired"]) == 2
    for old_name, relative in migration["mapping"].items():
        path = ROOT / relative
        actual = config_to_dict(_loader(path)(path))
        assert actual == _new_shape(frozen[old_name], old_name), old_name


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
