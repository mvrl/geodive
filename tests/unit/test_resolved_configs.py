"""Compare every shipped configuration with the frozen pre-shape resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from geodive.cache_config import load_cache_config
from geodive.compare_config import load_compare_config
from geodive.config import config_to_dict
from geodive.descent_config import load_descent_config
from geodive.figure_config import load_figure_config
from geodive.fit_config import load_fit_config
from geodive.qualitative_config import load_qualitative_config
from geodive.report_config import load_report_config, load_verify_config
from geodive.rerank_config import load_rerank_config
from geodive.train_config import load_export_config, load_train_config

ROOT = Path(__file__).parents[2]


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
    if old_name == "configs/verify.yaml::default":
        expected["report_config"] = "paper/configs/tables.yaml"
        expected["references"]["source_root"] = "geodive"
    if old_name == "configs/report.yaml::default":
        inputs = expected["bundle_inputs"]
        inputs["mechanisms_levelsync"] = inputs.pop("mechanisms")
    if old_name == "configs/compare.yaml::mechanisms.paper":
        expected["parameters"]["levelsync_topk"] = 512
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
