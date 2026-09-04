"""Test comparison randomness sources and configured seed fields."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from geodive.comparisons import COMPARISON_SPECS, get_comparison_spec
from geodive.comparisons import runner
from run.compare import main as compare_main


RANDOMNESS_SOURCES = {
    "adapter_overlap.paper": "bootstrap_seed",
    "baselines.paper": "subsample_draw",
    "cascade.paper": "fold_seed",
    "mechanisms.admissibility": "fit_seed",
    "mechanisms.paper": "fit_seed",
    "otm.image_fullgrid": "fit_seed",
    "otm.image_sizeaware_control": "fit_seed",
    "otm.text_s74": "fit_seed",
    "rl_pointer.image_ninecell": "cell_stream",
    "rl_pointer.text_s74": "cell_stream",
    "sampled_target_bias.paper": "sampling_seed",
    "synthetic_depth.paper": "forest_seed",
    "systems.paper": "runtime_repeat",
    "tdm.paper": "fit_seed",
    "vas.paper_fullgrid": "fit_seed",
    "zoomeye.manifest": "selection_seed",
    "zoomeye.llava_caption_first_tiles4": "manifest",
    "zoomeye.qwen3_caption_first_tiles4": "manifest",
}


def test_comparison_randomness_sources() -> None:
    assert {name: spec.randomness_source for name, spec in COMPARISON_SPECS.items()} == RANDOMNESS_SOURCES


def test_arm_spec_keeps_the_serialized_seed_label() -> None:
    assert runner._arm_spec(get_comparison_spec("adapter_overlap.paper")) == {
        "name": "adapter_overlap.paper",
        "seed_label": "bootstrap_seed",
        "cost_policy": "matched_records",
    }


def test_compare_dry_run_reports_configured_seeds(tmp_path, capsys) -> None:
    recipe = Path("run/configs/compare_tdm.yaml")
    configured = yaml.safe_load(recipe.read_text())
    configured["run_seed"] = 7
    configured["parameters"].update(seeds=[13], bootstrap_seed=11)
    path = tmp_path / recipe.name
    path.write_text(yaml.safe_dump(configured))
    assert compare_main(["--config", str(path), "--dry-run"]) == 0
    resolved = json.loads(capsys.readouterr().out)["config"]
    assert resolved["run_seed"] == 7
    assert resolved["parameters"]["seeds"] == [13]
    assert resolved["parameters"]["bootstrap_seed"] == 11


def test_comparison_runner_import_does_not_load_publication() -> None:
    code = "import sys; import geodive.comparisons.runner; assert 'geodive.publication' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("source_map_available", [False, True])
def test_comparison_writes_summary_with_optional_source_map(
    monkeypatch,
    tmp_path,
    source_map_available,
) -> None:
    from geodive.comparisons.config import load_compare_config
    from geodive.records import read_canonical_records

    config = load_compare_config("run/configs/compare_synthetic_depth.yaml")
    config = replace(
        config,
        output=str(tmp_path / "comparison.json"),
        parameters={
            **config.parameters,
            "dim": 8,
            "n_trees": 2,
            "depths": [2],
            "n_queries": 5,
            "seeds": [0],
            "budget_pcts": [50.0],
        },
    )
    expected_map = runner._comparison_source_map(config.preset)
    if not source_map_available:
        monkeypatch.setattr(runner, "find_spec", lambda name: None)
        assert runner._comparison_source_map(config.preset) is None
    runner.execute(config, "error")
    summary = json.loads(Path(config.output).read_text())
    assert summary["status"] == "ok"
    assert summary["arm_spec"] == {
        "name": "synthetic_depth.paper",
        "seed_label": "forest_seed",
        "cost_policy": "exact_cap",
    }
    assert len(read_canonical_records(summary["records"])) == 15
    if source_map_available:
        assert summary["source_map"] == expected_map
    else:
        assert "source_map" not in summary
