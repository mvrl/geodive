"""Test comparison randomness provenance and entry-point seed overrides."""

import json
from pathlib import Path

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
    "zoomeye.llava_caption_first_tiles4": "manifest",
    "zoomeye.qwen3_caption_first_tiles4": "manifest",
}


def test_comparison_randomness_sources_and_compatibility_aliases() -> None:
    for spec in COMPARISON_SPECS.values():
        assert spec.seed_label == spec.randomness_source
    assert {
        name: spec.randomness_source for name, spec in COMPARISON_SPECS.items()
    } == RANDOMNESS_SOURCES


def test_arm_spec_keeps_the_serialized_seed_label() -> None:
    assert runner._arm_spec(get_comparison_spec("adapter_overlap.paper")) == {
        "name": "adapter_overlap.paper",
        "seed_label": "bootstrap_seed",
        "cost_policy": "matched_records",
    }


def test_compare_seed_overrides_only_the_shared_header(capsys) -> None:
    recipe = Path("run/configs/compare_tdm.yaml")
    assert compare_main(["--config", str(recipe), "--dry-run", "--seed", "7"]) == 0
    overridden = json.loads(capsys.readouterr().out)
    assert overridden["config"]["run_seed"] == 7
    assert compare_main(["--config", str(recipe), "--dry-run"]) == 0
    default = json.loads(capsys.readouterr().out)
    assert default["config"]["run_seed"] == 0
