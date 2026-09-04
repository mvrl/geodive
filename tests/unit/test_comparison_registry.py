"""Test that every comparison preset is registered once for validation and for dispatch."""

from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import yaml

from geodive.comparisons import COMPARISON_SPECS
from geodive.comparisons.registry import COMPARISON_PRESETS, dry_run_details


PRESET_NAMES = {
    "adapter_overlap.paper",
    "baselines.paper",
    "cascade.paper",
    "mechanisms.admissibility",
    "mechanisms.paper",
    "otm.image_fullgrid",
    "otm.image_sizeaware_control",
    "otm.text_s74",
    "rl_pointer.image_ninecell",
    "rl_pointer.text_s74",
    "sampled_target_bias.paper",
    "synthetic_depth.paper",
    "systems.paper",
    "tdm.paper",
    "vas.paper_fullgrid",
    "zoomeye.manifest",
    "zoomeye.llava_caption_first_tiles4",
    "zoomeye.qwen3_caption_first_tiles4",
}

TIMED_NAMES = {
    "otm.image_fullgrid",
    "otm.image_sizeaware_control",
    "otm.text_s74",
    "vas.paper_fullgrid",
}

RL_POINTER_DETAILS = {
    "tie_targets": {
        "source": "measured_train_exact_vstar_tie_prevalence",
        "threshold": 0.001,
        "below_or_equal_threshold": "canonical_smaller_node_index",
        "above_threshold": "uniform_over_exact_argmax_set",
    }
}


def test_config_and_dispatch_register_the_same_presets() -> None:
    assert set(COMPARISON_SPECS) == PRESET_NAMES
    assert set(COMPARISON_PRESETS) == PRESET_NAMES


def test_timed_preset_names_are_frozen() -> None:
    assert {name for name, metadata in COMPARISON_PRESETS.items() if metadata.timed} == TIMED_NAMES


def test_dry_run_details_are_frozen() -> None:
    for preset in PRESET_NAMES:
        expected = RL_POINTER_DETAILS if preset.startswith("rl_pointer.") else {}
        assert (
            dry_run_details(SimpleNamespace(preset=preset, parameters={"tie_prevalence_threshold": 0.001})) == expected
        )


@pytest.mark.parametrize("recipe_name", ["compare_rl.yaml", "text_compare_rl_s74.yaml"])
def test_pointer_recipe_resolves_explicit_and_omitted_defaults(tmp_path, recipe_name) -> None:
    from geodive.comparisons.config import load_compare_config
    from geodive.comparisons.rl_pointer.recipe import recipe_defaults
    from geodive.config import config_to_dict

    recipe = Path("run/configs") / recipe_name
    explicit = config_to_dict(load_compare_config(recipe))
    raw = yaml.safe_load(recipe.read_text())
    for key, value in recipe_defaults().items():
        assert raw["parameters"].pop(key) == (list(value) if isinstance(value, tuple) else value)
    omitted = tmp_path / recipe_name
    omitted.write_text(yaml.safe_dump(raw))
    assert config_to_dict(load_compare_config(omitted)) == explicit


@pytest.mark.parametrize("recipe_name", ["compare_rl.yaml", "text_compare_rl_s74.yaml"])
def test_pointer_dry_run_uses_resolved_tie_threshold(tmp_path, capsys, recipe_name) -> None:
    import json
    from run.compare import main

    raw = yaml.safe_load((Path("run/configs") / recipe_name).read_text())
    raw["parameters"]["tie_prevalence_threshold"] = 0.25
    recipe = tmp_path / recipe_name
    recipe.write_text(yaml.safe_dump(raw))
    assert main(["--config", str(recipe), "--dry-run"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["config"]["parameters"]["tie_prevalence_threshold"] == 0.25
    assert output["resolved_protocol"]["tie_targets"]["threshold"] == 0.25


def test_bootstrap_recipes_resolve_explicit_and_default_seeds(tmp_path) -> None:
    from geodive.comparisons.config import load_compare_config

    recipes = (
        Path("run/configs/compare_adapter_overlap.yaml"),
        Path("run/configs/compare_tdm.yaml"),
    )
    for recipe in recipes:
        assert load_compare_config(recipe).parameters["bootstrap_seed"] == 0
        raw = recipe.read_text(encoding="utf-8")
        without_seed = raw.replace("  bootstrap_seed: 0\n", "")
        assert without_seed != raw
        omitted = tmp_path / recipe.name
        omitted.write_text(without_seed, encoding="utf-8")
        assert load_compare_config(omitted).parameters["bootstrap_seed"] == 0


def test_other_comparison_recipes_have_no_bootstrap_seed() -> None:
    from geodive.comparisons.config import load_compare_config

    recipes = sorted(Path("run/configs").glob("compare_*.yaml"))
    recipes.extend(
        [
            Path("run/configs/text_compare_otm_s74.yaml"),
            Path("run/configs/text_compare_rl_s74.yaml"),
        ]
    )
    bootstrap = {"compare_adapter_overlap.yaml", "compare_tdm.yaml"}
    assert len(recipes) == 18
    for recipe in recipes:
        present = "bootstrap_seed" in load_compare_config(recipe).parameters
        assert present == (recipe.name in bootstrap)


def test_absent_preset_package_rejects_presets_at_config_load() -> None:
    code = textwrap.dedent("""
        from dataclasses import replace
        from importlib.util import find_spec
        from unittest.mock import patch
        import sys

        def available(name, package=None):
            if name == "geodive.comparisons.studies":
                return None
            return find_spec(name, package)

        with patch("importlib.util.find_spec", available):
            from geodive.comparisons import COMPARISON_SPECS, get_comparison_spec
            from geodive.comparisons.config import load_compare_config, validate_compare_config
            from geodive.comparisons.registry import COMPARISON_PRESETS
            from geodive.config import ConfigError

            assert set(COMPARISON_PRESETS) == set(COMPARISON_SPECS)
            for name in ("systems", "adapter_overlap", "synthetic_depth"):
                preset = f"{name}.paper"
                assert preset not in COMPARISON_PRESETS
                try:
                    load_compare_config(f"run/configs/compare_{name}.yaml")
                except ConfigError as exc:
                    assert str(exc) == f"preset: expected registered preset, got {preset}"
                else:
                    raise AssertionError(f"accepted unregistered preset {preset}")
                try:
                    get_comparison_spec(preset)
                except ValueError as exc:
                    assert preset in str(exc)
                else:
                    raise AssertionError(f"dispatched unregistered preset {preset}")

            baseline = load_compare_config("run/configs/compare_baselines.yaml")
            parameters = dict(baseline.parameters)
            del parameters["cache"]
            for broken, field in ((replace(baseline, parameters=parameters), "parameters"),
                                  (replace(baseline, timed=True), "timed")):
                try:
                    validate_compare_config(broken)
                except ConfigError as exc:
                    assert str(exc).startswith(f"{field}: expected")
                else:
                    raise AssertionError(f"accepted invalid {field}")
            assert not any(name.startswith("geodive.comparisons.studies") for name in sys.modules)
    """)
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
