"""Test that the ZoomEye launcher agrees with its Python and YAML identities."""

from pathlib import Path
import re

from geodive.comparisons.config import ZOOMEYE_ENGINES


ROOT = Path(__file__).parents[2]
LAUNCHER = ROOT / "launch/zoomeye.sbatch"
RECIPES = (
    ROOT / "run/configs/compare_zoomeye_llava.yaml",
    ROOT / "run/configs/compare_zoomeye_qwen3.yaml",
)


def test_launcher_pins_every_registered_model_revision() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    for model, revision in ZOOMEYE_ENGINES.items():
        assert f"model={model}" in text
        assert f"revision={revision}" in text


def test_launcher_names_both_existing_recipes() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    for recipe in RECIPES:
        assert recipe.is_file()
        assert recipe.relative_to(ROOT).as_posix() in text


def test_launcher_port_matches_both_recipe_endpoints() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    ports = re.findall(r"--port\s+(\d+)", text)
    assert ports == ["8000"]
    for recipe in RECIPES:
        endpoint = re.search(
            r"^\s*endpoint:\s*http://[^:]+:(\d+)\s*$",
            recipe.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
        assert endpoint is not None
        assert endpoint.group(1) == ports[0]


def test_submit_and_launcher_accept_the_same_engine_keys() -> None:
    launcher = LAUNCHER.read_text(encoding="utf-8")
    submit = (ROOT / "launch/submit.sh").read_text(encoding="utf-8")
    launcher_keys = set(re.findall(r"^  ([a-z0-9_]+)\)$", launcher, flags=re.MULTILINE))
    submit_line = next(line for line in submit.splitlines() if "ZOOMEYE_ENGINE" in line and "==" in line)
    submit_keys = set(re.findall(r'== "([a-z0-9_]+)"', submit_line))
    assert submit_keys == {"llava", "qwen3"}
    assert launcher_keys == submit_keys
