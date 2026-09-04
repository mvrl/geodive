"""Protect disabled-by-default rerank reference comparisons."""

from pathlib import Path
import subprocess
import sys

import yaml

from geodive.rerank.config import RERANK_DEFAULTS, load_rerank_config

ROOT = Path(__file__).parents[2]
RERANK_RECIPES = (
    "rerank_adaptive.yaml",
    "rerank_canonical.yaml",
    "rerank_exhaustive.yaml",
    "rerank_smoke.yaml",
    "rerank_visited.yaml",
    "text_rerank_gallery_s74.yaml",
)


def test_reference_root_default_is_disabled() -> None:
    assert RERANK_DEFAULTS["reference_root"] == ""


def test_omitted_reference_root_resolves_disabled(tmp_path: Path) -> None:
    source = ROOT / "run/configs/rerank_smoke.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    del raw["reference_root"]
    path = tmp_path / "rerank.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    assert load_rerank_config(path).reference_root == ""


def test_all_shipped_rerank_recipes_disable_references() -> None:
    for name in RERANK_RECIPES:
        config = load_rerank_config(ROOT / "run/configs" / name)
        assert config.reference_root == ""


def test_importing_runner_does_not_import_publication() -> None:
    script = (
        "import sys; import geodive.rerank.runner; "
        "assert not any(name == 'geodive.publication' or "
        "name.startswith('geodive.publication.') for name in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True)
