"""Test deterministic construction of the small shareable tree."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).parents[2]
SCRIPTS = {
    "train/export.py": "train/export.yaml",
    "train/train.py": "train/config_smoke.yaml",
    "eval/cache.py": "eval/configs/cache_smoke.yaml",
    "eval/compare.py": "eval/configs/compare_baselines.yaml",
    "eval/descent.py": "eval/configs/descent_router.yaml",
    "eval/fit.py": "eval/configs/fit_smoke.yaml",
    "eval/rerank.py": "eval/configs/rerank_canonical.yaml",
    "paper/figures.py": "paper/configs/figures.yaml",
    "paper/qualitative.py": "paper/configs/qualitative.yaml",
    "paper/tables.py": "paper/configs/tables.yaml",
    "paper/verify.py": "paper/configs/verify.yaml",
}


def _environment(target: Path) -> dict[str, str]:
    environment = dict(os.environ)
    environment.update({
        "PYTHONPATH": str(target),
        "GEODIVE_DATA_ROOT": str(target / "data"),
        "GEODIVE_CKPT_ROOT": str(target / "checkpoints"),
        "GEODIVE_RESULTS_ROOT": str(target / "results"),
    })
    return environment


def test_strip_list_names_existing_safe_paths() -> None:
    lines = (ROOT / "tools/shareable_strip.txt").read_text(encoding="utf-8").splitlines()
    values = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    assert len(values) == len(set(values))
    for value in values:
        path = Path(value)
        assert not path.is_absolute() and ".." not in path.parts
        assert (ROOT / path).exists(), value


def test_stripped_tree_imports_and_every_script_dry_runs(tmp_path: Path) -> None:
    target = tmp_path / "shareable"
    subprocess.run(
        [sys.executable, str(ROOT / "tools/make_shareable.py"), str(target)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    environment = _environment(target)
    subprocess.run(
        [sys.executable, "-c", "import geodive"], cwd=target,
        env=environment, check=True, capture_output=True, text=True,
    )
    discovered = {str(path.relative_to(target)) for folder in ("train", "eval", "paper")
                  for path in (target / folder).glob("*.py")}
    assert discovered == set(SCRIPTS)
    for script, config in SCRIPTS.items():
        result = subprocess.run(
            [sys.executable, script, "--config", config, "--dry-run"],
            cwd=target, env=environment, check=True, capture_output=True, text=True,
        )
        assert f'"script": "{script}"' in result.stdout
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_smoke.py"],
        cwd=target, env=environment, check=True, capture_output=True, text=True,
    )


def test_untracked_files_never_enter_the_shareable_tree(tmp_path) -> None:
    """An untracked working-tree file must not be copied into the shareable tree."""
    leak = ROOT / "untracked_local_note.txt"
    leak.write_text("local material\n", encoding="ascii")
    target = tmp_path / "shareable"
    try:
        subprocess.run(
            [sys.executable, str(ROOT / "tools/make_shareable.py"), str(target)],
            check=True, capture_output=True,
        )
        assert not (target / leak.name).exists()
    finally:
        leak.unlink(missing_ok=True)
