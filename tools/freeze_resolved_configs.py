"""Freeze every shipped configuration after strict preset resolution."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import yaml

from geodive.config import config_to_dict, load_stage_config
from geodive.io import atomic_write


ROOT = Path(__file__).parents[1]
FIXED_ENV = {
    "GEODIVE_DATA_ROOT": "/tmp/geodive-data",
    "GEODIVE_CKPT_ROOT": "/tmp/geodive-data/checkpoints",
    "GEODIVE_RESULTS_ROOT": "/tmp/geodive-data/results",
}


def _config_cases(config_root: Path) -> list[tuple[Path, str, str | None]]:
    cases = []
    for path in sorted(config_root.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        stage = str(raw["stage"])
        presets = raw.get("presets")
        names = list(presets) if isinstance(presets, dict) else [None]
        cases.extend((path, stage, name) for name in names)
    return cases


def _case_name(path: Path, preset: str | None) -> str:
    selected = preset or "default"
    return f"configs/{path.name}::{selected}"


def build_table(root: Path = ROOT) -> dict[str, Any]:
    """Resolve every config under fixed deployment roots."""
    saved = dict(os.environ)
    try:
        for key in tuple(os.environ):
            if key.startswith("GEODIVE_") or key == "VLLM_API_KEY":
                os.environ.pop(key)
        os.environ.update(FIXED_ENV)
        table = {}
        for path, stage, preset in _config_cases(root / "configs"):
            config = load_stage_config(path, stage, preset)
            table[_case_name(path, preset)] = config_to_dict(config)
        return table
    finally:
        os.environ.clear()
        os.environ.update(saved)


def main() -> int:
    """Write the frozen resolution table."""
    parser = argparse.ArgumentParser(description="Freeze shipped config resolutions.")
    parser.add_argument(
        "--output",
        default=str(ROOT / "tests/fixtures/resolved_configs.json"),
        help="Path to the frozen JSON table.",
    )
    args = parser.parse_args()
    atomic_write(args.output, build_table(), kind="json", mode="replace")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
