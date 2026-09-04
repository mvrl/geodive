"""Regenerate the frozen table of every shipped resolved configuration."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from geodive.config import config_to_dict

_CONFIG_GROUP_ORDER = {"run": 0, "paper": 1, "train": 2}


def _pin_fixture_environment() -> tuple[dict[str, str], str | None]:
    previous = {
        key: value for key, value in os.environ.items() if key.startswith("GEODIVE_")
    }
    api_key = os.environ.get("VLLM_API_KEY")
    for key in previous:
        os.environ.pop(key)
    os.environ.update({
        "GEODIVE_DATA_ROOT": "fixture-data",
        "GEODIVE_CKPT_ROOT": "fixture-data/checkpoints",
        "GEODIVE_RESULTS_ROOT": "fixture-data/results",
    })
    os.environ.pop("VLLM_API_KEY", None)
    return previous, api_key


def _restore_environment(previous: dict[str, str], api_key: str | None) -> None:
    for key in [key for key in os.environ if key.startswith("GEODIVE_")]:
        os.environ.pop(key)
    os.environ.update(previous)
    os.environ.pop("VLLM_API_KEY", None)
    if api_key is not None:
        os.environ["VLLM_API_KEY"] = api_key


def build_resolved_config_table(
    root: Path,
    shipped_configs: Iterable[Path],
    loader: Callable[[Path], Callable[[str | Path], Any]],
) -> dict[str, Any]:
    """Resolve the shared config inventory under fixture-only deployment roots."""
    previous, api_key = _pin_fixture_environment()
    try:
        return {
            str(path.relative_to(root)): config_to_dict(loader(path)(path))
            for path in shipped_configs
        }
    finally:
        _restore_environment(previous, api_key)


def _stable_fixture_table(table: dict[str, Any]) -> dict[str, Any]:
    def sort_nested(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: sort_nested(value[key]) for key in sorted(value)}
        if isinstance(value, list):
            return [sort_nested(item) for item in value]
        return value

    ordered = sorted(
        table,
        key=lambda key: (_CONFIG_GROUP_ORDER.get(key.split("/", 1)[0], 3), key),
    )
    return {key: sort_nested(table[key]) for key in ordered}


def main() -> int:
    """Write the deterministic resolved-config fixture."""
    from tests.unit.test_resolved_configs import ROOT, SHIPPED_CONFIGS, _loader

    table = _stable_fixture_table(
        build_resolved_config_table(ROOT, SHIPPED_CONFIGS, _loader)
    )
    output = ROOT / "tests/fixtures/resolved_configs.json"
    output.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"resolved configs: {len(table)} written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
