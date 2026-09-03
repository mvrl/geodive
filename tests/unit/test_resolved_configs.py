"""Protect the frozen pre-shape configuration resolutions."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).parents[2]


def test_pre_shape_config_resolutions_are_frozen() -> None:
    frozen = json.loads((ROOT / "tests/fixtures/resolved_configs.json").read_text())
    assert len(frozen) == 66
    assert frozen["configs/verify.yaml::default"]["references"]["source_root"] == (
        "src/geodive"
    )
