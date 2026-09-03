"""Protect the frozen pre-shape configuration resolutions."""

from __future__ import annotations

import json
from pathlib import Path

from tools.freeze_resolved_configs import build_table


ROOT = Path(__file__).parents[2]


def test_shipped_configs_match_frozen_resolutions() -> None:
    expected = json.loads((ROOT / "tests/fixtures/resolved_configs.json").read_text())
    assert build_table() == expected
