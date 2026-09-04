"""Test that the frozen-fixture inventory covers exactly the JSON fixtures."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "tests/fixtures"


def test_the_fixture_inventory_covers_every_fixture() -> None:
    expected = {path.name for path in FIXTURES.glob("*.json")}
    inventory = (FIXTURES / "README.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`(?:tests/fixtures/)?([^`/]+\.json)`", inventory))
    assert named == expected
