"""Test the optional-but-strict external reference-bundle contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.reference_inventory import REFERENCE_ENTRIES, TEXT_REFERENCE_ENTRIES, require


def test_missing_entry_fails_for_a_configured_reference_root(tmp_path: Path) -> None:
    with pytest.raises(
        AssertionError,
        match="expected an entry under the configured reference root",
    ):
        require(tmp_path, "router_records")


def test_reference_inventories_have_unique_relative_values() -> None:
    paths = [*REFERENCE_ENTRIES.values(), *TEXT_REFERENCE_ENTRIES.values()]
    assert len(paths) == len(set(paths))
    assert not [path for path in paths if path.is_absolute()]
