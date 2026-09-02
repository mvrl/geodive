"""Provide isolated deployment roots for configuration tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def geodive_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Set the required root without creating any data artifacts."""
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("GEODIVE_CKPT_ROOT", raising=False)
    monkeypatch.delenv("GEODIVE_RESULTS_ROOT", raising=False)
