"""Provide isolated deployment roots for configuration tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def geodive_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Set the required root without creating any data artifacts."""
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("GEODIVE_CKPT_ROOT", raising=False)
    monkeypatch.delenv("GEODIVE_RESULTS_ROOT", raising=False)


@pytest.fixture(scope="session")
def reference_root() -> Path:
    """Return the optional read-only legacy artifact root."""
    configured = os.environ.get("GEODIVE_REFERENCE_ROOT")
    if configured is None:
        pytest.skip("GEODIVE_REFERENCE_ROOT is unset")
    root = Path(configured)
    if not root.is_dir():
        pytest.skip("reference artifacts are unavailable")
    return root
