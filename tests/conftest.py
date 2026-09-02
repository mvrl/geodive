"""Provide isolated deployment roots for configuration tests."""

from __future__ import annotations

import os
from pathlib import Path
from types import MappingProxyType

import pytest


_REFERENCE_LOCATIONS = MappingProxyType(
    {
        "bound_cache_stem": Path("results/bound_cache/cropmid_final_dense20k"),
        "router_head_bundle": Path(
            "results_pull/unified_2026-08-28/router_all_arms.heads.pt"
        ),
        "budget_head_bundle": Path(
            "results_pull/unified_2026-08-28/budget_sweep.heads.pt"
        ),
        "mechanism_head_bundle": Path(
            "results_pull/unified_2026-08-28/mechanism_arms.heads.pt"
        ),
        "router_summary": Path(
            "results_pull/unified_2026-08-28/router_all_arms.json"
        ),
        "router_records": Path(
            "results_pull/unified_2026-08-28/router_all_arms.records.npz"
        ),
    }
)


def _reference_file(reference_root: Path, name: str) -> Path:
    path = reference_root / _REFERENCE_LOCATIONS[name]
    if not path.is_file():
        pytest.skip(f"GEODIVE_REFERENCE_ROOT artifact is missing: {path}")
    return path


@pytest.fixture(scope="session")
def reference_root() -> Path:
    """Return the configured root for optional reference artifacts."""
    value = os.environ.get("GEODIVE_REFERENCE_ROOT")
    if not value:
        pytest.skip("GEODIVE_REFERENCE_ROOT is unset")
    root = Path(value)
    if not root.is_dir():
        pytest.skip(f"GEODIVE_REFERENCE_ROOT is not a directory: {root}")
    return root


@pytest.fixture(scope="session")
def bound_cache_stem(reference_root: Path) -> Path:
    """Return the reference bound-cache stem after checking both files."""
    stem = reference_root / _REFERENCE_LOCATIONS["bound_cache_stem"]
    for path in (stem.with_suffix(".npz"), stem.with_suffix(".json")):
        if not path.is_file():
            pytest.skip(f"GEODIVE_REFERENCE_ROOT artifact is missing: {path}")
    return stem


@pytest.fixture(scope="session")
def router_head_bundle(reference_root: Path) -> Path:
    """Return the router head bundle path."""
    return _reference_file(reference_root, "router_head_bundle")


@pytest.fixture(scope="session")
def budget_head_bundle(reference_root: Path) -> Path:
    """Return the budget-sweep head bundle path."""
    return _reference_file(reference_root, "budget_head_bundle")


@pytest.fixture(scope="session")
def mechanism_head_bundle(reference_root: Path) -> Path:
    """Return the mechanism head bundle path."""
    return _reference_file(reference_root, "mechanism_head_bundle")


@pytest.fixture(scope="session")
def router_summary(reference_root: Path) -> Path:
    """Return the router summary path."""
    return _reference_file(reference_root, "router_summary")


@pytest.fixture(scope="session")
def router_records(reference_root: Path) -> Path:
    """Return the router records path."""
    return _reference_file(reference_root, "router_records")


@pytest.fixture(autouse=True)
def geodive_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Set the required root without creating any data artifacts."""
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("GEODIVE_CKPT_ROOT", raising=False)
    monkeypatch.delenv("GEODIVE_RESULTS_ROOT", raising=False)
