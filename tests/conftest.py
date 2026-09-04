"""Provide isolated deployment roots for configuration tests."""

from __future__ import annotations

import os
from pathlib import Path
from types import MappingProxyType

import pytest

import numpy as np

from geodive.descent import DescentData
from geodive.tree import PyramidTree
from tests.state_isolation import preserved_global_state


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the option that selects the long CPU replays."""
    parser.addoption("--slow", action="store_true", default=False,
                     help="Run tests marked slow.")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect tests marked slow unless --slow is given."""
    if config.getoption("--slow"):
        return
    skip = pytest.mark.skip(reason="slow: pass --slow to run it")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


_REFERENCE_LOCATIONS = MappingProxyType(
    {
        "bound_cache_stem": Path("results/bound_cache/cropmid_final_dense20k"),
        "router_head_bundle": Path(
            "unified/router_all_arms.heads.pt"
        ),
        "budget_head_bundle": Path(
            "unified/budget_sweep.heads.pt"
        ),
        "mechanism_head_bundle": Path(
            "unified/mechanism_arms.heads.pt"
        ),
        "router_summary": Path(
            "unified/router_all_arms.json"
        ),
        "router_records": Path(
            "unified/router_all_arms.records.npz"
        ),
        "tdm_verification": Path("results_pull/tdm_fix_verify/verification.json"),
        "otm_records": Path("results_pull/policy_fullgrid/otm_fullgrid.records.npz"),
        "vas_records": Path("results_pull/policy_fullgrid/vas_fullgrid.records.npz"),
    }
)


def _reference_file(reference_root: Path, name: str) -> Path:
    relative = _REFERENCE_LOCATIONS[name]
    path = reference_root / relative
    if relative.parts[0] == "unified":
        direct = reference_root / "results_pull" / relative
        candidates = [direct] if direct.is_file() else sorted(
            (reference_root / "results_pull").glob(f"unified_*/{relative.name}")
        )
        if len(candidates) != 1:
            pytest.skip(f"GEODIVE_REFERENCE_ROOT unified artifact is ambiguous: {relative.name}")
        path = candidates[0]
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


@pytest.fixture(scope="session")
def tdm_verification(reference_root: Path) -> Path:
    """Return the fixed-trainer TDM verification summary path."""
    return _reference_file(reference_root, "tdm_verification")


@pytest.fixture(scope="session")
def otm_records(reference_root: Path) -> Path:
    """Return the full OTM comparison records."""
    return _reference_file(reference_root, "otm_records")


@pytest.fixture(scope="session")
def vas_records(reference_root: Path) -> Path:
    """Return the full VAS comparison records."""
    return _reference_file(reference_root, "vas_records")


@pytest.fixture(autouse=True)
def geodive_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Set the required root without creating any data artifacts."""
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("GEODIVE_CKPT_ROOT", raising=False)
    monkeypatch.delenv("GEODIVE_RESULTS_ROOT", raising=False)


@pytest.fixture(autouse=True)
def restored_global_state():
    """Restore process-global RNG state and the Torch thread count around each test."""
    with preserved_global_state():
        yield


@pytest.fixture
def comparison_data() -> DescentData:
    """Return a small six-site bound cache for comparison smoke tests."""
    nodes = []
    for root in range(6):
        nodes.extend([f"0_{root}_0", f"1_{2 * root}_0", f"1_{2 * root}_1",
                      f"1_{2 * root + 1}_0", f"1_{2 * root + 1}_1"])
    tree = PyramidTree(nodes); rng = np.random.default_rng(2)
    node_emb = rng.normal(size=(len(tree.nodes), 4)).astype(np.float32)
    node_emb /= np.linalg.norm(node_emb, axis=1, keepdims=True)
    targets = np.asarray([value for root in range(6) for value in (root * 5 + 1, root * 5 + 2)])
    queries = node_emb[targets].copy()
    ancestors = np.asarray([root * 5 for root in range(6) for _ in range(2)])
    arrays = {"node_emb": node_emb, "query_emb": queries, "gt": targets,
              "size_fracs": np.ones(len(queries), np.float32), "anc_idx": ancestors,
              "gap": np.ones(len(queries), np.float32), "query_idx": np.arange(len(queries)),
              "target_score": np.ones(len(queries), np.float32),
              "dzoom": np.ones(len(queries), np.int64)}
    return DescentData(arrays, {"dataset": "synthetic"}, tree, "synthetic")
