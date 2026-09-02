"""Verify schema-one bundle reading and current atomic bundle round trips."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from geodive.bounds.bundle import (
    BUNDLE_SCHEMA_VERSION,
    make_head_record,
    read_head_bundle,
    restore_head,
    write_head_bundle,
)
from geodive.bounds.heads import M1cModule, SizeAwareBound


def _assert_schema_one_bundle(path: Path, head_count: int, arms: set[str]) -> None:
    bundle = read_head_bundle(path, expected_nodes=20_608, expected_queries=5_000)
    assert bundle.schema_version == 1
    assert len(bundle.heads) == head_count
    assert {record.arm for record in bundle.heads} == arms
    record = bundle.select("sizeaware", 0, 0)
    assert (len(record.train_q), len(record.val_q), len(record.test_q)) == (2384, 710, 1906)
    restored = restore_head(record)
    assert isinstance(restored, SizeAwareBound)


@pytest.mark.reference
def test_reads_real_router_bundle(router_head_bundle: Path) -> None:
    _assert_schema_one_bundle(router_head_bundle, 18, {"direct_pinball", "sizeaware"})


@pytest.mark.reference
def test_reads_real_budget_bundle(budget_head_bundle: Path) -> None:
    _assert_schema_one_bundle(budget_head_bundle, 18, {"direct_pinball", "sizeaware"})


@pytest.mark.reference
def test_reads_real_mechanism_bundle(mechanism_head_bundle: Path) -> None:
    _assert_schema_one_bundle(
        mechanism_head_bundle, 27, {"direct_pinball", "sizeaware", "sizezoom"}
    )


def test_current_bundle_round_trip_is_atomic(tmp_path: Path) -> None:
    torch.manual_seed(4)
    module = M1cModule(3, hidden=5)
    record = make_head_record(
        "direct_pinball", 2, 1, module,
        train_q=np.asarray([0, 2]), val_q=np.asarray([1]), test_q=np.asarray([3]),
        fit_metrics={"loss": 0.25},
    )
    path = tmp_path / "heads.pt"
    info = write_head_bundle(
        path, [record],
        cache_identity={"n_nodes": 4, "n_queries": 4, "sha256": "cache"},
        config_identity={"id": "fit", "sha256": "config"},
    )
    assert info.written and info.path == path
    bundle = read_head_bundle(path, expected_nodes=4, expected_queries=4)
    assert bundle.schema_version == BUNDLE_SCHEMA_VERSION
    assert bundle.head_specs["direct_pinball"]["seed_label"] == "direct_pinball"
    loaded = bundle.select("direct_pinball", 2, 1)
    assert loaded.fit_metrics == {"loss": 0.25}
    restored = restore_head(loaded)
    for key, value in module.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])
    with pytest.raises(FileExistsError, match="expected absent"):
        write_head_bundle(
            path, [record], cache_identity={"n_nodes": 4, "n_queries": 4},
            config_identity={"id": "fit"},
        )


@pytest.mark.reference
def test_bundle_expected_identity_rejects_mismatch(router_head_bundle: Path) -> None:
    with pytest.raises(ValueError, match="cache_identity.n_nodes"):
        read_head_bundle(router_head_bundle, expected_nodes=1)
