"""Verify publication input loading and compatibility exports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from geodive.publication import aggregates, inputs


def test_aggregate_input_exports_are_compatible() -> None:
    names = ("load_json", "load_records", "source_paths", "required_source_paths")
    for name in names:
        assert getattr(aggregates, name) is getattr(inputs, name)
        assert name in aggregates.__all__


@pytest.mark.parametrize(
    ("budget_key", "rank_key"),
    (("pct", "rank"), ("budget_pct", "plain_rank")),
)
def test_load_records_accepts_both_scalar_record_schemas(
    tmp_path: Path, budget_key: str, rank_key: str,
) -> None:
    path = tmp_path / f"{budget_key}.records.npz"
    payload = {
        "arms": np.asarray([b"cosine", b"sizeaware"]),
        "seed": np.asarray([0, 1]),
        "query": np.asarray([4, 5]),
        "site": np.asarray([2, 3]),
        "arm": np.asarray([0, 1]),
        "reached": np.asarray([True, False]),
        budget_key: np.asarray([5.0, 10.0]),
        rank_key: np.asarray([1, 7]),
    }
    np.savez(path, **payload)

    records = inputs.load_records(path)

    assert records["arms"] == ("cosine", "sizeaware")
    assert records["budget"].tolist() == [5.0, 10.0]
    assert records["rank"].tolist() == [1, 7]
    assert records["path"] == str(path)
