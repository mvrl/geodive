"""Test canonical records, external adapters, CSR visits, and atomic modes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from geodive.io import artifact_sibling, atomic_write, sha256_file, validate_artifact
from geodive.records import (
    CSRVisits,
    CanonicalRecord,
    CapValue,
    make_canonical_records,
    pack_visits,
    read_external_npz,
    read_visited_records,
)


def _base_arrays() -> dict[str, np.ndarray]:
    return {
        "arms": np.asarray(["cosine", "sizeaware"]),
        "seed": np.asarray([0, 1], dtype=np.int16),
        "query": np.asarray([4, 5], dtype=np.int32),
        "site": np.asarray([10, 11], dtype=np.int32),
        "arm": np.asarray([0, 1], dtype=np.int8),
        "reached": np.asarray([1, 0], dtype=np.int8),
    }


def _canonical_columns(**updates) -> dict[str, list[int | float]]:
    columns = {
        "seed": [0], "fold": [0], "query": [0], "site": [0], "arm": [0],
        "budget_pct": [10.0], "requested_cap": [2], "realized_cap": [2],
        "reached": [1], "rank": [1],
    }
    columns.update(updates)
    return columns


def test_canonical_view_has_twelve_top_level_keys() -> None:
    record = CanonicalRecord(
        query_id=1,
        site_id=2,
        seed=3,
        fold=0,
        method="sizeaware",
        requested_cap=CapValue(count=10, percent=5.0),
        realized_cap=CapValue(count=12, percent=6.0),
        visits=(1, 2),
        metrics={"rank": 1},
    )
    assert len(record.to_dict()) == 12
    assert record.to_dict()["requested_cap"] == {"count": 10, "percent": 5.0}


def test_csr_round_trip() -> None:
    visits = ((1, 3, 5), (), (2,))
    packed = pack_visits(visits)
    assert packed.nodes.dtype == np.int32
    assert packed.offsets.tolist() == [0, 3, 3, 4]
    assert packed.unpack() == visits


def test_csr_rejects_descending_offsets() -> None:
    with pytest.raises(ValueError, match="offsets: expected non-decreasing values"):
        CSRVisits(np.asarray([0, 1]), np.asarray([0, 2, 1, 2]))


def test_canonical_records_reject_out_of_range_arm_index() -> None:
    with pytest.raises(ValueError, match="columns.arm: expected indices"):
        make_canonical_records(("only",), _canonical_columns(arm=[1]))


@pytest.mark.parametrize("realized_cap", [1, 3])
def test_canonical_records_require_realized_cap_to_match_visits(realized_cap: int) -> None:
    with pytest.raises(ValueError, match="realized_cap: expected CSR row lengths"):
        make_canonical_records(
            ("only",), _canonical_columns(realized_cap=[realized_cap]), [[0, 1]],
        )


@pytest.mark.parametrize("tau", [None, float("nan")])
def test_canonical_records_require_finite_tau_for_adaptive_rows(tau: float | None) -> None:
    columns = _canonical_columns(budget_pct=[float("nan")])
    if tau is not None:
        columns["tau"] = [tau]
    with pytest.raises(ValueError, match="columns.tau: expected finite values"):
        make_canonical_records(("only",), columns)


def test_visited_reader_normalizes_external_csr_without_unpacking(tmp_path: Path) -> None:
    arrays = _base_arrays()
    arrays.update(pct=np.asarray([5.0, 10.0]), rank=np.asarray([2, 4], dtype=np.int32))
    csr = pack_visits(((0, 4), (1, 2, 3)))
    path = tmp_path / "visited.npz"
    np.savez_compressed(path, **arrays, visited_nodes=csr.nodes, visited_offsets=csr.offsets)
    records = read_visited_records(path)
    assert records.arms == ("cosine", "sizeaware")
    assert records.columns["realized_cap"].tolist() == [2, 3]
    assert records.columns["requested_cap"].tolist() == [-1, -1]
    assert records.visits is not None
    row = records.visits.row(1, 2)
    assert row.tolist() == [1, 2]
    assert not row.flags.writeable


def test_reads_distributional_descent_schema(tmp_path: Path) -> None:
    arrays = _base_arrays()
    arrays.update(
        pct=np.asarray([5.0, 10.0], dtype=np.float32),
        rank=np.asarray([2, 101], dtype=np.int32),
    )
    csr = pack_visits(((0, 4), (1, 2, 3)))
    path = tmp_path / "distributional.npz"
    np.savez_compressed(path, **arrays, visited_nodes=csr.nodes, visited_offsets=csr.offsets)
    views = read_external_npz(path)
    assert [view.source_schema for view in views] == ["distributional_descent"] * 2
    assert views[0].record.method == "cosine"
    assert views[0].record.visits == (0, 4)
    assert views[1].aliases == {"pct": 10.0, "arm": 1}


def test_reads_budget_sweep_schema(tmp_path: Path) -> None:
    arrays = _base_arrays()
    arrays.update(
        fold=np.asarray([0, 1], dtype=np.int8),
        budget_index=np.asarray([0, 1], dtype=np.int8),
        pct=np.asarray([5.0, 10.0], dtype=np.float32),
        actual_pct=np.asarray([4.99, 9.99], dtype=np.float32),
        encoded_tile_count=np.asarray([50, 100], dtype=np.int32),
        rank=np.asarray([2, 101], dtype=np.int32),
        maxsim_rank=np.asarray([1, -1], dtype=np.int32),
        exhaustive_cosine_rank=np.asarray([3, 4], dtype=np.int32),
    )
    path = tmp_path / "budget.npz"
    np.savez_compressed(path, **arrays)
    views = read_external_npz(path)
    assert views[0].source_schema == "budget_sweep"
    assert views[0].record.requested_cap == CapValue(count=50, percent=5.0)
    assert views[1].record.metrics["exhaustive_cosine_rank"] == 4


def test_reads_cv_adaptive_schema(tmp_path: Path) -> None:
    arrays = _base_arrays()
    arrays.update(
        enc=np.asarray([23, 31], dtype=np.int32),
        margin=np.asarray([0.1, 0.2], dtype=np.float32),
        rank=np.asarray([1, 32], dtype=np.int32),
    )
    path = tmp_path / "adaptive.npz"
    np.savez_compressed(path, **arrays)
    views = read_external_npz(path)
    assert views[0].source_schema == "cv_adaptive"
    assert views[0].record.realized_cap == CapValue(count=23)
    assert views[1].aliases["enc"] == 31


def test_reads_adaptive_maxsim_schema(tmp_path: Path) -> None:
    arrays = _base_arrays()
    arrays.update(
        fold=np.asarray([0, 1], dtype=np.int8),
        stop_k=np.asarray([1, 5], dtype=np.int16),
        tau_index=np.asarray([2, 3], dtype=np.int16),
        enc=np.asarray([23, 31], dtype=np.int32),
        encode_pct=np.asarray([2.3, 3.1], dtype=np.float32),
        margin=np.asarray([0.1, 0.2], dtype=np.float32),
        selected_by_validation=np.asarray([1, 0], dtype=np.int8),
        plain_rank=np.asarray([2, 32], dtype=np.int32),
        maxsim_rank=np.asarray([1, 31], dtype=np.int32),
        exhaustive_cosine_rank=np.asarray([3, 4], dtype=np.int32),
    )
    path = tmp_path / "adaptive_maxsim.npz"
    np.savez_compressed(path, **arrays, stop_ks=np.asarray([1, 5], dtype=np.int16))
    views = read_external_npz(path)
    assert views[0].source_schema == "adaptive_maxsim"
    assert views[0].record.metrics["plain_rank"] == 2
    assert views[1].aliases["stop_k"] == 5


def test_atomic_writer_modes_and_validation(tmp_path: Path) -> None:
    json_path = tmp_path / "artifact.json"
    first = atomic_write(json_path, {"value": 1}, kind="json")
    assert first.written and first.sha256 == sha256_file(json_path)
    with pytest.raises(FileExistsError, match="mode error"):
        atomic_write(json_path, {"value": 2}, kind="json")
    resumed = atomic_write(json_path, {"value": 2}, kind="json", mode="resume")
    assert not resumed.written and json.loads(json_path.read_text()) == {"value": 1}
    replaced = atomic_write(json_path, {"value": 2}, kind="json", mode="replace")
    assert replaced.written and json.loads(json_path.read_text()) == {"value": 2}
    validate_artifact(json_path, "json", expected_sha256=replaced.sha256)


def test_atomic_writer_supports_npz_and_text(tmp_path: Path) -> None:
    npz_path = tmp_path / "artifact.npz"
    text_path = tmp_path / "artifact.txt"
    atomic_write(npz_path, {"x": np.arange(3)}, kind="npz")
    atomic_write(text_path, "hello\n", kind="text")
    with np.load(npz_path, allow_pickle=False) as archive:
        assert archive["x"].tolist() == [0, 1, 2]
    assert text_path.read_text() == "hello\n"


def test_artifact_sibling_preserves_dotted_summary_stem(tmp_path: Path) -> None:
    summary = tmp_path / "mechanisms.paper.json"
    assert artifact_sibling(summary, ".records.npz") == (
        tmp_path / "mechanisms.paper.records.npz"
    )
    assert artifact_sibling(summary, ".heads.pt") == tmp_path / "mechanisms.paper.heads.pt"
