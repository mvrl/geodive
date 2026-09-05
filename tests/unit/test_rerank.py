"""Test exact visited-cohort replay, prefix expansion, and reference endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from geodive.cache.schema import PatchCacheInfo, validate_bound_cache
from geodive.descent import load_descent_data
from geodive.io import artifact_sibling
from geodive.rerank.maxsim import PatchCache
from geodive.records import make_canonical_records, read_visited_records, write_canonical_records
from geodive.rerank import runner as rerank_runner
from geodive.rerank import (
    evaluate_visited,
    expand_budget_prefixes,
    reranked_records,
    rescore_plain,
    rescore_visited,
    select_visited,
    summarize_visited,
)
from geodive.descent.search import cosine_matrices
from run.rerank import main


def _records():
    columns = {
        "seed": [0, 0, 0, 0],
        "fold": [0, 0, 1, 1],
        "query": [0, 0, 1, 1],
        "site": [10, 10, 11, 11],
        "arm": [0, 0, 0, 0],
        "budget_pct": [50.0, 100.0, 50.0, 100.0],
        "requested_cap": [4, 8, 4, 8],
        "realized_cap": [4, 8, 4, 8],
        "reached": [1, 1, 1, 1],
        "rank": [2, 2, 2, 2],
        "tau": [np.nan] * 4,
    }
    visits = ([0, 1, 2, 3], list(range(8)), [7, 6, 5, 4], list(range(7, -1, -1)))
    return make_canonical_records(("sizeaware",), columns, visits)


def _cosine() -> np.ndarray:
    return np.asarray(
        [[0.9, 1.0, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3], [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.9, 0.8]],
        dtype=np.float32,
    )


def _patches() -> PatchCache:
    gallery = np.asarray(
        [
            [[0.9, np.sqrt(1 - 0.9**2)]],
            [[1.0, 0.0]],
            [[0.2, -np.sqrt(1 - 0.2**2)]],
            [[0.1, -np.sqrt(1 - 0.1**2)]],
            [[-np.sqrt(1 - 0.1**2), 0.1]],
            [[-np.sqrt(1 - 0.2**2), 0.2]],
            [[0.0, 1.0]],
            [[np.sqrt(1 - 0.9**2), 0.9]],
        ],
        dtype=np.float16,
    )
    query = np.asarray([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=np.float16)
    info = PatchCacheInfo(Path("patches"), gallery.shape, query.shape, "float16", "image_patches", "bound", {})
    return PatchCache(info, gallery, query)


def test_prefix_expansion_uses_exact_source_prefixes_and_fails_closed() -> None:
    batch = expand_budget_prefixes(
        _records(),
        (50.0, 75.0, 100.0),
        n_nodes=8,
        n_roots=2,
        arms=("sizeaware",),
    )
    assert batch.caps.tolist() == [4, 4, 6, 6, 8, 8]
    assert [batch.visit(index).tolist() for index in range(len(batch))] == [
        [0, 1, 2, 3],
        [7, 6, 5, 4],
        [0, 1, 2, 3, 4, 5],
        [7, 6, 5, 4, 3, 2],
        list(range(8)),
        list(range(7, -1, -1)),
    ]
    with pytest.raises(ValueError, match="expected every trajectory to cover 10 nodes"):
        expand_budget_prefixes(
            _records(),
            (100.0,),
            n_nodes=10,
            n_roots=2,
            arms=("sizeaware",),
        )


def test_plain_and_maxsim_share_one_visited_cohort() -> None:
    batch = select_visited(_records(), ("sizeaware",))
    scores = rescore_visited(batch, _cosine(), [0, 7], _patches(), shortlist=3)
    np.testing.assert_array_equal(scores.reached, [1, 1, 1, 1])
    np.testing.assert_array_equal(scores.plain_rank, [2, 2, 2, 2])
    assert scores.maxsim_rank is not None
    output = reranked_records(batch, scores)
    assert output.arms == ("sizeaware_plain", "sizeaware_maxsim")
    np.testing.assert_array_equal(output.columns["reached"], [1] * 8)
    table = summarize_visited(batch, scores, n_nodes=8, n_boot=10)
    assert table["sizeaware"]["50.0"]["identical_visited_cohort"] is True
    assert table["sizeaware"]["100.0"]["paired_maxsim_vs_plain"]["R@1"]["n_boot"] == 10


def test_plain_text_rerank_does_not_require_patch_tokens() -> None:
    result = evaluate_visited(
        _records(),
        _cosine(),
        [0, 7],
        None,
        n_nodes=8,
        n_roots=2,
        arms=("sizeaware",),
        n_boot=10,
    )
    assert result.records.arms == ("sizeaware_plain",)
    assert result.scores.maxsim_rank is None
    assert "maxsim" not in result.table["sizeaware"]["50.0"]


def test_schema_valid_adaptive_records_are_consumable() -> None:
    source = _records()
    columns = {key: np.asarray(value).copy() for key, value in source.columns.items()}
    columns["budget_pct"][:] = np.nan
    columns["tau"][:] = 0.2
    visits = [source.visits.row(index) for index in range(len(source))]
    records = make_canonical_records(source.arms, columns, visits)
    batch = select_visited(records, ("sizeaware",))
    scores = rescore_plain(batch, _cosine(), [0, 7])
    table = summarize_visited(batch, scores, n_nodes=8, n_boot=10)
    assert table["sizeaware"]["taus_selected"] == [0.2]


@pytest.mark.parametrize("fixed", (True, False))
def test_runner_rejects_any_configured_arm_missing_from_records(
    monkeypatch: pytest.MonkeyPatch,
    fixed: bool,
) -> None:
    monkeypatch.setattr(rerank_runner, "read_visited_records", lambda _: _records())
    field = "arms" if fixed else "adaptive_arms"
    path = "fixed.records.npz" if fixed else "adaptive.records.npz"
    config = SimpleNamespace(**{field: ("sizeaware", "cosine")})
    with pytest.raises(ValueError) as exc_info:
        rerank_runner._visited_result(
            config,
            None,
            None,
            None,
            None,
            path,
            fixed,
        )
    assert str(exc_info.value) == (f"{field}: expected every configured name in {path}, got missing ['cosine']")


def _write_bound_cache(stem: Path) -> None:
    nodes = _cosine().T.copy()
    queries = np.eye(2, dtype=np.float32)
    arrays = {
        "node_emb": nodes,
        "query_emb": queries,
        "gt": np.asarray([0, 7]),
        "size_fracs": np.ones(2, np.float32),
        "anc_idx": np.asarray([0, 7]),
        "gap": np.zeros(2, np.float32),
        "query_idx": np.arange(2),
        "target_score": np.asarray([0.9, 0.8], np.float32),
        "dzoom": np.zeros(2, np.int64),
    }
    stem.parent.mkdir(parents=True)
    np.savez(stem.with_suffix(".npz"), **arrays)
    metadata = {
        "dataset": "synthetic",
        "encoder": "synthetic",
        "n_queries": 2,
        "n_gap_rows": 2,
        "node_ids": [f"0_{index}_0" for index in range(8)],
        "categories": ["a", "b"],
        "query_crop": {},
    }
    stem.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")


def test_rerank_stage_writes_same_cohort_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "data"
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(data_root))
    cache_stem = data_root / "results/caches/image"
    patch_stem = data_root / "results/caches/image.patches"
    _write_bound_cache(cache_stem)
    patch_stem.parent.mkdir(parents=True, exist_ok=True)
    np.save(artifact_sibling(patch_stem, ".gallery.npy"), _patches().gallery)
    np.save(artifact_sibling(patch_stem, ".query.npy"), _patches().query)
    identity = validate_bound_cache(cache_stem).identity
    artifact_sibling(patch_stem, ".patch.json").write_text(
        json.dumps(
            {
                "modality": "image_patches",
                "bound_identity": identity,
            }
        ),
        encoding="utf-8",
    )
    records_path = data_root / "results/descent/router_all_arms_visited.records.npz"
    records_path.parent.mkdir(parents=True)
    source = _records()
    selected = np.asarray([1, 3])
    columns = {key: np.asarray(value)[selected] for key, value in source.columns.items()}
    visits = [source.visits.row(index) for index in selected]
    write_canonical_records(records_path, make_canonical_records(source.arms, columns, visits))
    raw = yaml.safe_load((Path(__file__).parents[2] / "run/configs/rerank_visited.yaml").read_text())
    raw["budget_pcts"] = [100.0]
    raw["arms"] = ["sizeaware"]
    config_path = tmp_path / "rerank.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    assert main(["--config", str(config_path), "--device", "cpu"]) == 0
    output = data_root / "results/rerank/visited.json"
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["artifacts"]["patch_count"] == 1
    assert summary["config"]["gallery_residency"] == "device"
    assert summary["artifacts"]["gallery_residency"] == "device"
    assert summary["metric_schema"] == {
        "MRR_decimals": 3,
        "miss_policy": "zero",
        "unit": "percentage_points",
    }
    assert summary["metrics"]["fixed"]["sizeaware"]["100.0"]["identical_visited_cohort"]
    assert output.with_suffix(".records.npz").is_file()


def test_runner_replays_disjoint_fixed_and_adaptive_arm_files(tmp_path: Path) -> None:
    source = _records()
    fixed_path = tmp_path / "fixed.records.npz"
    adaptive_path = tmp_path / "adaptive.records.npz"
    write_canonical_records(fixed_path, source)
    columns = {key: np.asarray(value).copy() for key, value in source.columns.items()}
    columns["budget_pct"][:] = np.nan
    columns["tau"][:] = 0.2
    visits = [source.visits.row(index) for index in range(len(source))]
    write_canonical_records(adaptive_path, make_canonical_records(("direct_pinball",), columns, visits))
    config = SimpleNamespace(
        arms=("sizeaware",),
        adaptive_arms=("direct_pinball",),
        budget_pcts=(50.0, 100.0),
        shortlist=3,
        k_values=(1, 5),
        n_boot=10,
        device="cpu",
        visited_batch=2,
        candidate_batch=2,
        bootstrap_seed=0,
    )
    arrays = {"node_emb": _cosine().T, "gt": np.array([0, 7])}
    tree = SimpleNamespace(index_view=lambda: SimpleNamespace(roots=[0, 4]))
    for fixed, path, arm in ((True, fixed_path, "sizeaware"), (False, adaptive_path, "direct_pinball")):
        result = rerank_runner._visited_result(config, arrays, tree, _patches(), _cosine(), str(path), fixed)
        assert set(result.table) == {arm}
        assert result.records.arms == (f"{arm}_plain", f"{arm}_maxsim")


def _metric_values(values: np.ndarray, ranks: np.ndarray) -> dict[str, float | int]:
    return {
        "reach": round(100.0 * float(values.mean()), 2),
        "R@1": round(100.0 * float((ranks <= 1).mean()), 2),
        "R@5": round(100.0 * float((ranks <= 5).mean()), 2),
        "R@10": round(100.0 * float((ranks <= 10).mean()), 2),
        "n": len(ranks),
    }


@pytest.mark.reference
def test_real_sizeaware_plain_endpoints_reproduce_both_summaries(
    bound_cache_stem: Path,
    router_records: Path,
    router_summary: Path,
) -> None:
    visited_path = router_records.with_name("router_all_arms_visited.records.npz")
    plain_path = router_summary.with_name("rerank_plain.json")
    canonical_path = router_summary.with_name("rerank_canonical.json")
    for path in (visited_path, plain_path, canonical_path):
        if not path.is_file():
            pytest.skip(f"reference artifact is missing: {path}")
    data = load_descent_data(bound_cache_stem)
    cosine = cosine_matrices(data.arrays["query_emb"], data.arrays["node_emb"], batch_size=128)
    batch = select_visited(read_visited_records(visited_path), ("sizeaware",))
    scores = rescore_plain(batch, cosine, data.arrays["gt"])
    plain = json.loads(plain_path.read_text(encoding="utf-8"))["table"]["sizeaware"]
    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))["table"]["plain"]
    budgets = np.asarray(batch.columns["budget_pct"], dtype=np.float64)
    for pct in (5.0, 10.0, 15.0, 25.0):
        mask = np.isclose(budgets, pct, atol=1e-9, rtol=0.0)
        actual = _metric_values(scores.reached[mask], scores.plain_rank[mask])
        assert actual == {key: plain[f"{pct:.1f}"][key] for key in actual}
        assert actual == {key: canonical[f"{pct:.1f}"][key] for key in actual}


def _tied_records(rank: int):
    columns = {
        "seed": [0],
        "fold": [0],
        "query": [0],
        "site": [10],
        "arm": [0],
        "budget_pct": [50.0],
        "requested_cap": [4],
        "realized_cap": [4],
        "reached": [1],
        "rank": [rank],
        "tau": [np.nan],
    }
    return make_canonical_records(("sizeaware",), columns, ([0, 1, 2, 3],))


def _tied_cosine() -> np.ndarray:
    return np.asarray(
        [[0.9, 0.9, 1.0, 0.1, 0.0, -0.1, -0.2, -0.3], [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.9, 0.8]],
        dtype=np.float32,
    )


def test_a_rank_a_tie_could_explain_replays_without_complaint() -> None:
    batch = select_visited(_tied_records(3), ("sizeaware",))
    scores = rescore_plain(batch, _tied_cosine(), [0, 7])
    np.testing.assert_array_equal(scores.plain_rank, [2])


def test_a_rank_no_tie_could_explain_still_fails_the_replay() -> None:
    batch = select_visited(_tied_records(4), ("sizeaware",))
    with pytest.raises(ValueError, match="rank.0.: expected 4, got 2 with 2 tied tiles"):
        rescore_plain(batch, _tied_cosine(), [0, 7])
