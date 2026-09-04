"""Test record-derived report aggregates and published ledgers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from geodive.publication.config import load_report_config
from geodive.publication.aggregates import (
    _mechanism_rows,
    nine_cell_summary,
    zoomeye_rows,
)
from geodive.publication.inputs import required_source_paths
from geodive.publication.runner import execute as run_report

ROOT = Path(__file__).parents[2]


def test_report_config_declares_strata_basis_keys() -> None:
    config = load_report_config(ROOT / "paper/configs/tables.yaml")
    keys = set(config.bundle_inputs)
    assert {"strata_submitted_basis_size", "strata_submitted_basis_depth"} <= keys


def test_exact_cap_input_is_required_only_by_camera_ready() -> None:
    basis_report = load_report_config(ROOT / "paper/configs/tables.yaml")
    exact_cap_report = load_report_config(ROOT / "paper/configs/tables_camera_ready.yaml")
    assert "mechanism_exact_cap" not in required_source_paths(basis_report)
    assert "mechanism_exact_cap" in required_source_paths(exact_cap_report)


def test_ablation_declares_a_non_tex_submitted_basis() -> None:
    payload = json.loads((ROOT / "paper/submitted/inputs/m_t1_ablation.json").read_text())
    basis = payload["submitted_basis"]
    assert basis["path"].endswith("submitted_values/tab_ablation_joint.json")
    assert basis["camera_ready_frozen_fields"] == ["text.R@100"]


def _cell(
    path: Path,
    seed: int,
    fold: int,
    *,
    text: bool = False,
    drop_last: bool = False,
) -> None:
    arms = ["rl_pointer_bc", "rl_pointer_ctrl"]
    rows = [
        (fold * 2 + query, query, arm, budget) for query in range(2) for arm in range(2) for budget in (5.0, 10.0, 25.0)
    ]
    if drop_last:
        rows.pop()
    arrays = {
        "arms": np.asarray(arms),
        "seed": np.full(len(rows), seed, dtype=int),
        "fold": np.full(len(rows), fold, dtype=int),
        "query": np.asarray([row[0] for row in rows]),
        "site": np.asarray([row[0] + 1 for row in rows]),
        "arm": np.asarray([row[2] for row in rows]),
        "pct": np.asarray([row[3] for row in rows]),
        "reached": np.asarray([row[1] == 0 or row[2] == 1 for row in rows]),
        "rank": np.asarray([1 if row[1] == 0 else 100 if row[2] == 0 else 8 for row in rows]),
    }
    if text:
        arrays["policy_ms_query"] = np.asarray([100.0 if row[2] == 0 else 20.0 for row in rows])
    np.savez(path, **arrays)


def test_nine_cell_pooling_uses_all_cells(tmp_path: Path) -> None:
    for seed in range(3):
        for fold in range(3):
            _cell(tmp_path / f"cell_s{seed}_f{fold}.records.npz", seed, fold)
    result = nine_cell_summary(tmp_path, expected_queries=6)
    assert result["cells"] == 9
    assert result["table"]["rl_pointer_bc"]["5"]["R@10"] == 50.0


def test_nine_cell_pooling_rejects_a_duplicated_cell(tmp_path: Path) -> None:
    for seed in range(3):
        for fold in range(3):
            written_fold = 1 if (seed, fold) == (2, 2) else fold
            _cell(tmp_path / f"cell_s{seed}_f{fold}.records.npz", seed, written_fold)
    with pytest.raises(ValueError, match="pointer cell identity: expected"):
        nine_cell_summary(tmp_path, expected_queries=6)


def test_nine_cell_pooling_rejects_an_incomplete_cell_grid(tmp_path: Path) -> None:
    for seed in range(3):
        for fold in range(3):
            _cell(tmp_path / f"cell_s{seed}_f{fold}.records.npz", seed, fold, drop_last=(seed, fold) == (2, 2))
    with pytest.raises(ValueError, match="pointer cell rows .* expected query-arm-budget grid"):
        nine_cell_summary(tmp_path, expected_queries=6)


def test_zoomeye_combines_disjoint_cohorts(tmp_path: Path) -> None:
    budgets = (1.5, 2.0, 3.0, 5.0, 10.0, 25.0)
    rows = [
        {
            "parent_pool_index": query,
            "requested_encode_pct": budget,
            "reached": True,
            "native_rank": 1,
            "harmonized_cosine_rank": 1,
        }
        for query in range(50)
        for budget in budgets
    ]
    first, second = rows[:204], rows[204:]
    (tmp_path / "ranking_harmonized.json").write_text(
        json.dumps({"runs": {"llava_caption_first_tiles4": {"per_query": first}}})
    )
    (tmp_path / "ranking_harmonized_completion16_r2.json").write_text(
        json.dumps({"runs": {"llava_caption_first_tiles4_completion16_r2": {"per_query": second}}})
    )
    assert zoomeye_rows(tmp_path)["table"]["10.0"]["cosine_R@10"] == 100


def test_zoomeye_rejects_unexpected_budget_with_unchanged_row_count(tmp_path: Path) -> None:
    budgets = (1.5, 2.0, 3.0, 5.0, 10.0, 25.0)
    rows = [
        {
            "parent_pool_index": query,
            "requested_encode_pct": budget,
            "reached": True,
            "native_rank": 1,
            "harmonized_cosine_rank": 1,
        }
        for query in range(50)
        for budget in budgets
    ]
    rows[-1]["requested_encode_pct"] = 7.0
    first, second = rows[:204], rows[204:]
    (tmp_path / "ranking_harmonized.json").write_text(
        json.dumps({"runs": {"llava_caption_first_tiles4": {"per_query": first}}})
    )
    (tmp_path / "ranking_harmonized_completion16_r2.json").write_text(
        json.dumps({"runs": {"llava_caption_first_tiles4_completion16_r2": {"per_query": second}}})
    )
    with pytest.raises(ValueError, match="zoomeye budgets: expected"):
        zoomeye_rows(tmp_path)


def test_published_inline_ledger_cardinalities() -> None:
    expected = {"m_t3": 45, "s_t1": 56, "s_t7": 18}
    actual = {
        name: json.loads((ROOT / f"paper/submitted/ledgers/{name}.json").read_text())["count"] for name in expected
    }
    assert actual == expected


def test_submitted_mechanism_baselines_come_from_their_source_rows(tmp_path: Path) -> None:
    basis_report = tmp_path / "basis"
    mechanisms = tmp_path / "mechanisms"
    basis_report.mkdir()
    mechanisms.mkdir()
    canonical = {"5.0": {"R@10": 83.37}}
    (tmp_path / "router.json").write_text(json.dumps({"table": {"sizeaware": canonical}}))
    (tmp_path / "beam.json").write_text(
        json.dumps(
            {
                "table": {
                    "tdm": {
                        str(width): {"beam": {"R@10": width}, "bestfirst": {"R@10": width + 1}}
                        for width in (16, 64, 128, 512)
                    }
                }
            }
        )
    )
    for name, filename in (
        ("greedy", "greedy_path.json"),
        ("attention", "attention_sampling.json"),
        ("levelsync", "levelsync_fixed_w512.json"),
        ("zoomsearch", "zoomsearch_transplant.json"),
    ):
        root = mechanisms if name == "levelsync" else basis_report
        arm = {
            "greedy": "greedy_path",
            "attention": "attention_sampling",
            "levelsync": "levelsync_topk",
            "zoomsearch": "zoomsearch_transplant",
        }[name]
        payload = {
            "table": {arm: {"5.0": {"R@10": 1.0}}, "sizeaware": {"5.0": {"R@10": -1.0}}},
            "cost_accounting": {"avg_encode_pct": {arm: 5.0}},
        }
        (root / filename).write_text(json.dumps(payload))
    paths = {
        "router_summary": tmp_path / "router.json",
        "mechanism_beam": tmp_path / "beam.json",
        "mechanisms_submitted": basis_report,
        "mechanisms_levelsync": mechanisms,
    }
    rows = _mechanism_rows(paths, "submitted")["rows"]
    assert all(
        rows[name]["reference"] == {"5.0": {"R@10": -1.0}}
        for name in ("greedy", "attention", "levelsync", "zoomsearch")
    )


def test_report_names_missing_external_source_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "results"))
    config = load_report_config(ROOT / "paper/configs/tables.yaml")
    with pytest.raises(ValueError, match="paper source bundle: expected every configured path"):
        run_report(config, "error")


def test_report_runner_passes_the_cli_write_mode_through(monkeypatch) -> None:
    import geodive.publication.aggregates as aggregates
    import geodive.publication.inputs as inputs
    import geodive.publication.sources as sources
    import geodive.publication.publish as publish
    import geodive.publication.tables as tables

    config = load_report_config(ROOT / "paper/configs/tables.yaml")
    calls = []
    monkeypatch.setattr(inputs, "required_source_paths", lambda _config: {})
    monkeypatch.setattr(aggregates, "build_inputs", lambda _config, mode: calls.append(mode))
    monkeypatch.setattr(tables, "emit_tables", lambda _config, mode: calls.append(mode))
    monkeypatch.setattr(publish, "build_ledgers", lambda _config, mode: calls.append(mode))
    monkeypatch.setattr(sources, "write_sources", lambda _config, mode: calls.append(mode))
    monkeypatch.setattr(publish, "build_manifest", lambda _config, mode: calls.append(mode))
    run_report(config, "error")
    assert calls == ["error"] * 5
