"""Test text result loaders and pointer-record aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from geodive.publication.text import aggregate_rlp_text, ten_text_cells
from geodive.text_config import TextReportConfig
from tests.reference_inventory import TEXT_REFERENCE_ENTRIES, require


EXPECTED_CELLS = {
    "main.cosine_r10_10": 16.14,
    "main.sizeaware_r10_10": 18.11,
    "main.sizeaware_r50_10": 37.98,
    "main.exhaustive_r10": 21.3,
    "main.adaptive_encode": 44.03,
    "main.adaptive_r10": 21.15,
    "ablation.variance_r10": 16.05,
    "ablation.zoom_r10": 16.31,
    "encoders.georsclip_sizeaware_r50": 13.96,
    "encoders.adapted_delta_r50": 5.05,
}


def _config(root: Path, output: Path, *, seeds=(0,), folds=(0,), queries=2) -> TextReportConfig:
    return TextReportConfig(
        run_id="text-report",
        run_seed=0,
        device="cpu",
        output=str(output),
        mode="rlp_text",
        input_root=str(root),
        cells_dir="rlp_cells",
        seeds=seeds,
        folds=folds,
        budget_pcts=(5.0,),
        expected_queries=queries,
    )


def _write_pointer_cell(root: Path) -> None:
    cells = root / "rlp_cells"
    cells.mkdir(parents=True)
    arrays = {
        "seed": np.zeros(4, np.int64),
        "fold": np.zeros(4, np.int64),
        "query": np.asarray([0, 1, 0, 1]),
        "pct": np.full(4, 5.0),
        "reached": np.asarray([1, 0, 1, 1]),
        "rank": np.asarray([1, 3, 2, 8]),
        "arm": np.asarray([0, 0, 1, 1]),
        "arms": np.asarray(["rl_pointer_bc", "rl_pointer_ctrl"]),
    }
    np.savez(cells / "s0f0.records.npz", **arrays)
    summary = {
        "table": {
            "rl_pointer_bc": {"5": {"reach": 50.0, "R@10": 50.0}},
            "rl_pointer_ctrl": {"5": {"reach": 100.0, "R@10": 100.0}},
        }
    }
    (cells / "s0f0.json").write_text(json.dumps(summary), encoding="utf-8")


def test_pointer_aggregation_uses_reached_mask_and_extended_ranks(tmp_path: Path) -> None:
    _write_pointer_cell(tmp_path)
    output = tmp_path / "aggregate.json"
    aggregate_rlp_text(_config(tmp_path, output), "error")
    table = json.loads(output.read_text(encoding="utf-8"))["table"]
    assert table["rl_pointer_bc"]["5.0"]["R@1"] == 50.0
    assert table["rl_pointer_bc"]["5.0"]["R@100"] == 50.0
    assert table["rl_pointer_ctrl"]["5.0"]["R@5"] == 50.0


@pytest.mark.reference
def test_ten_text_cells_match_frozen_values(text_reference_root: Path) -> None:
    for name in TEXT_REFERENCE_ENTRIES:
        require(text_reference_root, name)
    actual = ten_text_cells(text_reference_root)
    assert actual == pytest.approx(EXPECTED_CELLS, abs=1e-12)


@pytest.mark.reference
def test_pointer_aggregate_matches_reference(
    text_reference_root: Path,
    tmp_path: Path,
) -> None:
    root = text_reference_root
    for seed in range(3):
        for fold in range(3):
            for suffix in (".records.npz", ".json"):
                require(root, f"rlp_cells/s{seed}f{fold}{suffix}")
    config = _config(root, tmp_path / "aggregate.json", seeds=(0, 1, 2), folds=(0, 1, 2), queries=4522)
    config = TextReportConfig(**{**config.__dict__, "budget_pcts": (5.0, 10.0, 25.0)})
    aggregate_rlp_text(config, "error")
    actual = json.loads(Path(config.output).read_text(encoding="utf-8"))["table"]
    expected_path = require(root, "text_pointer_aggregate")
    expected = json.loads(expected_path.read_text(encoding="utf-8"))["table"]
    assert actual == expected
