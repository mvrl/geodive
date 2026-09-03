"""Test stable qualitative selection and deterministic case exports."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("matplotlib")

from geodive.qualitative.export_cases import export_case_pack
from geodive.qualitative.mine import mine_transition_cases
from geodive.records import make_canonical_records
from geodive.reports.renderers import qualitative_traversal
from geodive.tree import PyramidTree


def _complete_tree() -> PyramidTree:
    nodes = ["0_0_0"]
    nodes.extend(f"1_{x}_{y}" for x in range(2) for y in range(2))
    nodes.extend(f"2_{x}_{y}" for x in range(4) for y in range(4))
    return PyramidTree(nodes)


def _records(tree: PyramidTree):
    visits = [
        [tree.index_of[tile] for tile in ("0_0_0", "1_0_0", "1_0_1", "1_1_0", "1_1_1", "2_2_2")],
        [tree.index_of[tile] for tile in ("0_0_0", "1_0_0", "1_0_1", "1_1_0", "1_1_1", "2_0_0")],
    ]
    columns = {
        "seed": [0, 0], "fold": [0, 0], "query": [1, 0], "site": [0, 0],
        "arm": [0, 0], "budget_pct": [5.0, 5.0], "requested_cap": [6, 6],
        "realized_cap": [6, 6], "reached": [1, 1], "rank": [1, 2],
    }
    return make_canonical_records(["sizeaware"], columns, visits)


def test_transition_selection_is_stable_on_ties() -> None:
    tree = _complete_tree()
    targets = [tree.index_of["2_0_0"], tree.index_of["2_2_2"]]
    result = mine_transition_cases(_records(tree), tree, targets, arm="sizeaware", seed=0,
                                   caps=[6], limit=10, min_tiles=4, min_pruned_size=6)
    cases = result["caps"]["6"]["cases"]
    assert [case["query"] for case in cases] == [0, 1]
    assert [case["best_fraction"] for case in cases] == [0.75, 0.75]
    assert all(case["best_cut"] == [15, 20, 3, 4] for case in cases)


def _write_tile(path: Path, offset: int) -> None:
    y, x = np.indices((256, 256))
    array = np.stack(((x + offset) % 256, (y + offset) % 256, (x + y + offset) % 256), axis=-1)
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(path, quality=95)


def test_case_export_hashes_are_stable(tmp_path: Path) -> None:
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    _write_tile(tiles / "1_0_0.jpg", 3)
    _write_tile(tiles / "2_0_0.jpg", 17)
    cases = tmp_path / "cases.json"
    winners = tmp_path / "winners.json"
    cases.write_text(json.dumps({"cases": [{"query": 7, "budget": 5, "label": "Synthetic"}]}))
    winners.write_text(json.dumps({"7": {"root_tile": "1_0_0", "target_tile": "2_0_0",
                                                "bbox": [32, 48, 96, 128]}}))
    manifest = export_case_pack(cases, winners, tmp_path / "missing.json", (tiles,), tmp_path / "out")
    assert manifest["cases"][0]["hashes"] == {
        "panel": "113e7a9023a5ea7b1783922b098c1d4c5e53142261b67af8633560fe86eda51b",
        "path_00": "c1ae4afb9ccfcd073b070608055a3870960da92ae66e98c2bea54b0720df2e80",
        "path_01": "6ce77178afc5797e8efa16cf649ab8ad7747b5d49a6e47fa50d0da2f0c6256c6",
        "query": "973cfe30ef80539dd56a8b8104933b18a52c3ebc6b5816b1d427e61bec92d0b8",
        "root": "c1ae4afb9ccfcd073b070608055a3870960da92ae66e98c2bea54b0720df2e80",
        "target": "6ce77178afc5797e8efa16cf649ab8ad7747b5d49a6e47fa50d0da2f0c6256c6",
    }


def test_case_loader_rejects_image_mutation(tmp_path: Path) -> None:
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    _write_tile(tiles / "1_0_0.jpg", 3)
    _write_tile(tiles / "2_0_0.jpg", 17)
    cases, winners = tmp_path / "cases.json", tmp_path / "winners.json"
    cases.write_text(json.dumps({"cases": [{"query": 7, "budget": 5, "label": "Synthetic"}]}))
    winners.write_text(json.dumps({"7": {"root_tile": "1_0_0", "target_tile": "2_0_0",
                                                "bbox": [32, 48, 96, 128]}}))
    output = tmp_path / "out"
    manifest = export_case_pack(cases, winners, tmp_path / "missing.json", (tiles,), output)
    records = []
    for query in range(7, 12):
        if query != 7:
            shutil.copytree(output / "q7", output / f"q{query}")
        records.append({**manifest["cases"][0], "query": query})
    (output / "manifest.json").write_text(json.dumps({"schema_version": 1, "cases": records}))
    qualitative_traversal.load_values(output)
    path = output / "q7/query.png"
    with Image.open(path) as image:
        changed = image.convert("RGB")
    changed.putpixel((0, 0), (255, 0, 0))
    changed.save(path)
    with pytest.raises(ValueError, match="case 7.query: expected sha256"):
        qualitative_traversal.load_values(output)
