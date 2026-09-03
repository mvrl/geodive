"""Pin complete submitted comparison record populations by semantic cell hashes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).parents[2]
GOLDENS = json.loads(
    (ROOT / "tests/fixtures/comparison_record_goldens.json").read_text(encoding="ascii")
)


def _stable_bytes(values: np.ndarray) -> bytes:
    array = np.asarray(values)
    if array.dtype.kind in "iu":
        return array.astype("<i8", copy=False).tobytes()
    if array.dtype.kind == "f":
        return array.astype("<f8", copy=False).tobytes()
    if array.dtype.kind == "b":
        return array.astype(np.uint8, copy=False).tobytes()
    return json.dumps(
        array.tolist(), ensure_ascii=True, separators=(",", ":"),
    ).encode("ascii")


def _record_summary(path: Path, selected_arm: str | None) -> dict[str, int | str]:
    with np.load(path, allow_pickle=False) as archive:
        arms = tuple(map(str, archive["arms"]))
        total = len(archive["seed"])
        selected = None if selected_arm is None else arms.index(selected_arm)
        arm = np.asarray(archive["arm"], dtype=np.int64)
        keep = np.ones(total, dtype=np.bool_) if selected is None else arm == selected
        seed = np.asarray(archive["seed"], dtype=np.int64)
        pct = np.asarray(archive["pct"], dtype=np.float64)
        row_fields = sorted(
            key for key in archive.files
            if np.asarray(archive[key]).ndim > 0 and len(archive[key]) == total
            and key not in {"seed", "arm", "pct"}
        )
        metadata = {
            key: np.asarray(archive[key]).tolist() for key in sorted(archive.files)
            if key not in row_fields and key not in {"seed", "arm", "pct", "arms"}
        }
        keys = sorted({
            (int(seed[index]), int(arm[index]), float(pct[index]))
            for index in np.flatnonzero(keep)
        })
        cells = []
        for key in keys:
            mask = keep & (seed == key[0]) & (arm == key[1]) & (pct == key[2])
            digest = hashlib.sha256()
            for field in row_fields:
                digest.update(field.encode("ascii"))
                digest.update(_stable_bytes(np.asarray(archive[field])[mask]))
            cells.append({"key": key, "rows": int(mask.sum()), "sha256": digest.hexdigest()})
        payload = {
            "arms": list(arms if selected is None else (selected_arm,)),
            "metadata": metadata, "row_fields": row_fields, "cells": cells,
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return {"rows": int(keep.sum()), "record_cells": len(cells),
            "cell_digest": hashlib.sha256(encoded).hexdigest()}


@pytest.mark.reference
@pytest.mark.parametrize(
    "name,path_fixture,selected_arm",
    [
        ("otm", "otm_records", None),
        ("vas", "vas_records", "vas_flat_leaf"),
        ("tdm", "router_records", "tdm"),
    ],
)
def test_complete_comparison_records_match_all_cell_hashes(
    request, name: str, path_fixture: str, selected_arm: str | None,
) -> None:
    path = request.getfixturevalue(path_fixture)
    actual = _record_summary(path, selected_arm)
    expected = GOLDENS[name]
    assert actual == {
        key: expected[key] for key in ("rows", "record_cells", "cell_digest")
    }
    metric_count = {"otm": 3, "vas": 4, "tdm": 4}[name]
    with np.load(path, allow_pickle=False) as archive:
        budget_count = len(np.unique(archive["pct"]))
        arm_count = len(archive["arms"]) if selected_arm is None else 1
    assert budget_count * arm_count * metric_count == expected["metric_cells"]
