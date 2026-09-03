"""Run the composed descent numbers gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from geodive.io import atomic_write
from geodive.reports.numbers_gate.cells import cell_gate, load_json, selection_gate
from geodive.reports.numbers_gate.profiles import (
    router_gate_record_key, router_profile_reference,
)
from geodive.reports.numbers_gate.records import (
    current_records, record_gate, reference_records,
)


def _record_references(
    actual_records: str | Path, reference_records_path: str | Path,
    tdm_records: str | Path | None,
):
    references = {
        "actual_records": current_records(actual_records),
        "router_records": reference_records(reference_records_path),
    }
    if tdm_records is not None:
        references["tdm_records"] = reference_records(tdm_records)
    return references


def compare_numbers(
    actual_summary: str | Path, actual_records: str | Path,
    reference_summary: str | Path, reference_records: str | Path, *,
    output: str | Path | None = None, display_decimals: int = 2,
    profile: str | None = None, tdm_reference: str | Path | None = None,
    tdm_records: str | Path | None = None,
) -> dict[str, Any]:
    """Compare exact record endpoints and display-precision table cells."""
    actual_json, reference_json = load_json(actual_summary), load_json(reference_summary)
    references = _record_references(actual_records, reference_records, tdm_records)
    selected_profile = profile or "submitted"
    select = lambda arm, budget: (
        "router_records" if profile is None else router_gate_record_key(
            selected_profile, arm, budget,
        )
    )
    records = record_gate(current_records(actual_records), references, select)
    profile_result = None
    cell_reference, selection_reference = reference_json, reference_json
    if profile is not None:
        if tdm_reference is None:
            raise ValueError("tdm_reference: expected submitted verification JSON, got None")
        profile_result = router_profile_reference(
            profile, actual_json, reference_json, load_json(tdm_reference),
            display_decimals=display_decimals,
        )
        cell_reference = {"table": profile_result["table"]}
        if profile == "camera_ready":
            selection_reference = actual_json
    cells = cell_gate(
        actual_json, cell_reference, display_decimals, records,
        allow_boundary=profile == "submitted",
    )
    records_ok = records["status"] == "pass" or (
        profile == "submitted" and records["boundary_eligible"] and
        bool(cells["boundary_matches"]) and cells["status"] == "pass"
    )
    selection = selection_gate(actual_json, selection_reference)
    selection_ok = selection["status"] in {"pass", "not_applicable"}
    passed = records_ok and cells["status"] == "pass" and selection_ok
    report = {"schema_version": 1, "status": "pass" if passed else "fail",
              "records": records, "cells": cells, "selection": selection}
    if profile_result is not None:
        report.update({
            "profile": profile_result["profile"], "source_map": profile_result["source_map"],
            "differences_from_submitted": profile_result["differences_from_submitted"],
        })
    if output is not None:
        atomic_write(output, report, kind="json", mode="replace")
    return report


__all__ = ["compare_numbers"]
