"""Run the local paper-bundle verification profile and emit one gate report."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from geodive.config import config_to_dict
from geodive.io import (
    ArtifactInfo,
    atomic_write,
    resolve_portable_path,
    roots,
    sha256_file,
)
from geodive.publication.config import (
    VERIFY_CHECKS,
    ReportConfig,
    VerifyConfig,
    load_report_config,
)
from geodive.publication.aggregates import load_json, source_paths
from geodive.publication.provenance import UNRESOLVED_WAIVERS
from geodive.publication.tables import non_comment_text


def _check(name: str, status: str, **details: Any) -> dict[str, Any]:
    return {"name": name, "status": status, **details}


def _external_root_mounted(value: str, path_roots: Mapping[str, Path]) -> bool:
    name, separator, _relative = value.partition(":")
    if not separator or name != "data":
        return True
    root = path_roots[name]
    return root.is_dir() and next(root.iterdir(), None) is not None


def _identities(report: ReportConfig) -> dict[str, Any]:
    manifest = load_json(Path(report.output) / report.manifest)
    deployed = roots()
    path_roots = {"data": deployed.data, "results": deployed.results,
                  "repo": Path(__file__).parents[2]}
    failures, checked = [], 0
    if len(manifest.get("assets", {})) != 33:
        failures.append(f"asset count {len(manifest.get('assets', {}))}")
    if manifest.get("profile") != report.profile:
        failures.append(f"profile expected {report.profile}, got {manifest.get('profile')}")
    for asset, entry in manifest.get("assets", {}).items():
        artifacts = entry.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            failures.append(f"{asset}.artifacts: expected non-empty list, got {artifacts!r}")
            continue
        for artifact in artifacts:
            path = resolve_portable_path(artifact["path"], path_roots)
            if not path.is_file():
                if not artifact.get("external", False):
                    failures.append(f"{asset}: missing {path}")
            else:
                checked += 1
                if path.stat().st_size != artifact["bytes"] or sha256_file(path) != artifact["sha256"]:
                    failures.append(f"{asset}: identity mismatch {path}")
    for source in manifest.get("external_inputs", []):
        if not source.get("available", False):
            continue
        path = resolve_portable_path(source["path"], path_roots)
        if not path.is_file():
            if _external_root_mounted(source["path"], path_roots):
                failures.append(
                    f"external_inputs.{source.get('name')}: expected file, got missing {path}"
                )
            continue
        checked += 1
        if path.stat().st_size != source["bytes"] or sha256_file(path) != source["sha256"]:
            failures.append(f"external input identity mismatch {path}")
    if checked == 0:
        failures.append("identities.artifacts: expected at least one checked artifact, got 0")
    status = "pass" if not failures else "fail"
    return _check("identities", status, assets=len(manifest.get("assets", {})),
                  artifacts=checked, external_available=sum(
                      resolve_portable_path(source["path"], path_roots).is_file()
                      for source in manifest.get("external_inputs", [])
                  ), failures=failures)


def _cells(report: ReportConfig) -> dict[str, Any]:
    root = Path(report.output) / "ledgers"
    ledgers = {path.stem: load_json(path) for path in root.glob("*.json")}
    counts = {name: ledger["count"] for name, ledger in ledgers.items()}
    expected = {"m_t3": 45, "s_t1": 56, "s_t6": 20, "s_t7": 18,
                "s_t8": 93, "s_t9": 40, "s_t10": 35}
    failures = {name: counts.get(name) for name, count in expected.items() if counts.get(name) != count}
    missing = sorted(set(report.inline_ledgers).difference(counts))
    unexpected_ledgers = sorted(set(counts).difference(report.inline_ledgers))
    reference_root = Path(report.output) / report.reference_ledgers
    comparison = _ledger_changes(ledgers, reference_root)
    changes = comparison["changes"]
    unexpected = [row for row in changes if not row["expected_change"]]
    literal_mismatches = sorted({row["ledger"] for row in changes})
    passed = (comparison["compared"] > 0 and not failures and not missing and
              not unexpected_ledgers and not comparison["missing_references"] and
              not comparison["missing_actual"] and not unexpected)
    return _check("cells", "pass" if passed else "fail", counts=counts, expected=expected,
                  compared=comparison["compared"], failures=failures, missing=missing,
                  unexpected_ledgers=unexpected_ledgers,
                  missing_references=comparison["missing_references"],
                  missing_actual=comparison["missing_actual"],
                  literal_mismatches=literal_mismatches, changes=changes,
                  unexpected_changes=unexpected)


def _ledger_changes(
    ledgers: Mapping[str, Mapping[str, Any]], reference_root: Path,
) -> dict[str, Any]:
    reference_names = {path.stem for path in reference_root.glob("*.json")}
    actual_names = set(ledgers)
    rows, compared = [], 0
    for name in sorted(actual_names.intersection(reference_names)):
        submitted = load_json(reference_root / f"{name}.json").get("literals", {})
        current = ledgers[name].get("literals", {})
        for key in sorted(set(submitted).union(current)):
            if key in submitted and key in current:
                compared += 1
            if key in submitted and key in current and submitted[key] == current[key]:
                continue
            rows.append({"ledger": name, "field": key, "submitted": submitted.get(key),
                         "current": current.get(key), "tolerance": "exact display literal",
                         "expected_change": False})
    return {
        "changes": rows, "compared": compared,
        "missing_references": sorted(actual_names.difference(reference_names)),
        "missing_actual": sorted(reference_names.difference(actual_names)),
    }


def _tables(report: ReportConfig) -> dict[str, Any]:
    root, differences, compared = Path(report.output), {}, 0
    expected = {f"{name}.tex" for name in report.emitters}
    actual = {path.name for path in (root / "tables").glob("*.tex")}
    references = {path.name for path in (root / report.reference_tables).glob("*.tex")}
    for filename in sorted(expected.intersection(actual).intersection(references)):
        path = root / "tables" / filename
        reference = root / report.reference_tables / filename
        compared += 1
        current_text = non_comment_text(path.read_text(encoding="utf-8"))
        reference_text = non_comment_text(reference.read_text(encoding="utf-8"))
        if current_text != reference_text:
            differences[filename] = {"generated_sha256": sha256_file(path),
                                     "reference_sha256": sha256_file(reference)}
    allowed: set[str] = set()
    unexpected = sorted(differences)
    missing_actual = sorted(expected.difference(actual))
    missing_references = sorted(expected.difference(references))
    unexpected_actual = sorted(actual.difference(expected))
    unconfigured_references = sorted(references.difference(expected))
    passed = (compared > 0 and compared == len(report.emitters) and not unexpected and
              not missing_actual and not missing_references and not unexpected_actual and
              not unconfigured_references)
    return _check("tables", "pass" if passed else "fail", profile=report.profile,
                  compared=compared, non_comment_differences=differences,
                  expected_changes=sorted(set(differences).intersection(allowed)),
                  unexpected_changes=unexpected, missing_actual=missing_actual,
                  missing_references=missing_references,
                  unexpected_actual=unexpected_actual,
                  unconfigured_references=unconfigured_references)


def _figures(report: ReportConfig) -> dict[str, Any]:
    root = Path(report.output)
    references = sorted((root / "reference_figures").glob("*.pdf"))
    static = load_json(root / "static_manifest.json")
    repo_entries = [row for row in static["sources"] if row["location"] == "repo"]
    static_root = Path(static["static_root"])
    bad = [row["path"] for row in repo_entries
           if not (static_root / row["path"]).is_file() or
           sha256_file(static_root / row["path"]) != row["sha256"]]
    passed = len(references) == 9 and not bad
    return _check("figures", "pass" if passed else "fail", references=len(references),
                  static_checked=len(repo_entries), failures=bad)


def _camera_flags(report: ReportConfig) -> dict[str, Any]:
    provenance = load_json(Path(report.output) / report.provenance)
    declarations = provenance.get("camera_ready_flags", [])
    unresolved = provenance.get("unresolved", [])
    waived = {
        (waiver.asset, waiver.field)
        for waiver in UNRESOLVED_WAIVERS if report.profile in waiver.scope
    }
    unwaived = [
        row for row in unresolved
        if (row.get("asset"), row.get("field")) not in waived
    ]
    paths = source_paths(report)
    flags, invalid = [], []
    for row in declarations:
        source, kind = row.get("source"), row.get("source_kind")
        if kind == "builtin":
            available = source == "report.costs"
        elif source not in paths:
            available = False
            invalid.append(row.get("field"))
        elif kind == "directory":
            available = paths[source].is_dir()
        elif kind == "file":
            available = paths[source].is_file()
        else:
            available = False
            invalid.append(row.get("field"))
        flags.append({**row, "available": available})
    fields = [row.get("field") for row in declarations]
    snapshot_availability = [row.get("field") for row in declarations if "available" in row]
    unavailable = [row["field"] for row in flags if not row["available"]]
    ready = report.profile != "camera_ready" or not unavailable
    passed = (len(declarations) == 7 and len(set(fields)) == len(fields) and
              not snapshot_availability and not invalid and not unwaived and
              Path("README.md").is_file() and ready)
    return _check("camera_ready_flags", "pass" if passed else "fail",
                  active_profile=report.profile, flags=flags, unavailable=unavailable,
                  invalid=invalid, snapshot_availability=snapshot_availability,
                  unresolved=len(unresolved), unwaived=unwaived)


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_digest(root: Path) -> str:
    if not root.is_dir():
        raise ValueError(f"source_root: expected directory, got {root}")
    paths = sorted(root.rglob("*.py"))
    if not paths:
        raise ValueError(f"source_root: expected Python modules, got 0 under {root}")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _gate_identities(config: VerifyConfig, report: ReportConfig) -> dict[str, Any]:
    manifest = load_json(Path(report.output) / report.manifest)
    sources = manifest.get("external_inputs", [])
    return {
        "source_tree_sha256": _source_digest(Path(config.references["source_root"])),
        "lock_sha256": sha256_file(config.references["lock"]),
        "config_sha256": {"report": _digest(config_to_dict(report)),
                          "verify": _digest(config_to_dict(config))},
        "input_counts": {"external": len(sources),
                         "available": sum(bool(row.get("available")) for row in sources),
                         "assets": len(manifest.get("assets", {}))},
    }


SUMMARY_COUNTS = {
    "identities": lambda row: f"{row['artifacts']} artifacts",
    "cells": lambda row: f"{row['compared']} cells",
    "tables": lambda row: f"{row['compared']} tables",
    "figures": lambda row: f"{row['references']} figures",
    "camera_ready_flags": lambda row: f"{len(row['flags'])} camera-ready flags",
}


def _summary_line(profile: str, rows: list[dict[str, Any]]) -> str:
    """Describe a passing gate in one line, giving each check its own count.

    A failing gate raises and names what failed, so without this a reader who
    reproduced the paper correctly gets no output at all and cannot tell a gate
    that verified every cell from one that ran nothing. A check with no entry
    above still names itself rather than dropping out of the line.
    """
    parts = [SUMMARY_COUNTS.get(row["name"], lambda row: row["name"])(row) for row in rows]
    return f"{profile} profile verified: " + ", ".join(parts)


def run_verification(config: VerifyConfig, report: ReportConfig, mode: str) -> ArtifactInfo:
    """Run all mandatory local checks and write their combined status."""
    checks = {
        "identities": lambda: _identities(report),
        "cells": lambda: _cells(report), "tables": lambda: _tables(report),
        "figures": lambda: _figures(report), "camera_ready_flags": lambda: _camera_flags(report),
    }
    rows = [checks[name]() for name in VERIFY_CHECKS]
    failures = [row["name"] for row in rows if row["status"] != "pass"]
    payload = {"schema_version": 1, "profile": report.profile,
               "identities": _gate_identities(config, report),
               "status": "pass" if not failures else "fail", "failures": failures, "checks": rows}
    artifact = atomic_write(config.output, payload, kind="json", mode=mode)
    if failures:
        raise ValueError(f"numbers gate: expected pass, got failures {failures}")
    print(_summary_line(report.profile, rows))
    return artifact


def execute(config, mode: str) -> None:
    """Validate schemas and run the complete publication bundle gate."""
    if not isinstance(config, VerifyConfig):
        raise NotImplementedError(
            f"verify config: expected verify schema, got {type(config).__name__}"
        )
    report = load_report_config(config.report_config)
    if not isinstance(report, ReportConfig):
        raise ValueError(
            f"report config: expected report schema, got {type(report).__name__}"
        )
    run_verification(config, report, mode)


__all__ = ["execute", "run_verification"]
