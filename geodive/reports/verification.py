"""Run the local paper-bundle verification profile and emit one gate report."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from geodive.config import config_to_dict
from geodive.io import (
    ArtifactInfo,
    artifact_sibling,
    atomic_write,
    portable_path,
    resolve_portable_path,
    roots,
    sha256_file,
)
from geodive.report_config import ReportConfig, VerifyConfig
from geodive.reports.aggregates import load_json, load_records, source_paths
from geodive.reports.tables import non_comment_text


def _check(name: str, status: str, **details: Any) -> dict[str, Any]:
    return {"name": name, "status": status, **details}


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
        for artifact in entry.get("artifacts", []):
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
            continue
        checked += 1
        if path.stat().st_size != source["bytes"] or sha256_file(path) != source["sha256"]:
            failures.append(f"external input identity mismatch {path}")
    status = "pass" if not failures else "fail"
    return _check("identities", status, assets=len(manifest.get("assets", {})),
                  artifacts=checked, external_available=sum(
                      resolve_portable_path(source["path"], path_roots).is_file()
                      for source in manifest.get("external_inputs", [])
                  ), failures=failures)


def _cache(report: ReportConfig) -> dict[str, Any]:
    path = source_paths(report)["bound_cache"]
    with np.load(path, allow_pickle=False) as archive:
        shapes = {key: list(np.asarray(archive[key]).shape) for key in archive.files}
    expected = {"node_emb": [20608, 1024], "query_emb": [5000, 1024],
                "gt": [5000], "size_fracs": [5000], "gap": [15365]}
    failures = {key: shapes.get(key) for key, shape in expected.items() if shapes.get(key) != shape}
    deployed = roots()
    path_roots = {"data": deployed.data, "results": deployed.results,
                  "repo": Path(__file__).parents[2]}
    return _check("cache", "pass" if not failures else "fail",
                  path=portable_path(path, path_roots),
                  expected=expected, failures=failures)


def _determinism(report: ReportConfig) -> dict[str, Any]:
    root = Path(report.output) / "inputs"
    pointer, policies = load_json(root / "m_f3_pareto.json"), load_json(root / "s_t8_policies.json")
    reference = load_json(source_paths(report)["policy_pairs"])["paired"]
    boots = [cell["paired"].get("n_boot") for rows in policies["rows"].values()
             for cell in rows.values()]
    mismatches = []
    for arm, budgets in policies["rows"].items():
        for budget, cell in budgets.items():
            for field in ("delta", "ci_lo", "ci_hi"):
                if round(float(cell["paired"][field]), 2) != round(float(reference[arm][budget][field]), 2):
                    mismatches.append(f"{arm}.{budget}.{field}")
    valid = pointer["pointer"] and all(value == 1000 for value in boots) and not mismatches
    return _check("determinism", "pass" if valid else "fail", bootstrap_draws=sorted(set(boots)),
                  seed=report.run_seed, pointer_cells=pointer["pointer"] and 9,
                  paired_reference_mismatches=mismatches)


def _records(report: ReportConfig) -> dict[str, Any]:
    paths = source_paths(report)
    names = ("router_records", "budget_records", "adaptive_records", "mechanism_records")
    counts, failures = {}, []
    for name in names:
        try:
            if name == "adaptive_records":
                with np.load(paths[name], allow_pickle=False) as archive:
                    required = {"arms", "seed", "query", "site", "arm", "enc", "reached", "rank", "margin"}
                    if not required.issubset(archive.files):
                        raise ValueError("adaptive records: expected scalar schema, got missing")
                    counts[name] = len(archive["query"])
                    zero_rank = np.any(np.asarray(archive["rank"]) == 0)
            else:
                records = load_records(paths[name])
                counts[name] = len(records["query"])
                zero_rank = np.any(np.asarray(records["rank"]) == 0)
            if counts[name] == 0 or zero_rank:
                failures.append(name)
        except ValueError:
            failures.append(name)
    return _check("records", "pass" if not failures else "fail", counts=counts, failures=failures)


def _closure(report: ReportConfig) -> dict[str, Any]:
    closure = load_json(source_paths(report)["closure"])
    passed = closure.get("status") == "COMPLETE" and closure.get("verdict") == "EQUAL"
    return _check("full_budget_closure", "pass" if passed else "fail",
                  source_status=closure.get("status"), verdict=closure.get("verdict"))


def _endpoint_cell(records: Mapping[str, Any], arm: str, budget: float) -> dict[str, float]:
    arm_id = records["arms"].index(arm)
    mask = (records["arm"] == arm_id) & np.isclose(records["budget"], budget)
    rank, reached = records["rank"][mask], records["reached"][mask].astype(bool)
    return {"reach": 100 * float(reached.mean()),
            **{f"R@{k}": 100 * float((rank <= k).mean()) for k in (1, 5, 10)}}


def _endpoints(report: ReportConfig) -> dict[str, Any]:
    paths = source_paths(report)
    visited, canonical = load_records(paths["router_visited"]), load_records(paths["router_records"])
    target_arm = visited["arms"][0]
    left = _endpoint_rows(visited, target_arm)
    right = _endpoint_rows(canonical, target_arm)
    keys = ("seed", "query", "site", "budget", "reached", "rank")
    mismatches = [name for name in keys if not np.array_equal(left[name], right[name])]
    return _check("endpoints", "pass" if not mismatches else "fail", arm=target_arm,
                  compared=len(left["query"]), fields=list(keys), mismatches=mismatches)


def _endpoint_rows(records: Mapping[str, Any], arm: str) -> dict[str, np.ndarray]:
    arm_id = records["arms"].index(arm)
    index = np.flatnonzero(np.asarray(records["arm"]) == arm_id)
    order = np.lexsort((records["query"][index], records["seed"][index], records["budget"][index]))
    selected = index[order]
    return {name: np.asarray(records[name])[selected]
            for name in ("seed", "query", "site", "budget", "reached", "rank")}


def _rerank_metrics(rank: np.ndarray, reached: np.ndarray) -> dict[str, float | int]:
    return {**{f"R@{k}": round(100 * float((rank <= k).mean()), 2) for k in (1, 5, 10)},
            "n": len(rank), "reach": round(100 * float(reached.mean()), 2)}


def _rerank(report: ReportConfig) -> dict[str, Any]:
    paths = source_paths(report)
    summary = load_json(paths["adaptive_maxsim"])["table"]
    with np.load(artifact_sibling(paths["adaptive_maxsim"], ".records.npz"), allow_pickle=False) as archive:
        selected = np.asarray(archive["selected_by_validation"]).astype(bool)
        arms, arm_ids = [str(value) for value in archive["arms"]], np.asarray(archive["arm"])
        rows, keys = [], set()
        for arm_id, arm in enumerate(arms):
            mask = selected & (arm_ids == arm_id)
            for ranker, column in (("plain", "plain_rank"), ("maxsim", "maxsim_rank")):
                rank, reached = np.asarray(archive[column])[mask], np.asarray(archive["reached"])[mask]
                actual = _rerank_metrics(rank, reached)
                expected = {**summary[arm][ranker], "reach": summary[arm]["reach"]}
                match = all(round(float(actual[name]), 2) == round(float(expected[name]), 2)
                            for name in actual)
                rows.append({"arm": arm, "ranker": ranker, "match": match, "metrics": actual})
                keys.update((int(seed), int(query), arm, ranker) for seed, query in
                            zip(np.asarray(archive["seed"])[mask], np.asarray(archive["query"])[mask]))
    expected_keys = sum(int(row["metrics"]["n"]) for row in rows)
    passed = all(row["match"] for row in rows) and len(keys) == expected_keys
    return _check("rerank", "pass" if passed else "fail", ranker_aware=True,
                  unique_keys=len(keys), expected_keys=expected_keys, rows=rows)


def _cells(report: ReportConfig) -> dict[str, Any]:
    root = Path(report.output) / "ledgers"
    ledgers = {path.stem: load_json(path) for path in root.glob("*.json")}
    counts = {name: ledger["count"] for name, ledger in ledgers.items()}
    expected = {"m_t3": 45, "s_t1": 56, "s_t6": 20, "s_t7": 18,
                "s_t8": 93, "s_t9": 40, "s_t10": 35}
    failures = {name: counts.get(name) for name, count in expected.items() if counts.get(name) != count}
    missing = sorted(set(report.inline_ledgers).difference(counts))
    unexpected_ledgers = sorted(set(counts).difference(report.inline_ledgers))
    reference_root = Path(report.output) / "reference_ledgers"
    comparison = _ledger_changes(ledgers, reference_root, report.profile)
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
    ledgers: Mapping[str, Mapping[str, Any]], reference_root: Path, profile: str,
) -> dict[str, Any]:
    allowed = {"s_t9"} if profile == "camera_ready" else set()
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
                         "expected_change": name in allowed})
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
    allowed = {"supp_tab_encoders.tex", "supp_tab_strata.tex", "supp_tab_main_full.tex",
               "tab_ablation_joint.tex", "tab_rerank.tex"} if report.profile == "camera_ready" else set()
    unexpected = sorted(set(differences).difference(allowed))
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
              not snapshot_availability and not invalid and Path("README.md").is_file() and ready)
    return _check("camera_ready_flags", "pass" if passed else "fail",
                  active_profile=report.profile, flags=flags, unavailable=unavailable,
                  invalid=invalid, snapshot_availability=snapshot_availability)


def _repository(verify: VerifyConfig) -> dict[str, Any]:
    root = Path(verify.references["source_root"])
    failures, modules, functions = [], 0, 0
    for path in root.rglob("*.py"):
        lines, tree = path.read_text(encoding="utf-8").splitlines(), ast.parse(path.read_text(encoding="utf-8"))
        modules += 1
        if len(lines) > 600:
            failures.append(f"{path}: {len(lines)} lines")
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions += 1
                if node.end_lineno and node.end_lineno - node.lineno + 1 > 60:
                    failures.append(f"{path}:{node.lineno}: function {node.name}")
    lock_ok = Path(verify.references["lock"]).is_file()
    if not lock_ok:
        failures.append("lock missing")
    return _check("repository", "pass" if not failures else "fail", modules=modules,
                  functions=functions, lock=lock_ok, failures=failures)


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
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
    "repository": lambda row: f"{row['modules']} modules",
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
        "repository": lambda: _repository(config),
    }
    rows = [checks[name]() for name in config.required_checks]
    failures = [row["name"] for row in rows if row["status"] != "pass"]
    payload = {"schema_version": 1, "profile": config.profile,
               "identities": _gate_identities(config, report),
               "status": "pass" if not failures else "fail", "failures": failures, "checks": rows}
    artifact = atomic_write(config.output, payload, kind="json", mode=mode)
    if failures:
        raise ValueError(f"numbers gate: expected pass, got failures {failures}")
    print(_summary_line(config.profile, rows))
    return artifact


__all__ = ["run_verification"]
