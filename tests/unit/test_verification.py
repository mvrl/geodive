"""Test publication verification fails closed on empty comparisons."""

from __future__ import annotations

import dataclasses
import json
import types
from pathlib import Path

import numpy as np
import pytest

import geodive.publication.verification as verification
from geodive.publication.config import load_report_config, load_verify_config
from geodive.publication.figure_config import load_figure_config
from geodive.publication.sources import _camera_ready_flags
import tests.checks as record_checks
from tests.checks import ComparableRecords, cell_check, record_check, selection_check

ROOT = Path(__file__).parents[2]


def _report(tmp_path: Path):
    report = load_report_config(ROOT / "paper/configs/tables.yaml")
    return dataclasses.replace(report, output=str(tmp_path))


@pytest.mark.parametrize("count", [8, 9, 10])
def test_submitted_figures_check_only_reference_inventory(tmp_path: Path, monkeypatch, count: int) -> None:
    report = _report(tmp_path)
    references = tmp_path / "reference_figures"
    references.mkdir()
    for index in range(count):
        (references / f"figure_{index}.pdf").touch()
    monkeypatch.setattr(verification, "load_figure_config", lambda _path: pytest.fail("unexpected figure recipe read"))
    result = verification._figures(report)
    assert result == {"name": "figures", "status": "pass" if count == 9 else "fail", "references": count}
    assert verification._summary_line(report.profile, [result]) == f"submitted profile verified: {count} figures"


def _rendered_figures(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "outputs"))
    config = load_figure_config(ROOT / "paper/configs/figures.yaml")
    output = Path(config.output)
    output.mkdir(parents=True)
    figures = {}
    for asset in config.asset_ids:
        filename = verification.FIGURE_FILENAMES[asset]
        (output / filename).write_bytes(b"%PDF-1.4\n")
        figures[asset] = {"file": filename, "structural_score": config.render_tolerances.structural_minimum}
    path = output / "figure_manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "figures": figures}))
    report = dataclasses.replace(_report(tmp_path), profile="camera_ready")
    return report, config, path, figures


def test_rendered_figures_report_scores_and_read_recipe_minimum(tmp_path: Path, monkeypatch) -> None:
    report, config, path, figures = _rendered_figures(tmp_path, monkeypatch)
    result = verification._figures(report)
    assert result["status"] == "pass"
    assert result["rendered"] == 9
    assert result["structural_minimum"] == config.render_tolerances.structural_minimum
    assert result["structural_scores"] == {asset: row["structural_score"] for asset, row in figures.items()}
    assert verification._summary_line(report.profile, [result]) == "camera_ready profile verified: 9 rendered figures"
    recipe = tmp_path / "figures.yaml"
    recipe.write_text(
        (ROOT / "paper/configs/figures.yaml").read_text().replace("structural_minimum: 0.3", "structural_minimum: 0.75")
    )
    calls = []

    def load_recipe(source):
        calls.append(source)
        return load_figure_config(recipe)

    monkeypatch.setattr(verification, "load_figure_config", load_recipe)
    result = verification._figures(report)
    assert calls == [ROOT / "paper/configs/figures.yaml"]
    assert result["status"] == "fail"
    assert result["structural_minimum"] == 0.75
    assert len(result["failures"]) == 9
    for entry in figures.values():
        entry["structural_score"] = 0.75
    path.write_text(json.dumps({"figures": figures}))
    assert verification._figures(report)["status"] == "pass"


@pytest.mark.parametrize("asset", sorted(verification.FIGURE_FILENAMES))
def test_rendered_figures_require_every_configured_asset(tmp_path: Path, monkeypatch, asset: str) -> None:
    report, _config, path, figures = _rendered_figures(tmp_path, monkeypatch)
    del figures[asset]
    path.write_text(json.dumps({"figures": figures}))
    result = verification._figures(report)
    assert result["status"] == "fail"
    assert result["rendered"] == 8
    assert result["failures"] == [f"figure_manifest.figures.{asset}: expected mapping, got None"]


@pytest.mark.parametrize("score", [None, "0.9", True, float("nan"), float("inf"), -float("inf"), 0.299, 1.1])
def test_rendered_figures_reject_invalid_scores(tmp_path: Path, monkeypatch, score: object) -> None:
    report, _config, path, figures = _rendered_figures(tmp_path, monkeypatch)
    figures["m_f1"]["structural_score"] = score
    path.write_text(json.dumps({"figures": figures}))
    result = verification._figures(report)
    assert result["status"] == "fail"
    assert result["rendered"] == 8
    assert result["failures"] == [f"m_f1.structural_score: expected value in [0.3, 1], got {score!r}"]


@pytest.mark.parametrize("payload", [None, "{", "[]", "{}", '{"figures": []}', '{"figures": {"m_f1": []}}'])
def test_rendered_figures_reject_missing_or_malformed_manifest(
    tmp_path: Path, monkeypatch, payload: str | None
) -> None:
    report, _config, path, _figures = _rendered_figures(tmp_path, monkeypatch)
    if payload is None:
        path.unlink()
    else:
        path.write_text(payload)
    result = verification._figures(report)
    assert result["status"] == "fail"
    assert result["rendered"] == 0
    assert result["failures"]
    assert all("expected" in failure and "got" in failure for failure in result["failures"])


@pytest.mark.parametrize("missing_file", [False, True])
def test_rendered_figures_require_the_rendered_pdf(tmp_path: Path, monkeypatch, missing_file: bool) -> None:
    report, _config, path, figures = _rendered_figures(tmp_path, monkeypatch)
    if missing_file:
        (path.parent / figures["m_f1"]["file"]).unlink()
    else:
        figures["m_f1"]["file"] = "other.pdf"
        path.write_text(json.dumps({"figures": figures}))
    result = verification._figures(report)
    assert result["status"] == "fail"
    assert result["rendered"] == 8
    assert len(result["failures"]) == 1
    assert result["failures"][0].startswith("m_f1.file: expected")


def test_cell_check_rejects_empty_actual_and_reports_zero_compared() -> None:
    reference = {"table": {"cosine": {"5.0": {"reach": 50.0, "R@10": 40.0}}}}
    result = cell_check({"table": {}}, reference, 1)
    assert result["status"] == "fail"
    assert result["compared"] == 0
    assert result["mismatches"][0]["arm"] == "cosine"


def test_selection_check_rejects_missing_reference_counterpart() -> None:
    reference = {"selection": [{"seed": 0, "fold": 1, "arm": "sizeaware", "tau": 0.2}]}
    result = selection_check({"selection": []}, reference)
    assert result["status"] == "fail"
    assert result["compared"] == 0
    assert result["mismatches"][0]["reference"] == 0.2


def test_record_check_rejects_zero_actual_rows() -> None:
    records = ComparableRecords(
        *(
            np.asarray([], dtype=dtype)
            for dtype in (
                str,
                np.int64,
                np.int64,
                np.float64,
                np.int8,
                np.int64,
                np.int64,
                np.float64,
                str,
            )
        )
    )
    result = record_check(records, {"reference": records}, lambda _arm, _budget: "reference")
    assert result["status"] == "fail"
    assert result["expected"] == result["compared"] == 0


def test_head_comparison_rejects_zero_filtered_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(record_checks, "read_head_bundle", lambda _path: types.SimpleNamespace(heads=[]))
    result = record_checks.compare_head_records([], tmp_path / "unused.pt", ("sizeaware",))
    assert result["status"] == "fail"
    assert result["compared"] == 0
    assert not result["bit_exact"]


def test_cells_reject_missing_reference_ledgers(tmp_path: Path) -> None:
    report = _report(tmp_path)
    counts = {"m_t3": 45, "s_t1": 56, "s_t6": 20, "s_t7": 18, "s_t8": 93, "s_t9": 40, "s_t10": 35}
    (tmp_path / "ledgers").mkdir()
    (tmp_path / "reference_ledgers").mkdir()
    for name, count in counts.items():
        (tmp_path / "ledgers" / f"{name}.json").write_text(
            json.dumps({"count": count, "literals": {"cell": "1.0"}}),
            encoding="utf-8",
        )
    result = verification._cells(report)
    assert result["status"] == "fail"
    assert result["compared"] == 0
    assert result["missing_references"] == sorted(counts)


def test_identities_ignore_an_inactive_profile_input_that_exists(tmp_path: Path) -> None:
    report = _report(tmp_path)
    inactive = tmp_path / "inactive.json"
    inactive.write_text("{}\n", encoding="utf-8")
    artifact = tmp_path / "artifact.json"
    artifact.write_text("{}\n", encoding="utf-8")
    row = {
        "path": str(artifact),
        "bytes": artifact.stat().st_size,
        "sha256": verification.sha256_file(artifact),
    }
    assets = {f"asset-{index}": {"artifacts": [row]} for index in range(33)}
    (tmp_path / report.manifest).write_text(
        json.dumps(
            {
                "profile": "submitted",
                "assets": assets,
                "external_inputs": [
                    {
                        "path": str(inactive),
                        "available": False,
                        "bytes": None,
                        "sha256": None,
                    }
                ],
            }
        )
    )
    result = verification._artifact_identities(report)
    assert result["status"] == "pass"
    assert result["artifacts"] == 33


@pytest.mark.parametrize("artifacts", [None, {}, []])
def test_identities_reject_missing_or_empty_asset_artifacts(
    tmp_path: Path,
    artifacts: object,
) -> None:
    report = _report(tmp_path)
    assets = {f"asset-{index}": {"artifacts": artifacts} for index in range(33)}
    (tmp_path / report.manifest).write_text(
        json.dumps(
            {
                "profile": "submitted",
                "assets": assets,
                "external_inputs": [],
            }
        )
    )
    result = verification._artifact_identities(report)
    assert result["status"] == "fail"
    assert result["artifacts"] == 0
    assert "identities.artifacts: expected at least one checked artifact, got 0" in result["failures"]


def test_identities_reject_declared_available_external_input_that_vanished(
    tmp_path: Path,
) -> None:
    report = _report(tmp_path)
    artifact = tmp_path / "artifact.json"
    artifact.write_text("{}\n", encoding="utf-8")
    row = {
        "path": str(artifact),
        "bytes": artifact.stat().st_size,
        "sha256": verification.sha256_file(artifact),
    }
    assets = {f"asset-{index}": {"artifacts": [row]} for index in range(33)}
    (tmp_path / report.manifest).write_text(
        json.dumps(
            {
                "profile": "submitted",
                "assets": assets,
                "external_inputs": [
                    {
                        "name": "vanished",
                        "path": str(tmp_path / "vanished.json"),
                        "available": True,
                        "bytes": 3,
                        "sha256": "0" * 64,
                    }
                ],
            }
        )
    )
    result = verification._artifact_identities(report)
    assert result["status"] == "fail"
    assert result["artifacts"] == 33
    assert result["failures"] == [f"external_inputs.vanished: expected file, got missing {tmp_path / 'vanished.json'}"]


def test_identities_allow_an_entirely_unmounted_external_bundle(tmp_path: Path) -> None:
    report = _report(tmp_path)
    artifact = tmp_path / "artifact.json"
    artifact.write_text("{}\n", encoding="utf-8")
    row = {
        "path": str(artifact),
        "bytes": artifact.stat().st_size,
        "sha256": verification.sha256_file(artifact),
    }
    assets = {f"asset-{index}": {"artifacts": [row]} for index in range(33)}
    (tmp_path / report.manifest).write_text(
        json.dumps(
            {
                "profile": "submitted",
                "assets": assets,
                "external_inputs": [
                    {
                        "name": "unmounted",
                        "path": "data:results_pull/missing.json",
                        "available": True,
                        "bytes": 3,
                        "sha256": "0" * 64,
                    }
                ],
            }
        )
    )
    result = verification._artifact_identities(report)
    assert result["status"] == "pass"
    assert result["artifacts"] == 33


def test_identities_reject_a_snapshot_from_another_profile(tmp_path: Path) -> None:
    report = _report(tmp_path)
    assets = {f"asset-{index}": {"artifacts": []} for index in range(33)}
    (tmp_path / report.manifest).write_text(
        json.dumps(
            {
                "profile": "camera_ready",
                "assets": assets,
                "external_inputs": [],
            }
        )
    )
    result = verification._artifact_identities(report)
    assert result["status"] == "fail"
    assert "profile expected submitted, got camera_ready" in result["failures"]


def test_verify_runner_passes_the_cli_write_mode_through(monkeypatch) -> None:
    config = load_verify_config(ROOT / "paper/configs/verify.yaml")
    report = load_report_config(ROOT / "paper/configs/tables.yaml")
    calls = []
    monkeypatch.setattr(verification, "load_report_config", lambda _path: report)
    monkeypatch.setattr(
        verification,
        "run_verification",
        lambda actual_config, actual_report, mode: calls.append((actual_config, actual_report, mode)),
    )
    verification.execute(config, "error")
    assert calls == [(config, report, "error")]


def test_tables_reject_empty_actual_directory(tmp_path: Path) -> None:
    report = dataclasses.replace(
        _report(tmp_path),
        emitters=("tab_ablation_joint",),
        reference_tables="references",
    )
    (tmp_path / "tables").mkdir()
    (tmp_path / "references").mkdir()
    (tmp_path / "references/tab_ablation_joint.tex").write_text("reference\n", encoding="utf-8")
    result = verification._tables(report)
    assert result["status"] == "fail"
    assert result["compared"] == 0
    assert result["missing_actual"] == ["tab_ablation_joint.tex"]


def test_camera_ready_tables_allow_the_profile_controlled_ablation(tmp_path: Path) -> None:
    frozen = ROOT / "paper/submitted/reference_tables_camera_ready/tab_ablation_joint.tex"
    report = dataclasses.replace(
        _report(tmp_path),
        profile="camera_ready",
        emitters=("tab_ablation_joint",),
        reference_tables="reference_tables_camera_ready",
    )
    (tmp_path / "tables").mkdir()
    (tmp_path / report.reference_tables).mkdir()
    text = frozen.read_text(encoding="utf-8")
    (tmp_path / "tables/tab_ablation_joint.tex").write_text(text, encoding="utf-8")
    (tmp_path / report.reference_tables / "tab_ablation_joint.tex").write_text(
        text,
        encoding="utf-8",
    )
    result = verification._tables(report)
    assert result["status"] == "pass"
    assert result["expected_changes"] == []

    (tmp_path / "tables/tab_ablation_joint.tex").write_text(
        text.replace("Estimator", "tampered", 1),
        encoding="utf-8",
    )
    changed = verification._tables(report)
    assert changed["status"] == "fail"
    assert changed["unexpected_changes"] == ["tab_ablation_joint.tex"]


def test_camera_ready_ledgers_require_the_frozen_profile_reference(tmp_path: Path) -> None:
    frozen = json.loads((ROOT / "paper/submitted/reference_ledgers_camera_ready/s_t9.json").read_text(encoding="utf-8"))
    (tmp_path / "s_t9.json").write_text(
        json.dumps(frozen),
        encoding="utf-8",
    )
    matching = verification._ledger_changes(
        {"s_t9": frozen},
        tmp_path,
    )
    assert matching["changes"] == []

    frozen["literals"][next(iter(frozen["literals"]))] = "999.9"
    changed = verification._ledger_changes(
        {"s_t9": frozen},
        tmp_path,
    )
    assert changed["changes"]
    assert not any(row["expected_change"] for row in changed["changes"])


def test_source_digest_rejects_missing_and_empty_source_roots(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="source_root: expected directory"):
        verification._source_digest(tmp_path / "missing")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="source_root: expected Python modules"):
        verification._source_digest(empty)


def test_camera_flag_snapshot_excludes_machine_availability() -> None:
    flags = _camera_ready_flags()
    assert len(flags) == 7
    assert all("available" not in row for row in flags)
    assert {row["source_kind"] for row in flags} == {"builtin", "directory", "file"}


def test_camera_flags_resolve_availability_at_verification_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = dataclasses.replace(_report(tmp_path), profile="camera_ready")
    (tmp_path / report.sources).write_text(
        json.dumps(
            {
                "camera_ready_flags": _camera_ready_flags(),
            }
        )
    )
    paths = {
        "rl_pointer": tmp_path / "rl_pointer",
        "encoders": tmp_path / "encoders",
        "router_records": tmp_path / "router.records.npz",
        "mechanism_exact_cap": tmp_path / "s_t9_exact_cap.json",
        "exhaustive_maxsim": tmp_path / "exhaustive_maxsim.json",
        "text_results": tmp_path / "text_results",
    }
    for name in ("rl_pointer", "encoders", "text_results"):
        paths[name].mkdir()
    for name in ("router_records", "exhaustive_maxsim"):
        paths[name].touch()
    monkeypatch.setattr(verification, "source_paths", lambda _report: paths)
    monkeypatch.chdir(ROOT)

    missing = verification._camera_flags(report)
    assert missing["status"] == "fail"
    assert missing["unavailable"] == ["s_t9.reference_cap"]

    paths["mechanism_exact_cap"].touch()
    ready = verification._camera_flags(report)
    assert ready["status"] == "pass"
    assert all(row["available"] for row in ready["flags"])


def test_a_required_check_may_not_end_as_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A required check that reports skip must fail the overall verification."""
    report = _report(tmp_path)
    config = load_verify_config(ROOT / "paper/configs/verify.yaml")
    config = dataclasses.replace(config, output=str(tmp_path / "report.json"))
    for name in ("_artifact_identities", "_cells", "_tables", "_figures", "_camera_flags"):
        monkeypatch.setattr(
            verification,
            name,
            lambda *args, _name=name: {
                "name": _name,
                "status": "pass",
            },
        )
    monkeypatch.setattr(verification, "_identities", lambda *_args: {})
    monkeypatch.setattr(
        verification,
        "_cells",
        lambda *_args: {
            "name": "cells",
            "status": "skip",
            "reason": "deliberately skipped",
        },
    )
    with pytest.raises(ValueError, match="failures.*cells"):
        verification.run_verification(config, report, "replace")
    payload = json.loads((tmp_path / "report.json").read_text())
    assert payload["status"] == "fail"
