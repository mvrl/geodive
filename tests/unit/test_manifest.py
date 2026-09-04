"""Test the populated publication manifest."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from geodive.io import sha256_file
from geodive.publication.config import load_report_config
from geodive.publication.assets import TABLE_FILES
from geodive.publication.publish import _asset_artifacts, _external_inputs
from tests.reference_inventory import require

ROOT = Path(__file__).parents[2]
SUBMITTED = ROOT / "paper/submitted"


def _producer_config(value: str) -> Path:
    relative = Path(value)
    if relative.parts[:1] == ("eval",):
        relative = Path("run", *relative.parts[1:])
    return ROOT / relative


def _assert_identity(path: Path, entry: dict) -> None:
    assert path.is_file()
    assert entry["bytes"] == path.stat().st_size
    assert entry["sha256"] == sha256_file(path)


def _submitted_path(value: str) -> Path:
    prefix = "results:paper/artifacts/"
    assert value.startswith(prefix)
    return SUBMITTED / value.removeprefix(prefix)


def test_manifest_declares_all_asset_ids_and_valid_configs() -> None:
    manifest = json.loads((SUBMITTED / "manifest.json").read_text())
    expected = (
        {f"M-F{index}" for index in range(1, 6)}
        | {f"M-T{index}" for index in range(1, 4)}
        | {f"S-F{index}" for index in range(1, 5)}
        | {f"S-T{index}" for index in range(1, 11)}
        | {f"S-P{index}" for index in range(1, 7)}
        | {f"U-{index}" for index in range(1, 6)}
    )
    assert manifest["schema_version"] == 1
    assert set(manifest["assets"]) == expected
    for entry in manifest["assets"].values():
        assert _producer_config(entry["producer"]["config"]).is_file()
        assert entry["artifacts"]
        for artifact in entry["artifacts"]:
            if artifact["external"]:
                assert artifact["path"].startswith("data:")
            else:
                path = _submitted_path(artifact["path"])
                _assert_identity(path, artifact)
            assert artifact["consumers"]
    assert manifest["external_inputs"]
    for source in manifest["external_inputs"]:
        assert source["required_profiles"]
        assert source["consumers"]
        assert source["path"].startswith("data:")
        if source["available"]:
            assert source["bytes"] > 0
            assert len(source["sha256"]) == 64
        else:
            assert source["required_profiles"] == ["camera_ready"]


@pytest.mark.reference
def test_manifest_available_external_inputs_match_reference_bundle(reference_root: Path) -> None:
    manifest = json.loads((SUBMITTED / "manifest.json").read_text())
    for source in manifest["external_inputs"]:
        if source["available"]:
            _assert_identity(require(reference_root, source["path"]), source)


def test_manifest_checksum_rejects_same_size_artifact_mutation(tmp_path: Path) -> None:
    manifest = json.loads((SUBMITTED / "manifest.json").read_text())
    entry = manifest["assets"]["M-T1"]["artifacts"][0]
    source = _submitted_path(entry["path"])
    payload = bytearray(source.read_bytes())
    payload[payload.index(b"67.4")] = ord("9")
    changed = tmp_path / source.name
    changed.write_bytes(payload)
    assert changed.stat().st_size == entry["bytes"]
    with pytest.raises(AssertionError):
        _assert_identity(changed, entry)


def test_submitted_manifest_ignores_camera_only_input_presence(tmp_path: Path) -> None:
    config = load_report_config(ROOT / "paper/configs/tables.yaml")
    exact_cap = tmp_path / "s_t9_exact_cap.json"
    paths = {"mechanism_exact_cap": exact_cap}
    absent = _external_inputs(config, paths)
    exact_cap.write_text("{}\n", encoding="utf-8")
    present = _external_inputs(config, paths)
    assert present == absent
    assert present == [{
        "name": "mechanism_exact_cap", "path": str(exact_cap), "available": False,
        "bytes": None, "sha256": None, "required_profiles": ["camera_ready"],
        "consumers": ["report", "verify"],
    }]


def test_figure_manifest_claims_only_renderer_consumed_custody_input() -> None:
    manifest = json.loads((SUBMITTED / "manifest.json").read_text())
    normalized = {
        "results:paper/artifacts/inputs/m_f3_pareto.json",
        "results:paper/artifacts/inputs/m_f4_qualitative.json",
        "results:paper/artifacts/inputs/m_f5_rerank.json",
        "results:paper/artifacts/inputs/s_f3_order_stats.json",
    }
    for asset in ("M-F3", "M-F4", "M-F5", "S-F3"):
        paths = {entry["path"] for entry in manifest["assets"][asset]["artifacts"]}
        assert not paths.intersection(normalized)
    paths = {entry["path"] for entry in manifest["assets"]["S-F4"]["artifacts"]}
    assert "results:paper/artifacts/inputs/s_f4_money_traversal.json" in paths


def test_manifest_covers_each_profile_reference_table() -> None:
    manifest = json.loads((SUBMITTED / "manifest.json").read_text())
    for asset, name in TABLE_FILES.items():
        paths = {entry["path"] for entry in manifest["assets"][asset]["artifacts"]}
        assert f"results:paper/artifacts/reference_tables/{name}.tex" in paths

    config = load_report_config(ROOT / "paper/configs/tables_camera_ready.yaml")
    paths = {
        entry["path"] for entry in _asset_artifacts("M-T1", SUBMITTED, {}, config)
    }
    assert any("reference_tables_camera_ready/tab_ablation_joint.tex" in path for path in paths)


def test_required_directory_input_rejects_an_empty_pattern(tmp_path: Path) -> None:
    config = load_report_config(ROOT / "paper/configs/tables.yaml")
    with pytest.raises(ValueError, match="bundle_inputs.rl_pointer: expected a match"):
        _external_inputs(config, {"rl_pointer": tmp_path})


def test_published_json_contains_no_machine_paths() -> None:
    paths = (
        SUBMITTED / "manifest.json",
        SUBMITTED / "PROVENANCE.json",
        SUBMITTED / "inputs/prose_controls.json",
    )
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "/" + "Users/" not in text
        assert "/" + "projects/" not in text


OPERATOR_NOTES = ("HANDOFF.md", "handoff/")


def test_tracked_files_contain_no_machine_paths() -> None:
    """Keep checkout-specific roots out of every tracked file that ships."""
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, check=True, capture_output=True,
    )
    for relative in result.stdout.decode("utf-8").split("\0"):
        path = ROOT / relative
        if not relative or not path.is_file() or relative.startswith(OPERATOR_NOTES):
            continue
        payload = path.read_bytes()
        assert b"/" + b"Users/" not in payload, relative
        assert b"/" + b"projects/" not in payload, relative
