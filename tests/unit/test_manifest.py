"""Test the populated publication manifest."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from geodive.io import resolve_portable_path

ROOT = Path(__file__).parents[2]


def test_manifest_declares_all_asset_ids_and_valid_configs() -> None:
    manifest = json.loads((ROOT / "paper/artifacts/manifest.json").read_text())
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
        assert (ROOT / entry["producer"]["config"]).is_file()
        assert entry["artifacts"]
        for artifact in entry["artifacts"]:
            if artifact["external"]:
                assert artifact["path"].startswith("data:")
            else:
                path = resolve_portable_path(artifact["path"], {"results": ROOT, "repo": ROOT})
                assert path.is_file()
                assert artifact["bytes"] == path.stat().st_size
            assert len(artifact["sha256"]) == 64
            assert artifact["consumers"]
    assert manifest["external_inputs"]
    for source in manifest["external_inputs"]:
        assert source["required_profiles"]
        assert source["consumers"]
        assert source["path"].startswith("data:")
        if source["available"]:
            assert source["bytes"] > 0
            assert len(source["sha256"]) == 64
            reference = os.environ.get("GEODIVE_REFERENCE_ROOT")
            if reference:
                assert resolve_portable_path(source["path"], {"data": reference}).is_file()
        else:
            assert source["required_profiles"] == ["camera_ready"]


def test_published_json_contains_no_machine_paths() -> None:
    paths = (
        ROOT / "paper/artifacts/manifest.json",
        ROOT / "paper/artifacts/PROVENANCE.json",
        ROOT / "paper/artifacts/inputs/prose_controls.json",
    )
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "/" + "Users/" not in text
        assert "/" + "projects/" not in text


def test_tracked_files_contain_no_machine_paths() -> None:
    """Keep checkout-specific roots out of every tracked text file."""
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, check=True, capture_output=True,
    )
    for relative in result.stdout.decode("utf-8").split("\0"):
        path = ROOT / relative
        if not relative or not path.is_file():
            continue
        payload = path.read_bytes()
        assert b"/" + b"Users/" not in payload, relative
        assert b"/" + b"projects/" not in payload, relative
