"""Test the populated publication manifest."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_manifest_declares_all_asset_ids_and_valid_configs() -> None:
    manifest = json.loads((ROOT / "paper_artifacts/manifest.json").read_text())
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
            path = Path(artifact["path"])
            assert path.is_file()
            assert artifact["bytes"] == path.stat().st_size
            assert len(artifact["sha256"]) == 64
            assert artifact["consumers"]
    assert manifest["external_inputs"]
    for source in manifest["external_inputs"]:
        assert source["required_profiles"]
        assert source["consumers"]
        if source["available"]:
            assert Path(source["path"]).is_file()
            assert source["bytes"] > 0
            assert len(source["sha256"]) == 64
        else:
            assert source["required_profiles"] == ["camera_ready"]
