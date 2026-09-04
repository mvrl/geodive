"""Test deterministic construction of the small shareable tree."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).parents[2]
SCRIPTS = {
    "train/export.py": "train/export.yaml",
    "train/train.py": "train/config_smoke.yaml",
    "run/cache.py": "run/configs/cache_smoke.yaml",
    "run/compare.py": "run/configs/compare_baselines.yaml",
    "run/descent.py": "run/configs/descent_router.yaml",
    "run/fit.py": "run/configs/fit_smoke.yaml",
    "run/rerank.py": "run/configs/rerank_canonical.yaml",
    "paper/figures.py": "paper/configs/figures.yaml",
    "paper/qualitative.py": "paper/configs/qualitative.yaml",
    "paper/tables.py": "paper/configs/tables.yaml",
    "paper/verify.py": "paper/configs/verify.yaml",
}


def _environment(target: Path) -> dict[str, str]:
    environment = dict(os.environ)
    environment.update({
        "GEODIVE_DATA_ROOT": str(target / "data"),
        "GEODIVE_CKPT_ROOT": str(target / "checkpoints"),
        "GEODIVE_RESULTS_ROOT": str(target / "results"),
    })
    return environment


def test_strip_list_names_existing_safe_paths() -> None:
    lines = (ROOT / "tools/shareable_strip.txt").read_text(encoding="utf-8").splitlines()
    values = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    assert len(values) == len(set(values))
    for value in values:
        path = Path(value)
        assert not path.is_absolute() and ".." not in path.parts
        assert (ROOT / path).exists(), value


def test_stripped_tree_imports_and_every_script_dry_runs(tmp_path: Path) -> None:
    target = tmp_path / "shareable"
    subprocess.run(
        [sys.executable, str(ROOT / "tools/make_shareable.py"), str(target)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    environment = _environment(target)
    (target / "data").mkdir()
    (target / "results/paper").mkdir(parents=True)
    shutil.copytree(target / "paper/submitted", target / "results/paper/artifacts")
    subprocess.run(
        [sys.executable, "-c", "import geodive"], cwd=target,
        env=environment, check=True, capture_output=True, text=True,
    )
    discovered = {str(path.relative_to(target)) for folder in ("train", "run", "paper")
                  for path in (target / folder).glob("*.py")}
    assert discovered == set(SCRIPTS)
    for script, config in SCRIPTS.items():
        result = subprocess.run(
            [sys.executable, script, "--config", config, "--dry-run"],
            cwd=target, env=environment, check=True, capture_output=True, text=True,
        )
        assert f'"script": "{script}"' in result.stdout
    gate = subprocess.run(
        [sys.executable, "paper/verify.py", "--config", "paper/configs/verify.yaml",
         "--output", str(target / "results/gate.json")],
        cwd=target, env=environment, check=True, capture_output=True, text=True,
    )
    assert "submitted profile verified: 62 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags" in gate.stdout
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_smoke.py"],
        cwd=target, env=environment, check=True, capture_output=True, text=True,
    )


def test_untracked_files_never_enter_the_shareable_tree(tmp_path) -> None:
    """An untracked source file stays untouched and out of the built tree."""
    source = tmp_path / "source"
    subprocess.run(
        ["git", "clone", "--quiet", "--shared", "--no-tags", str(ROOT), str(source)],
        check=True, capture_output=True, text=True,
    )
    probe = source / f"untracked_shareable_probe_{tmp_path.name}.txt"
    probe_content = b"local material\n"
    probe.write_bytes(probe_content)
    status = subprocess.run(
        ["git", "status", "--short", "--untracked-files=all", "--", probe.name],
        cwd=source, check=True, capture_output=True, text=True,
    )
    assert status.stdout == f"?? {probe.name}\n"

    target = tmp_path / "shareable"
    subprocess.run(
        [sys.executable, str(source / "tools/make_shareable.py"), str(target)],
        cwd=source, check=True, capture_output=True, text=True,
    )
    assert probe.read_bytes() == probe_content
    assert not (target / probe.name).exists()


def test_the_strip_never_removes_an_artifact_the_gate_verifies() -> None:
    """Every manifest-listed artifact must survive into the shareable tree.

    The shareable branches ship the publication gate as their reproduction check,
    so a strip entry that removes an artifact the manifest names would leave a
    published tree failing its own documented verification. The gate checks two
    ledgers, so both are walked: the artifact manifest and the static-source
    manifest, whose repo-located rows the figure check reads from disk.
    """
    import json

    lines = (ROOT / "tools/shareable_strip.txt").read_text(encoding="utf-8").splitlines()
    stripped = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    manifest = json.loads((ROOT / "paper/submitted/manifest.json").read_text(encoding="utf-8"))
    static = json.loads((ROOT / "paper/submitted/static_manifest.json").read_text(encoding="utf-8"))

    verified: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            path = node.get("path")
            if isinstance(path, str) and path.startswith("results:"):
                output_path = path.split(":", 1)[1]
                prefix = "paper/artifacts/"
                assert output_path.startswith(prefix)
                verified.add(f"paper/submitted/{output_path.removeprefix(prefix)}")
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(manifest)
    assert verified, "manifest names no verified artifacts"
    static_root = static["static_root"]
    verified.update(f"{static_root}/{entry['path']}" for entry in static["sources"]
                    if entry["location"] == "repo")

    removed = sorted(
        artifact for artifact in verified
        for entry in stripped
        if artifact == entry or artifact.startswith(f"{entry}/")
    )
    assert not removed, f"strip list removes gate-verified artifacts: {removed}"


def test_marked_development_sections_leave_the_shareable_tree(tmp_path: Path) -> None:
    """Documents in the shareable tree must not cite paths the strip removed."""
    target = tmp_path / "shareable"
    subprocess.run(
        [sys.executable, str(ROOT / "tools/make_shareable.py"), str(target)],
        check=True, capture_output=True,
    )
    for document in target.rglob("*"):
        if not document.is_file() or document.suffix not in {".md", ".example"}:
            continue
        body = document.read_text(encoding="utf-8")
        relative = document.relative_to(target)
        assert "dev-only" not in body, f"{relative} still carries a marker"
        for removed in ("tests/unit", "tests/smoke", "tests/integration",
                        "tools/freeze_resolved_configs.py"):
            assert removed not in body, f"{relative} cites stripped path {removed}"

    environment = (target / ".env.example").read_text(encoding="utf-8")
    for test_only in ("GEODIVE_REFERENCE_ROOT", "GEODIVE_TEXT_REFERENCE_ROOT"):
        assert test_only not in environment, f"env example keeps test-only {test_only}"


def test_unbalanced_development_markers_are_rejected() -> None:
    """An unclosed marker must fail the build rather than publish dev-only text."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        from make_shareable import DEV_ONLY_END, DEV_ONLY_START, drop_dev_only
    finally:
        sys.path.pop(0)

    import pytest

    for opener, closer in (
        (f"<!-- {DEV_ONLY_START} -->", f"<!-- {DEV_ONLY_END} -->"),
        (f"# {DEV_ONLY_START}", f"# {DEV_ONLY_END}"),
    ):
        kept = f"before\n{opener}\nhidden\n{closer}\nafter\n"
        result = drop_dev_only(kept, Path("doc.md"))
        assert "hidden" not in result
        assert result == "before\nafter\n"

    with pytest.raises(ValueError, match="closing dev-only marker"):
        drop_dev_only(f"a\n# {DEV_ONLY_START}\nb\n", Path("doc.md"))
    with pytest.raises(ValueError, match="open dev-only block"):
        drop_dev_only(f"a\n# {DEV_ONLY_END}\n", Path("doc.md"))
    with pytest.raises(ValueError, match="nested dev-only marker"):
        drop_dev_only(f"# {DEV_ONLY_START}\n# {DEV_ONLY_START}\n# {DEV_ONLY_END}\n", Path("doc.md"))


def test_the_camera_ready_tree_publishes_the_camera_ready_profile(tmp_path: Path) -> None:
    """A camera-ready tree names one profile, under the documented config names."""
    sys.path.insert(0, str(ROOT / "tools"))
    from make_shareable import build_shareable

    destination = build_shareable(tmp_path / "tree", profile="camera_ready")
    for name in ("tables", "verify"):
        assert not (destination / f"paper/configs/{name}_camera_ready.yaml").exists()
    tables = (destination / "paper/configs/tables.yaml").read_text(encoding="utf-8")
    verify = (destination / "paper/configs/verify.yaml").read_text(encoding="utf-8")
    assert "profile: camera_ready" in tables
    assert "profile:" not in verify
    assert "_camera_ready.yaml" not in tables
    assert "_camera_ready.yaml" not in verify
    assert "report_config: paper/configs/tables.yaml" in (
        destination / "paper/configs/verify.yaml"
    ).read_text(encoding="utf-8")


def test_the_submitted_tree_keeps_both_profiles_addressable(tmp_path: Path) -> None:
    """Stripping without a profile leaves the development default untouched."""
    sys.path.insert(0, str(ROOT / "tools"))
    from make_shareable import build_shareable

    destination = build_shareable(tmp_path / "tree")
    assert (destination / "paper/configs/tables_camera_ready.yaml").is_file()
    assert "profile: submitted" in (
        destination / "paper/configs/tables.yaml"
    ).read_text(encoding="utf-8")
