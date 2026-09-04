"""Test profile-specific shareable contents and retained documentation."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import tools.make_shareable as shareable_builder
from tools.make_shareable import (
    COMMON_PROFILE_STRIP,
    SUBMITTED_PROFILE_STRIP,
    build_shareable,
)

ROOT = Path(__file__).parents[2]
OPERATOR_PATHS = ("CLAUDE.md",)
PAPER_ID = re.compile(r"\b[MS]-[TF]\d+\b")
PAPER_PATH = re.compile(r"paper/[A-Za-z0-9_.*-]+(?:/[A-Za-z0-9_.*-]+)*")
YAML_TOKEN = re.compile(r"`([^`\n]+\.ya?ml)`")
PROCESS_WORDS = re.compile(
    r"\b(legacy|historical\w*|formerly|previously|deprecat\w*|obsolete|superseded|archival"
    r"|ruling\w*|handoff|boundeo|compatibility|no longer|kept for|retained (?:for|so)"
    r"|old name|original (?:path|module)|dev-only)\b",
    re.IGNORECASE,
)
SUBMITTED_ONLY_WORDS = re.compile(r"\b(smoke|camera.ready|submitted)\b", re.IGNORECASE)
DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")
TEXT_SUFFIXES = {"", ".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".example", ".sbatch", ".sh", ".json"}
VOCABULARY_EXEMPT = ("paper/submitted/", "LICENSE", "uv.lock")
# The results bundle directory is an identity recorded inside the frozen provenance.
BUNDLE_DIRECTORIES = ("unified_2026-08-28",)


def _yaml_issues(tree: Path) -> list[str]:
    issues = []
    for document in tree.rglob("*.md"):
        for number, line in enumerate(document.read_text(encoding="utf-8").splitlines(), 1):
            for token in YAML_TOKEN.findall(line):
                if "*" in token:
                    continue
                candidates = (
                    tree / token,
                    tree / "run/configs" / token,
                    tree / "paper/configs" / token,
                    tree / "train" / token,
                )
                if not any(path.is_file() for path in candidates):
                    relative = document.relative_to(tree)
                    issues.append(f"{relative}:{number}: absent config {token}")
    return issues


def _submitted_readme_issues(tree: Path) -> list[str]:
    issues = _yaml_issues(tree)
    readme = tree / "README.md"
    for number, line in enumerate(readme.read_text(encoding="utf-8").splitlines(), 1):
        for paper_id in PAPER_ID.findall(line):
            issues.append(f"README.md:{number}: paper id {paper_id}")
        for path in PAPER_PATH.findall(line):
            issues.append(f"README.md:{number}: paper path {path}")
    return issues


def test_the_camera_ready_tree_names_no_absent_config(tmp_path: Path) -> None:
    destination = build_shareable(tmp_path / "tree", profile="camera_ready")
    assert not _yaml_issues(destination)
    for document in destination.rglob("*.md"):
        relative = document.relative_to(destination)
        if relative.parts[:2] != ("paper", "submitted"):
            assert "_camera_ready.yaml" not in document.read_text(encoding="utf-8")
    source = ROOT / "paper/submitted/reference_figures/README.md"
    retained = destination / "paper/submitted/reference_figures/README.md"
    assert hashlib.sha256(retained.read_bytes()).digest() == hashlib.sha256(source.read_bytes()).digest()


def test_strip_inventory_tolerates_an_absent_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory = tmp_path / "strip.txt"
    inventory.write_text("optional/missing\n", encoding="utf-8")
    monkeypatch.setattr(shareable_builder, "STRIP_LIST", inventory)
    assert shareable_builder.strip_paths(tmp_path) == (Path("optional/missing"),)


def test_the_submitted_tree_names_no_absent_config_or_paper_surface(tmp_path: Path) -> None:
    destination = build_shareable(tmp_path / "tree")
    issues = _submitted_readme_issues(destination)
    assert not issues, "\n".join(issues)


def test_profile_strip_is_correct_in_both_directions(tmp_path: Path) -> None:
    submitted = build_shareable(tmp_path / "submitted")
    camera_ready = build_shareable(tmp_path / "camera-ready", profile="camera_ready")
    for value in SUBMITTED_PROFILE_STRIP:
        assert (camera_ready / value).exists(), value
    for value in COMMON_PROFILE_STRIP:
        assert not (submitted / value).exists(), value
        assert not (camera_ready / value).exists(), value


@pytest.mark.parametrize("profile", ["submitted", "camera_ready"])
def test_operator_material_never_reaches_a_shipped_tree(tmp_path: Path, profile: str) -> None:
    destination = build_shareable(tmp_path / profile, profile=profile)
    assert not (destination / "tools/make_shareable.py").exists()
    assert not (destination / "tools/shareable_strip.txt").exists()
    assert (destination / "tools/config_inventory.py").is_file()
    for value in OPERATOR_PATHS:
        assert not (destination / value.rstrip("/")).exists(), value
    for document in destination.rglob("*"):
        if not document.is_file() or document.suffix not in {".md", ".example"}:
            continue
        text = document.read_text(encoding="utf-8")
        for value in OPERATOR_PATHS:
            assert value not in text, f"{document.relative_to(destination)} cites {value}"


def _vocabulary_issues(tree: Path, profile: str) -> list[str]:
    issues = []
    for path in sorted(tree.rglob("*")):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        relative = path.relative_to(tree).as_posix()
        if relative.startswith(VOCABULARY_EXEMPT):
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(lines, 1):
            words = [match.group(0) for match in PROCESS_WORDS.finditer(line)]
            if profile == "submitted":
                words += [match.group(0) for match in SUBMITTED_ONLY_WORDS.finditer(line)]
            if DATE.search(line) and not any(name in line for name in BUNDLE_DIRECTORIES):
                words.append(DATE.search(line).group(0))
            issues.extend(f"{relative}:{number}: {word}" for word in words)
    return issues


@pytest.mark.parametrize("profile", ["submitted", "camera_ready"])
def test_shipped_trees_carry_no_process_vocabulary(tmp_path: Path, profile: str) -> None:
    """Keep every shipped file free of words that only make sense with the repository's history."""
    destination = build_shareable(tmp_path / profile, profile=profile)
    issues = _vocabulary_issues(destination, profile)
    assert not issues, "\n".join(issues)


@pytest.mark.parametrize("profile", ["submitted", "camera_ready"])
def test_shipped_trees_contain_no_machine_paths(tmp_path: Path, profile: str) -> None:
    destination = build_shareable(tmp_path / profile, profile=profile)
    for path in destination.rglob("*"):
        if path.is_file():
            payload = path.read_bytes()
            assert b"/" + b"Users/" not in payload, path.relative_to(destination)
            assert b"/" + b"projects/" not in payload, path.relative_to(destination)


def test_every_submitted_module_imports_without_publication(tmp_path: Path) -> None:
    destination = build_shareable(tmp_path / "tree")
    modules = []
    for path in sorted((destination / "geodive").rglob("*.py")):
        relative = path.relative_to(destination).with_suffix("")
        parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
        modules.append(".".join(parts))
    code = (
        "import importlib\n"
        f"modules = {json.dumps(modules)}\n"
        "for module in modules:\n"
        "    importlib.import_module(module)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=destination,
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
