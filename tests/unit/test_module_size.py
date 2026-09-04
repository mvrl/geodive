"""Enforce mechanical module and function size ceilings."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[2]
SOURCE_ROOTS = tuple(ROOT / name for name in ("geodive", "run", "train", "paper", "tools"))
ALLOWLIST_PATH = ROOT / "tests/module_size_allowlist.txt"


def _allowlist() -> set[str]:
    return {
        line.strip()
        for line in ALLOWLIST_PATH.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def test_python_modules_do_not_exceed_six_hundred_lines() -> None:
    oversized = []
    for source_root in SOURCE_ROOTS:
        for path in source_root.rglob("*.py"):
            count = len(path.read_text().splitlines())
            if count > 600:
                oversized.append(f"{path.relative_to(ROOT)}:{count}")
    assert not oversized, f"modules exceed 600 lines: {oversized}"


def test_ordinary_functions_do_not_exceed_sixty_lines() -> None:
    allowlist = _allowlist()
    oversized = []
    for source_root in SOURCE_ROOTS:
        for path in source_root.rglob("*.py"):
            tree = ast.parse(path.read_text(), filename=str(path))
            relative = path.relative_to(ROOT)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                lines = int(node.end_lineno) - node.lineno + 1
                key = f"{relative}:{node.name}"
                if lines > 60 and key not in allowlist:
                    oversized.append(f"{key}:{lines}")
    assert not oversized, f"functions exceed 60 lines: {oversized}"


def test_the_size_allowlist_is_empty() -> None:
    allowlist = _allowlist()
    assert allowlist == set(), f"size allowlist: expected no exceptions, got {sorted(allowlist)}"


def test_only_tests_and_operator_material_are_exempt() -> None:
    tracked = subprocess.check_output(
        ["git", "ls-files", "*.py"], cwd=ROOT, text=True
    ).splitlines()
    allowed_roots = {path.name for path in SOURCE_ROOTS} | {"tests", "handoff"}
    unexpected = [path for path in tracked if Path(path).parts[0] not in allowed_roots]
    assert not unexpected, f"python surfaces outside enforced or exempt roots: {unexpected}"
