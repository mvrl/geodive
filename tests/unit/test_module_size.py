"""Enforce mechanical module and function size ceilings."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).parents[2]
SOURCE_ROOT = ROOT / "src/geodive"
ALLOWLIST_PATH = ROOT / "tests/module_size_allowlist.txt"


def _allowlist() -> set[str]:
    return {
        line.strip()
        for line in ALLOWLIST_PATH.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def test_python_modules_do_not_exceed_six_hundred_lines() -> None:
    oversized = []
    for path in SOURCE_ROOT.rglob("*.py"):
        count = len(path.read_text().splitlines())
        if count > 600:
            oversized.append(f"{path.relative_to(ROOT)}:{count}")
    assert not oversized, f"modules exceed 600 lines: {oversized}"


def test_ordinary_functions_do_not_exceed_sixty_lines() -> None:
    allowlist = _allowlist()
    oversized = []
    for path in SOURCE_ROOT.rglob("*.py"):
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
