"""Build a shareable checkout from the development tree and strip list."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).parents[1]
STRIP_LIST = ROOT / "tools/shareable_strip.txt"
DEV_ONLY_START = "<!-- dev-only:start -->"
DEV_ONLY_END = "<!-- dev-only:end -->"
SMOKE_TEST = '''"""Smoke-test the installed shareable library."""

import geodive


def test_import() -> None:
    assert geodive.__name__ == "geodive"
'''


def strip_paths(root: Path = ROOT) -> tuple[Path, ...]:
    """Load and validate relative paths named by the strip list."""
    paths = []
    for line in STRIP_LIST.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"strip path: expected safe relative path, got {value}")
        if not (root / relative).exists():
            raise ValueError(f"strip path: expected existing path, got {value}")
        paths.append(relative)
    if len(paths) != len(set(paths)):
        raise ValueError("strip paths: expected unique paths, got duplicates")
    return tuple(paths)


def _source_files(root: Path) -> tuple[Path, ...]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "-z"],
        cwd=root, check=True, capture_output=True,
    )
    return tuple(Path(value) for value in result.stdout.decode("utf-8").split("\0") if value)


def _copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        target.symlink_to(os.readlink(source))
    else:
        shutil.copy2(source, target)


def drop_dev_only(text: str, relative: Path) -> str:
    """Remove every marked development-only block from one document."""
    starts = text.count(DEV_ONLY_START)
    if starts != text.count(DEV_ONLY_END):
        raise ValueError(f"{relative}: expected balanced dev-only markers, got {text.count(DEV_ONLY_END)} ends for {starts} starts")
    if not starts:
        return text
    pattern = re.escape(DEV_ONLY_START) + r".*?" + re.escape(DEV_ONLY_END) + r"\n?"
    stripped = re.sub(pattern, "", text, flags=re.S)
    if DEV_ONLY_START in stripped or DEV_ONLY_END in stripped:
        raise ValueError(f"{relative}: expected non-overlapping dev-only markers")
    return re.sub(r"\n{3,}", "\n\n", stripped)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def build_shareable(target: str | Path, root: Path = ROOT) -> Path:
    """Copy repository files, remove development-only paths, and add one smoke test."""
    destination = Path(target).resolve()
    if destination == root.resolve() or root.resolve() in destination.parents:
        raise ValueError(f"target: expected path outside source tree, got {destination}")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"target: expected absent or empty directory, got {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    for relative in _source_files(root):
        source = root / relative
        if source.is_file() or source.is_symlink():
            _copy_file(source, destination / relative)
    for relative in strip_paths(root):
        _remove(destination / relative)
    for path in sorted(destination.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        rewritten = drop_dev_only(text, path.relative_to(destination))
        if rewritten != text:
            path.write_text(rewritten, encoding="utf-8")
    smoke = destination / "tests/test_smoke.py"
    smoke.parent.mkdir(parents=True, exist_ok=True)
    smoke.write_text(SMOKE_TEST, encoding="ascii")
    return destination


def main() -> int:
    """Build one shareable tree at the requested target path."""
    parser = argparse.ArgumentParser(description="Build the shareable GeoDIVE tree.")
    parser.add_argument("target", help="Absent or empty destination directory.")
    args = parser.parse_args()
    print(build_shareable(args.target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
