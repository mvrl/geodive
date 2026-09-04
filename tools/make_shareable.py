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
DEV_ONLY_START = "dev-only:start"
DEV_ONLY_END = "dev-only:end"
DEV_ONLY_SUFFIXES = (".md", ".example", ".sh", ".toml", ".yaml", ".yml")
IMPORT_TEST = '''"""Check that the library imports from this tree."""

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
    """Remove every marked development-only block from one document.

    A marker is the bare token on its own line, so each file may wrap it in
    whatever comment syntax it uses. Both the markers and the lines between
    them are removed.
    """
    lines = text.splitlines(keepends=True)
    kept: list[str] = []
    depth = 0
    for number, line in enumerate(lines, start=1):
        starts = DEV_ONLY_START in line
        ends = DEV_ONLY_END in line
        if starts and ends:
            raise ValueError(f"{relative}:{number}: expected one dev-only marker per line")
        if starts:
            if depth:
                raise ValueError(f"{relative}:{number}: expected no nested dev-only marker")
            depth += 1
            continue
        if ends:
            if not depth:
                raise ValueError(f"{relative}:{number}: expected an open dev-only block")
            depth -= 1
            continue
        if not depth:
            kept.append(line)
    if depth:
        raise ValueError(f"{relative}: expected a closing dev-only marker")
    return re.sub(r"\n{3,}", "\n\n", "".join(kept))


PROFILE_CONFIGS = {
    "paper/configs/tables_camera_ready.yaml": "paper/configs/tables.yaml",
    "paper/configs/verify_camera_ready.yaml": "paper/configs/verify.yaml",
}

COMMON_PROFILE_STRIP = (
    "paper/assets/static",
    "paper/submitted/static_manifest.json",
)
SUBMITTED_PROFILE_STRIP = (
    "paper",
    "geodive/publication",
    "run/configs/cache_smoke.yaml",
    "run/configs/cache_patches_smoke.yaml",
    "run/configs/descent_smoke.yaml",
    "run/configs/fit_smoke.yaml",
    "run/configs/fit_all_smoke.yaml",
    "run/configs/rerank_smoke.yaml",
    "run/configs/cache_smoke_deep.yaml",
    "run/smoke.md",
    "train/config_smoke.yaml",
    "run/configs/rerank_canonical.yaml",
    "geodive/comparisons/archival",
    "geodive/comparisons/systems.py",
    "geodive/comparisons/adapter_overlap.py",
    "geodive/comparisons/synthetic_depth.py",
    "run/configs/compare_systems.yaml",
    "run/configs/compare_adapter_overlap.yaml",
    "run/configs/compare_synthetic_depth.yaml",
    "train/config_heldout_overlap.yaml",
    "geodive/adapter/tiny.py",
    "geodive/data/synthetic.py",
    "geodive/comparisons/rl_pointer/critic.py",
)


def _rewrite_camera_ready_documents(destination: Path) -> None:
    replacements = {
        "paper/configs/tables_camera_ready.yaml": "paper/configs/tables.yaml",
        "paper/configs/verify_camera_ready.yaml": "paper/configs/verify.yaml",
        "tables_camera_ready.yaml": "tables.yaml",
        "verify_camera_ready.yaml": "verify.yaml",
    }
    for path in destination.rglob("*.md"):
        relative = path.relative_to(destination)
        if relative.parts[:2] == ("paper", "submitted"):
            continue
        text = path.read_text(encoding="utf-8")
        rewritten = text
        for old, new in replacements.items():
            rewritten = rewritten.replace(old, new)
        if rewritten != text:
            path.write_text(rewritten, encoding="utf-8")


def promote_camera_ready(destination: Path) -> None:
    """Give the camera-ready configs the names the published commands use.

    A shareable tree publishes one profile, so the other profile's config is
    only a second way to name the same run. The gate refuses a snapshot built
    under a different profile than the one it verifies, so a tree carrying
    camera-ready artifacts has to name camera-ready by default or its first
    documented command fails.
    """
    for variant, default in PROFILE_CONFIGS.items():
        source = destination / variant
        if not source.is_file():
            raise ValueError(f"{variant}: expected a camera-ready config, got missing")
        text = source.read_text(encoding="utf-8")
        for other, renamed in PROFILE_CONFIGS.items():
            text = text.replace(other, renamed)
        (destination / default).write_text(text, encoding="utf-8")
        source.unlink()
    _rewrite_camera_ready_documents(destination)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def build_shareable(target: str | Path, root: Path = ROOT, profile: str = "submitted") -> Path:
    """Copy repository files, remove development-only paths, and add one import test."""
    destination = Path(target).resolve()
    if destination == root.resolve() or root.resolve() in destination.parents:
        raise ValueError(f"target: expected path outside source tree, got {destination}")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"target: expected absent or empty directory, got {destination}")
    if profile not in {"submitted", "camera_ready"}:
        raise ValueError(f"profile: expected submitted or camera_ready, got {profile}")
    destination.mkdir(parents=True, exist_ok=True)
    for relative in _source_files(root):
        source = root / relative
        if source.is_file() or source.is_symlink():
            _copy_file(source, destination / relative)
    for relative in strip_paths(root):
        _remove(destination / relative)
    profile_strip = COMMON_PROFILE_STRIP
    if profile == "submitted":
        profile_strip = (*profile_strip, *SUBMITTED_PROFILE_STRIP)
    for value in profile_strip:
        _remove(destination / value)
    for path in sorted(destination.rglob("*")):
        if not path.is_file() or path.suffix not in DEV_ONLY_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        rewritten = drop_dev_only(text, path.relative_to(destination))
        if rewritten != text:
            path.write_text(rewritten, encoding="utf-8")
    if profile == "camera_ready":
        promote_camera_ready(destination)
    check = destination / "tests/test_import.py"
    check.parent.mkdir(parents=True, exist_ok=True)
    check.write_text(IMPORT_TEST, encoding="ascii")
    return destination


def main() -> int:
    """Build one shareable tree at the requested target path."""
    parser = argparse.ArgumentParser(description="Build the shareable GeoDIVE tree.")
    parser.add_argument("target", help="Absent or empty destination directory.")
    parser.add_argument(
        "--profile", default="submitted", choices=("submitted", "camera_ready"),
        help="Report profile the tree publishes by default.",
    )
    args = parser.parse_args()
    print(build_shareable(args.target, profile=args.profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
