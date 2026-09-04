"""Build a shareable checkout from the development tree and strip list."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).parents[1]
STRIP_LIST = ROOT / "tools/shareable_strip.txt"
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
        cwd=root,
        check=True,
        capture_output=True,
    )
    return tuple(Path(value) for value in result.stdout.decode("utf-8").split("\0") if value)


def _copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        target.symlink_to(os.readlink(source))
    else:
        shutil.copy2(source, target)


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
    "geodive/comparisons/studies",
    "run/configs/compare_systems.yaml",
    "run/configs/compare_adapter_overlap.yaml",
    "run/configs/compare_synthetic_depth.yaml",
    "train/config_heldout_overlap.yaml",
    "geodive/adapter/tiny.py",
    "geodive/data/synthetic.py",
    "geodive/comparisons/rl_pointer/critic.py",
)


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
    check = destination / "tests/test_import.py"
    check.parent.mkdir(parents=True, exist_ok=True)
    check.write_text(IMPORT_TEST, encoding="ascii")
    return destination


def main() -> int:
    """Build one shareable tree at the requested target path."""
    parser = argparse.ArgumentParser(description="Build the shareable GeoDIVE tree.")
    parser.add_argument("target", help="Absent or empty destination directory.")
    parser.add_argument(
        "--profile",
        default="submitted",
        choices=("submitted", "camera_ready"),
        help="Profile of the tree: submitted or camera_ready.",
    )
    args = parser.parse_args()
    print(build_shareable(args.target, profile=args.profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
