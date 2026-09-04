"""Discover shipped configuration files and name the stage each belongs to."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT: Path = Path(__file__).parents[1]
CONFIG_KINDS: tuple[str, ...] = (
    "export",
    "train",
    "figures",
    "qualitative",
    "verify",
    "report",
    "descent",
    "rerank",
    "compare",
    "fit",
    "cache",
)


def shipped_configs(root: Path = REPO_ROOT) -> tuple[Path, ...]:
    """Return every shipped YAML recipe in sorted path order."""
    return tuple(
        sorted(
            [
                *(root / "run/configs").glob("*.yaml"),
                *(root / "train").glob("*.yaml"),
                *(root / "paper/configs").glob("*.yaml"),
            ]
        )
    )


def config_kind(path: Path) -> str:
    """Return the stage kind selected by a shipped configuration path."""
    name = path.name
    if path.parent.name == "train":
        return "export" if name == "export.yaml" else "train"
    if path.parent.parent.name == "paper":
        return {
            "figures.yaml": "figures",
            "qualitative.yaml": "qualitative",
            "verify.yaml": "verify",
            "verify_camera_ready.yaml": "verify",
        }.get(name, "report")
    if name.startswith(("descent_", "text_descent_")):
        return "descent"
    if name.startswith(("rerank_", "text_rerank_")):
        return "rerank"
    if name.startswith(("compare_", "text_compare_")):
        return "compare"
    if name.startswith("fit_"):
        return "fit"
    return "cache"
