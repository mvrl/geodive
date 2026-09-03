"""Dispatch the figures stage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from figures.paper import corpus_map, money_traversal, order_stats, pareto_pair
from figures.paper import qualitative_traversal, rerank_frontier

from geodive.figure_compare import compare_pdfs
from geodive.figure_config import FigureConfig
from geodive.io import atomic_write
from geodive.stages import validate_or_raise

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
FILENAMES = {
    "m_f1": "hierarchical_search.pdf", "m_f2": "geodive_arch.pdf",
    "m_f3": "pareto_pair.pdf", "m_f4": "qualitative_traversal.pdf",
    "m_f5": "rerank_frontier.pdf", "s_f1": "corpus_map_quadtree.pdf",
    "s_f2": "capability.pdf", "s_f3": "order_stats.pdf", "s_f4": "money_traversal.pdf",
}


def _result_path(config: FigureConfig, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else config.paths.results_root / path


def _repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def _copy_pdf(source: Path, target: Path, mode: str) -> None:
    if target.exists() and mode == "error":
        raise FileExistsError(f"path: expected absent for mode error, got {target}")
    if target.exists() and mode == "resume":
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".pdf", delete=False) as handle:
            temporary = Path(handle.name)
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _validate_sources(config: FigureConfig) -> None:
    manifest_path = _repo_path(config.input_manifest)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"input_manifest: expected readable JSON, got {manifest_path}") from exc
    declared = manifest.get("assets")
    if not isinstance(declared, dict):
        raise ValueError(f"input_manifest.assets: expected mapping, got {type(declared).__name__}")
    missing = [asset for asset in config.asset_ids if asset.upper().replace("_", "-") not in declared]
    if missing:
        raise ValueError(f"input_manifest.assets: expected configured ids, got missing {missing}")
    static_root = _repo_path(config.static_root)
    if not static_root.is_dir():
        raise ValueError(f"static_root: expected directory, got {static_root}")
    _validate_static_sources(static_root, _repo_path(config.static_manifest))


def _validate_static_sources(static_root: Path, manifest_path: Path) -> None:
    try:
        sources = json.loads(manifest_path.read_text(encoding="utf-8"))["sources"]
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        raise ValueError(f"static_manifest: expected readable JSON with sources, got {manifest_path}") from exc
    for entry in sources:
        path = static_root / entry["path"]
        if not path.is_file():
            if entry.get("location") == "archive":
                continue
            raise ValueError(f"static: expected {path}, got missing")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"static.{entry['path']}: expected sha256 {entry['sha256']}, got {digest}")


def _render_generated(config: FigureConfig, asset: str, target: Path) -> dict:
    inputs = config.inputs
    if asset == "m_f3":
        return pareto_pair.render(_result_path(config, inputs.unified), _result_path(config, inputs.crop),
                                  _result_path(config, inputs.policy), _result_path(config, inputs.text),
                                  target, basis=config.pareto_basis)
    if asset == "m_f4":
        return qualitative_traversal.render(_result_path(config, inputs.qualitative), target)
    if asset == "m_f5":
        return rerank_frontier.render(_result_path(config, inputs.unified),
                                      _result_path(config, inputs.crop), target)
    if asset == "s_f1":
        return corpus_map.render(_repo_path(inputs.corpus_git), _repo_path(inputs.corpus_dense), target)
    if asset == "s_f3":
        return order_stats.render(_result_path(config, inputs.crop), target)
    if asset == "s_f4":
        tiles = tuple(_result_path(config, value) for value in inputs.money_tiles)
        manifest = _repo_path(inputs.money_manifest)
        specs = money_traversal.load_specs(manifest)
        return money_traversal.render(_result_path(config, inputs.money_cases),
                                      _result_path(config, inputs.money_winners), tiles, target,
                                      specs=specs, custody_manifest=manifest)
    raise ValueError(f"asset: expected generated figure id, got {asset}")


def _render_one(config: FigureConfig, asset: str, output: Path, mode: str) -> dict:
    target = output / FILENAMES[asset]
    reference_name = f"{asset}.pdf"
    reference = _repo_path(config.inputs.reference_root) / reference_name
    if asset in {"m_f1", "m_f2", "s_f2"}:
        _copy_pdf(reference, target, mode)
        values = {"static_source": str(reference.relative_to(REPOSITORY_ROOT))}
    elif target.exists() and mode == "resume":
        values = {"resumed": True}
    else:
        if target.exists() and mode == "error":
            raise FileExistsError(f"path: expected absent for mode error, got {target}")
        values = _render_generated(config, asset, target)
    score = compare_pdfs(target, reference, dpi=config.render_tolerances.raster_dpi)
    if score < config.render_tolerances.structural_minimum:
        raise ValueError(
            f"{asset}.structural_score: expected at least {config.render_tolerances.structural_minimum}, got {score:.6f}"
        )
    return {"file": FILENAMES[asset], "reference": reference_name,
            "structural_score": score, "plotted_values": values}


def execute(config, mode: str) -> None:
    """Render configured paper figures and write comparison custody."""
    if not isinstance(config, FigureConfig):
        raise TypeError(f"config: expected FigureConfig, got {type(config).__name__}")
    _validate_sources(config)
    output = Path(config.output)
    records = {asset: _render_one(config, asset, output, mode) for asset in config.asset_ids}
    atomic_write(output / "figure_manifest.json", {"schema_version": 1, "figures": records},
                 kind="json", mode=mode)


def run(args: argparse.Namespace) -> int:
    """Validate configuration and render paper figures."""
    return validate_or_raise("figures", args, execute)
