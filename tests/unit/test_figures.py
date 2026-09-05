"""Verify figure schemas, plotted values, PDFs, and raster structure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from geodive.publication.renderers import corpus_map, budgeted_traversal, order_stats, pareto_pair
from geodive.publication.renderers import qualitative_traversal, rerank_frontier
from geodive.config import ConfigError
from geodive.publication.figure_compare import compare_pdfs, structural_score
from geodive.publication.figure_config import FigureConfig, load_figure_config
from geodive.publication.figures import _result_path
from geodive.qualitative.export_cases import export_case_pack
from tests.reference_inventory import require

ROOT = Path(__file__).parents[2]
FROZEN = json.loads((ROOT / "tests/fixtures/figure_values.json").read_text())


def _digest(values: dict) -> str:
    payload = json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _roots(reference_root: Path) -> dict[str, Path]:
    return {
        "results": require(reference_root, "figure_results"),
        "unified": require(reference_root, "figure_unified"),
        "crop": require(reference_root, "figure_crop"),
        "policy": require(reference_root, "figure_policy"),
        "text": require(reference_root, "figure_text"),
        "cases": require(reference_root, "figure_cases"),
        "winners": require(reference_root, "figure_winners"),
        "elite": require(reference_root, "figure_elite"),
    }


def test_figure_config_uses_external_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data, results = tmp_path / "bundle", tmp_path / "outputs"
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(data))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(results))
    config = load_figure_config(ROOT / "paper/configs/figures.yaml")
    assert isinstance(config, FigureConfig)
    assert config.pareto_basis == "submitted"
    for field, directory in {
        "unified_results_root": "unified",
        "crop_results_root": "crop_v3",
        "policy_results_root": "policy_fullgrid",
        "text_results_root": "text_probe",
        "traversal_cases_root": "qual_cases",
        "traversal_winners_root": "qual_wins_bulk",
    }.items():
        value = getattr(config.inputs, field)
        assert value == str(data / "results_pull" / directory)
        assert _result_path(config, value) == Path(value)
    assert config.inputs.traversal_tile_roots == tuple(
        str(data / "results_pull" / directory / "tiles") for directory in ("qual_wins_bulk", "qual_cases")
    )
    assert _result_path(config, config.inputs.qualitative) == results / "qualitative/cases"
    assert config.inputs.reference_root == str(results / "paper/artifacts/reference_figures")


def test_figure_config_rejects_unknown_asset(tmp_path: Path) -> None:
    text = (ROOT / "paper/configs/figures.yaml").read_text().replace("m_f1", "missing", 1)
    path = tmp_path / "figures.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match="registered figure ids"):
        load_figure_config(path)


def test_corpus_map_values_match_frozen_source_output() -> None:
    values = corpus_map.load_values(
        ROOT / "paper/assets/data/git10m_lazy__w0_nodes.csv",
        ROOT / "paper/assets/data/costcurve__dense20k_forest_nodes.csv",
    )[0]
    expected = FROZEN["source_literals"]["corpus_map"]
    assert values["git_gallery_count"] == expected["git_gallery_count"]
    assert values["dense_tile_count"] == expected["dense_tile_count"]
    assert values["dense_tree_count"] == expected["dense_tree_count"]
    assert values["chosen_tree"] == expected["chosen_tree"]
    assert values["chosen_zoom_counts"] == expected["zoom_counts"]
    assert _digest(values) == FROZEN["loader_sha256"]["corpus_map"]


def test_static_source_ledger_covers_every_copied_file() -> None:
    static_root = ROOT / "paper/assets/static"
    sources = [path for path in static_root.rglob("*") if path.is_file() and path.name != "README.md"]
    manifest = json.loads((ROOT / "paper/submitted/static_manifest.json").read_text(encoding="utf-8"))
    tracked = {entry["path"]: entry for entry in manifest["sources"] if entry["location"] == "repo"}
    external = [entry for entry in manifest["sources"] if entry["location"] == "archive"]
    assert external and len(tracked) + len(external) == len(manifest["sources"])
    assert {path.relative_to(static_root).as_posix() for path in sources} == set(tracked)
    assert all(entry["bytes"] <= manifest["size_limit_bytes"] for entry in tracked.values())
    assert all("archive" in entry for entry in external)
    for path in sources:
        relative = path.relative_to(static_root).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert tracked[relative]["sha256"] == digest


def test_all_nine_submitted_references_are_present() -> None:
    reference_root = ROOT / "paper/submitted/reference_figures"
    assert {path.name for path in reference_root.glob("*.pdf")} == {
        "m_f1.pdf",
        "m_f2.pdf",
        "m_f3.pdf",
        "m_f4.pdf",
        "m_f5.pdf",
        "s_f1.pdf",
        "s_f2.pdf",
        "s_f3.pdf",
        "s_f4.pdf",
    }


def test_structural_score_rejects_an_empty_edge_union() -> None:
    blank = Image.new("RGB", (320, 240), "black")
    with pytest.raises(ValueError) as exc_info:
        structural_score(blank, blank)
    assert str(exc_info.value) == ("figure edges: expected a non-empty edge union, got 0 pixels")


def test_structural_score_rejects_a_zero_projection_norm() -> None:
    blank = Image.new("RGB", (320, 240), "black")
    marked = blank.copy()
    ImageDraw.Draw(marked).rectangle((80, 60, 240, 180), fill="white")
    with pytest.raises(ValueError) as exc_info:
        structural_score(blank, marked)
    assert str(exc_info.value) == ("figure projection[0]: expected non-zero edge norms, got 0.0")


def test_pareto_series_reject_empty_and_non_finite_points(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="series.R@10: expected non-empty points"):
        pareto_pair._series({}, "R@10")
    with pytest.raises(ValueError, match="series.R@10: expected finite points"):
        pareto_pair._series({"5.0": {"R@10": float("nan")}}, "R@10")
    policy = tmp_path / "policy.csv"
    policy.write_text("arm,pct,R@10\nother,5.0,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="series.sizeaware.R@10: expected non-empty points"):
        pareto_pair._policy_series(policy, "sizeaware", "R@10")


def _load_real_values(paths: dict[str, Path]) -> dict[str, dict]:
    pareto = pareto_pair.load_values(paths["unified"], paths["crop"], paths["policy"], paths["text"], basis="submitted")
    nine = pareto_pair.load_values(paths["unified"], paths["crop"], paths["policy"], paths["text"], basis="nine_cell")
    return {
        "pareto_submitted": pareto,
        "pareto_nine_cell": nine,
        "rerank_frontier": rerank_frontier.load_values(paths["unified"], paths["crop"]),
        "order_stats": order_stats.load_values(paths["crop"]),
        "money_traversal": budgeted_traversal.load_values(paths["cases"], paths["winners"])[0],
    }


@pytest.mark.reference
def test_real_artifact_values_match_frozen_renderer_outputs(reference_root: Path) -> None:
    values = _load_real_values(_roots(reference_root))
    for name, payload in values.items():
        assert _digest(payload) == FROZEN["loader_sha256"][name]
    literals = FROZEN["source_literals"]
    assert values["pareto_submitted"]["image"]["sizeaware"]["y"] == literals["pareto"]["image_geodive"]
    assert values["pareto_submitted"]["image"]["behavior_cloning"]["y"] == literals["pareto"]["image_behavior_cloning"]
    assert values["pareto_submitted"]["text"]["behavior_cloning"]["y"] == literals["pareto"]["text_behavior_cloning"]
    assert values["pareto_nine_cell"]["image"]["behavior_cloning"]["y"][0] == 49.91
    for name, expected in literals["rerank"].items():
        assert values["rerank_frontier"][name] == expected
    assert values["rerank_frontier"]["exhaustive_late_interaction"] == {"R@1": 86.38, "R@10": 98.88}


def _export_real_cases(paths: dict[str, Path], output: Path) -> None:
    export_case_pack(
        ROOT / "paper/submitted/inputs/m_f4_qualitative.json",
        paths["winners"] / "wins_summary.json",
        paths["elite"] / "elite_transitions.json",
        (paths["winners"] / "tiles", paths["cases"] / "tiles", paths["elite"] / "tiles"),
        output,
    )


@pytest.mark.reference
def test_generated_pdfs_have_submitted_structure(reference_root: Path, tmp_path: Path) -> None:
    paths = _roots(reference_root)
    case_pack = tmp_path / "cases"
    _export_real_cases(paths, case_pack)
    outputs = {
        "m_f3": pareto_pair.render(
            paths["unified"], paths["crop"], paths["policy"], paths["text"], tmp_path / "m_f3.pdf", basis="submitted"
        ),
        "m_f4": qualitative_traversal.render(case_pack, tmp_path / "m_f4.pdf"),
        "m_f5": rerank_frontier.render(paths["unified"], paths["crop"], tmp_path / "m_f5.pdf"),
        "s_f1": corpus_map.render(
            ROOT / "paper/assets/data/git10m_lazy__w0_nodes.csv",
            ROOT / "paper/assets/data/costcurve__dense20k_forest_nodes.csv",
            tmp_path / "s_f1.pdf",
        ),
        "s_f3": order_stats.render(paths["crop"], tmp_path / "s_f3.pdf"),
        "s_f4": budgeted_traversal.render(
            paths["cases"],
            paths["winners"],
            (paths["winners"] / "tiles", paths["cases"] / "tiles"),
            tmp_path / "s_f4.pdf",
            custody_manifest=ROOT / "paper/submitted/inputs/s_f4_money_traversal.json",
        ),
    }
    references = ROOT / "paper/submitted/reference_figures"
    for asset in outputs:
        pdf = tmp_path / f"{asset}.pdf"
        assert pdf.is_file() and pdf.stat().st_size > 1000
        assert compare_pdfs(pdf, references / f"{asset}.pdf", dpi=120) >= 0.45
