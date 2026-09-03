"""Test the registered two-engine ZoomEye implementation."""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from geodive.compare_config import LLAVA_MODEL, QWEN3_MODEL, ZoomEyeParameters
from geodive.comparisons import get_arm_spec
from geodive.comparisons import runner as comparison_runner
from geodive.comparisons.zoomeye.analyze import COSINE_RANKING, NATIVE_RANKING, analyze
from geodive.comparisons.zoomeye.client import (
    NO_TOKEN_ID,
    TOP_LOGPROBS,
    YES_TOKEN_ID,
    confidence_request,
    parse_logprobs,
    validate_caption,
)
from geodive.comparisons.zoomeye.images import ImageRepository, encode_image, focus_rectangle
from geodive.comparisons.zoomeye.manifest import load_manifest, select_stratified, write_manifest
from geodive.comparisons.zoomeye.run import (
    ZoomEyeRequest,
    _canonical_output,
    _manifest as run_manifest,
    _parameters,
)
from geodive.comparisons.zoomeye.search import (
    EnginePolicy,
    build_tree_index,
    canonical_children,
    confidence_weight,
    run_tiles4_search,
)
from geodive.compare_config import CompareConfig, load_compare_config
from geodive.tree import PyramidTree, child_ids

ROOT = Path(__file__).parents[2]
GOLDENS = json.loads((ROOT / "tests/fixtures/zoomeye_goldens.json").read_text())


class FakeClient:
    """Return deterministic values through the scorer protocol."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def score(self, node: str, probe: str) -> float:
        self.calls.append((node, probe))
        existence = {"10_0_0": 1.0, "11_0_0": 1.0, "12_0_0": 0.9}
        answering = {"10_0_0": 1.0}
        if probe == "existence":
            return existence.get(node, 0.0)
        if probe == "answering":
            return answering.get(node, 0.0)
        return 0.0


def _parent_rows() -> list[dict[str, object]]:
    return [
        {
            "parent_pool_index": index, "inst_id": 10_000 + index,
            "target_tile": f"10_{index}_0", "site_id": f"site-{index % 6}",
            "root_tile": f"10_{index}_0", "size_frac": 0.01 + index / 1000,
            "pixel_area": 700 + index, "category": ("building", "tree", "road")[index % 3],
            "target_depth": index % 3, "area_quartile": index % 4 + 1,
            "category_bucket": ("building", "tree", "other_rare")[index % 3],
            "target_zoom": 10 + index % 3, "bbox": [1, 2, 3, 4],
            "query_image_sha256": f"hash-{index}", "query_image_size": [8, 8],
        }
        for index in range(30)
    ]


def test_only_two_pinned_engine_policies() -> None:
    assert EnginePolicy.for_engine(LLAVA_MODEL).upper == 0.60
    assert EnginePolicy.for_engine(QWEN3_MODEL).upper == 0.95
    with pytest.raises(ValueError, match="registered ZoomEye engine"):
        EnginePolicy.for_engine("other")


def test_partial_comparison_writes_diagnostics_then_fails(monkeypatch) -> None:
    config = load_compare_config(ROOT / "eval/configs/compare_zoomeye_llava.yaml")
    result = SimpleNamespace(records=object(), artifacts={}, summary={"status": "partial"})
    spec = SimpleNamespace(
        name=config.preset, seed_label="manifest", cost_policy="tile_forwards",
        prepare=lambda value: value, evaluate=lambda request: result,
    )
    writes = []
    monkeypatch.setattr(comparison_runner, "get_arm_spec", lambda preset: spec)
    monkeypatch.setattr(comparison_runner, "write_canonical_records", lambda *args, **kwargs: None)
    monkeypatch.setattr(comparison_runner, "atomic_write", lambda *args, **kwargs: writes.append(args))
    with pytest.raises(ValueError, match="status: expected ok, got partial"):
        comparison_runner.execute(config, "error")
    assert len(writes) == 1


def test_exact_token_transport_and_response_guard() -> None:
    messages = [{"role": "user", "content": []}]
    request = confidence_request(LLAVA_MODEL, messages)
    assert request["logprob_token_ids"] == [YES_TOKEN_ID, NO_TOKEN_ID]
    assert request["allowed_token_ids"] == [YES_TOKEN_ID, NO_TOKEN_ID]
    assert request["top_logprobs"] == TOP_LOGPROBS == 20
    payload = {"choices": [{"logprobs": {"content": [{"top_logprobs": [
        {"token": f"token_id:{YES_TOKEN_ID}", "logprob": -0.1},
        {"token_id": NO_TOKEN_ID, "logprob": -2.0},
    ]}]}}]}
    assert parse_logprobs(payload) == (-0.1, -2.0)
    payload["choices"][0]["logprobs"]["content"][0]["top_logprobs"].pop()
    with pytest.raises(RuntimeError, match="exact Yes/No"):
        parse_logprobs(payload)


def test_caption_validation_keeps_refusal_and_sentence_guards() -> None:
    assert validate_caption("wooden bridge") == "wooden bridge"
    with pytest.raises(ValueError, match="refusal"):
        validate_caption("Sorry, I cannot tell")
    with pytest.raises(ValueError, match="one sentence"):
        validate_caption("bridge. It is red")


def test_per_root_depth_weight_and_context_geometry() -> None:
    root = "10_0_0"
    child = child_ids(root)[0]
    leaf = child_ids(child)[0]
    singleton = "10_20_20"
    tree = PyramidTree([root, child, leaf, singleton])
    index = build_tree_index(tree)
    assert index.root_max_depth == {root: 2, singleton: 0}
    assert confidence_weight(1, 2) == pytest.approx(0.7)
    assert confidence_weight(0, 0) == 1.0
    assert focus_rectangle(tree, leaf) == (0, 0, 70, 70)


def test_tiles4_walk_matches_frozen_reference() -> None:
    root = "10_0_0"
    children = child_ids(root)
    grandchild = child_ids(children[0])[0]
    tree = PyramidTree([root, *reversed(children), grandchild])
    scorer = FakeClient()
    assert canonical_children(tree, root) == children
    result = asyncio.run(run_tiles4_search(
        tree, scorer, query=7, policy=EnginePolicy(0.5, 0.0, (0.1, 0.1, 0.2)),
        caps={5.0: 2, 10.0: 4, 25.0: 6}, target_tile=grandchild,
    ))
    expected = GOLDENS["search"]
    assert list(result.visit_order) == expected["visit_order"]
    assert list(result.pop_order[:2]) == expected["pop_prefix"]
    assert {key: row["unique_tiles_visited"] for key, row in result.checkpoints.items()} == expected["checkpoint_sizes"]
    assert all(set(row) == {"query", "step", "tile", "existence"} for row in result.visits)
    for node in tree.nodes:
        assert scorer.calls.count((node, "existence")) == 1
        assert scorer.calls.count((node, "latent")) == 1


def test_query_image_hash_is_semantic() -> None:
    repository = ImageRepository.__new__(ImageRepository)
    repository.path, repository.cache_size = "fake", 4
    repository.dataset = [{"image": Image.new("RGB", (256, 256), (12, 34, 56))}]
    repository.location_to_row = {"10_0_0": 0}
    repository._cache, repository._context = OrderedDict(), OrderedDict()
    row = {"target_tile": "10_0_0", "bbox": [32, 40, 96, 112], "inst_id": 1}
    digest = repository.query_crop(row).sha256
    assert digest == encode_image(repository.query_crop(row).image).sha256
    with pytest.raises(ValueError, match="query_image_sha256"):
        repository.query_crop({**row, "query_image_sha256": "wrong"})


def test_site_stratified_selection_matches_frozen_reference() -> None:
    selected, exceptions = select_stratified(_parent_rows(), size=10, seed=20260817)
    assert selected == GOLDENS["selection"]
    assert exceptions == []
    sites = [_parent_rows()[index]["site_id"] for index in selected[:6]]
    assert set(sites) == {f"site-{index}" for index in range(6)}


def test_manifest_writer_round_trips(tmp_path: Path) -> None:
    output = tmp_path / "manifest.jsonl"
    header = write_manifest(output, _parent_rows(), ["10_0_0"], size=10)
    loaded, rows = load_manifest(output)
    assert loaded == header
    assert len(rows) == 10
    assert [row["subset_index"] for row in rows] == list(range(10))


@pytest.mark.parametrize(
    "preset,engine",
    [
        ("zoomeye.llava_caption_first_tiles4", LLAVA_MODEL),
        ("zoomeye.qwen3_caption_first_tiles4", QWEN3_MODEL),
    ],
)
def test_zoom_config_presets_are_registered(preset: str, engine: str) -> None:
    name = "compare_zoomeye_llava.yaml" if "llava" in preset else "compare_zoomeye_qwen3.yaml"
    config = load_compare_config(ROOT / "eval/configs" / name)
    assert isinstance(config, CompareConfig)
    parameters = _parameters(config.parameters)
    assert isinstance(parameters, ZoomEyeParameters)
    assert parameters.engine == engine
    assert parameters.query_indices == tuple(range(50))
    assert parameters.tiles == 4
    assert parameters.k_values == (1, 5, 10)
    assert get_arm_spec(preset).evaluate.__module__.endswith("zoomeye.run")


def test_run_manifest_keeps_required_counts(tmp_path: Path) -> None:
    config = load_compare_config(ROOT / "eval/configs/compare_zoomeye_llava.yaml")
    tree = PyramidTree(["10_0_0", "10_1_1"])
    request = ZoomEyeRequest(
        config.preset, config.run_id, config.run_seed, _parameters(config.parameters),
        tree, {"ordered_gallery_sha256": "digest"}, (), {5.0: 2, 10.0: 2, 25.0: 2}, "test",
    )
    artifact = run_manifest(
        request, [{"complete": True}, {"complete": False}],
    )
    required = {
        "n_nodes", "n_roots", "seed", "run_id", "n_queries_requested",
        "n_queries_complete", "n_queries_failed",
    }
    assert required <= set(artifact)
    assert [artifact[key] for key in ("n_queries_requested", "n_queries_complete", "n_queries_failed")] == [2, 1, 1]


def test_run_records_follow_comparison_contract() -> None:
    root = "10_0_0"
    child = child_ids(root)[0]
    tree = PyramidTree([root, child])
    parameters = ZoomEyeParameters(
        "zoomeye", LLAVA_MODEL, "0d50680527681998e456c7b78950205bedd8a068",
        "http://127.0.0.1:8000", "EMPTY", "manifest", "cache", "imagery",
        (0,), (5.0, 10.0, 25.0), 1, 1, 1.0, 4, (1, 5, 10),
    )
    request = ZoomEyeRequest(
        "zoomeye.llava_caption_first_tiles4", "run", 0, parameters, tree,
        {"ordered_gallery_sha256": "digest"}, (), {5.0: 1, 10.0: 2, 25.0: 2}, "test",
    )
    checkpoints = {
        "5.0": {"unique_tiles_visited": 1, "target_reached": False, "native_rank": None},
        "10.0": {"unique_tiles_visited": 2, "target_reached": True, "native_rank": 1},
        "25.0": {"unique_tiles_visited": 2, "target_reached": True, "native_rank": 1},
    }
    summaries = [{"complete": True, "subset_index": 0, "site_id": "site-a", "checkpoints": checkpoints}]
    visits = [
        {"query": 0, "step": 1, "tile": root, "existence": 0.1},
        {"query": 0, "step": 2, "tile": child, "existence": 0.9},
    ]
    records = _canonical_output(request, summaries, visits)
    assert len(records) == 3
    assert records.visits is not None
    assert records.visits.unpack() == ((0,), (0, 1), (0, 1))
    assert records.columns["rank"].tolist() == [2, 1, 1]


@pytest.mark.reference
def test_canonical_manifest_first_fifty_query_ids(reference_root: Path) -> None:
    path = reference_root / "results_pull/zoomeye_system/zoomeye_500_manifest.jsonl"
    if not path.is_file():
        pytest.skip(f"ZoomEye manifest is missing: {path}")
    _, rows = load_manifest(path)
    actual = [
        {"parent_pool_index": row["parent_pool_index"], "inst_id": row["inst_id"]}
        for row in rows[:50]
    ]
    assert actual == GOLDENS["manifest_first_50"]


def _canonical_run_dirs(reference_root: Path) -> dict[str, list[Path]]:
    root = reference_root / "results_pull/zoomeye_system"
    groups = {
        "llava": [root / "llava_cf_tiles4_v3_s000_l050", root / "llava_cf_tiles4_v3_completion16_r2"],
        "qwen3": [root / "qwen3_cf_tiles4_v3_s000_l010", root / "qwen3_cf_tiles4_v3_expansion40"],
    }
    if not all((path / "run_manifest.json").is_file() for paths in groups.values() for path in paths):
        pytest.skip(f"ZoomEye run artifacts are missing under {root}")
    return groups


def _assert_nested_cells(actual: dict, expected: dict) -> None:
    for pct in ("1.5", "2.0", "3.0", "5.0", "10.0", "25.0"):
        assert actual[pct]["encoded_tile_count"] == expected[pct]["encoded_tile_count"]
        for ranking in (NATIVE_RANKING, COSINE_RANKING):
            assert actual[pct][ranking] == expected[pct][ranking]


def _assert_expansion_cells(actual: dict, expected: dict) -> None:
    arm = "zoomeye_sys_qwen3_vl_8b_instruct_caption_first_tiles4"
    for pct in ("1.5", "2.0", "3.0", "5.0", "10.0", "25.0"):
        assert actual[pct]["encoded_tile_count"] == expected["table"][arm][pct]["encoded_tile_count"]
        for ranking in (NATIVE_RANKING, COSINE_RANKING):
            reference = expected["ranking_tables"][ranking][arm][pct]
            assert actual[pct][ranking] == {
                key: reference[key] for key in ("reach", "R@1", "R@5", "R@10", "n")
            }


@pytest.mark.reference
def test_analyzer_reproduces_reference_tables_and_latency(reference_root: Path, bound_cache_stem: Path) -> None:
    artifact = analyze(_canonical_run_dirs(reference_root), bound_cache_stem)
    rows = artifact["pooled_table"]["rows"]
    for key in ("reach", "native_R@10", "cosine_R@10"):
        assert [row[key] for row in rows] == GOLDENS["llava_pooled"][key]
    qwen = artifact["engines"]["qwen3"]["table"]
    for key, nested in (("reach", NATIVE_RANKING), ("native_R@10", NATIVE_RANKING), ("cosine_R@10", COSINE_RANKING)):
        metric = "reach" if key == "reach" else "R@10"
        assert [qwen[str(pct)][nested][metric] for pct in (1.5, 2.0, 3.0, 5.0, 10.0, 25.0)] == GOLDENS["qwen3_pooled"][key]
    assert artifact["latency"]["n_completed_queries"] == 100
    assert artifact["latency"]["median_hours"] == pytest.approx(GOLDENS["latency_median_hours"], abs=1e-12)
    assert artifact["latency"]["display_hours"] == 2.8
    root = reference_root / "results_pull/zoomeye_system"
    initial = json.loads((root / "ranking_harmonized.json").read_text())
    completion = json.loads((root / "ranking_harmonized_completion16_r2.json").read_text())
    expansion = json.loads((root / "ranking_harmonized_qwen3_expansion40.json").read_text())
    _assert_nested_cells(
        artifact["runs"]["llava_cf_tiles4_v3_s000_l050"]["table"],
        initial["runs"]["llava_caption_first_tiles4"]["summary"],
    )
    _assert_nested_cells(
        artifact["runs"]["qwen3_cf_tiles4_v3_s000_l010"]["table"],
        initial["runs"]["qwen3_caption_first_tiles4"]["summary"],
    )
    _assert_nested_cells(
        artifact["runs"]["llava_cf_tiles4_v3_completion16_r2"]["table"],
        completion["runs"]["llava_caption_first_tiles4_completion16_r2"]["summary"],
    )
    _assert_expansion_cells(artifact["runs"]["qwen3_cf_tiles4_v3_expansion40"]["table"], expansion)
