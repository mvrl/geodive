"""Test the registered two-engine ZoomEye implementation."""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from pathlib import Path

import pytest
import yaml
from PIL import Image

from geodive.comparisons.config import LLAVA_MODEL, QWEN3_MODEL, ZoomEyeParameters
from geodive.comparisons import get_comparison_spec
from geodive.comparisons.zoomeye.client import (
    NO_TOKEN_ID,
    OpenAIClient,
    TOP_LOGPROBS,
    YES_TOKEN_ID,
    confidence_request,
    parse_logprobs,
    validate_caption,
)
from geodive.comparisons.zoomeye.images import ImageRepository, encode_image, focus_rectangle
from geodive.comparisons.zoomeye.manifest import load_manifest
from geodive.comparisons.zoomeye.run import (
    ZoomEyeRequest,
    _budget_caps,
    _canonical_output,
    _manifest as run_manifest,
    _parameters,
    _select_queries,
)
from geodive.comparisons.zoomeye.search import (
    EnginePolicy,
    build_tree_index,
    canonical_children,
    confidence_weight,
    run_tiles4_search,
)
from geodive.comparisons.config import CompareConfig, load_compare_config
from geodive.tree import PyramidTree, child_ids
from tests.reference_inventory import require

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


def test_only_two_pinned_engine_policies() -> None:
    assert EnginePolicy.for_engine(LLAVA_MODEL).upper == 0.60
    assert EnginePolicy.for_engine(QWEN3_MODEL).upper == 0.95
    with pytest.raises(ValueError, match="registered ZoomEye engine"):
        EnginePolicy.for_engine("other")


def test_exact_token_transport_and_response_guard(monkeypatch) -> None:
    messages = [{"role": "user", "content": []}]
    request = confidence_request(LLAVA_MODEL, messages)
    assert request["logprob_token_ids"] == [YES_TOKEN_ID, NO_TOKEN_ID]
    assert request["allowed_token_ids"] == [YES_TOKEN_ID, NO_TOKEN_ID]
    assert request["top_logprobs"] == TOP_LOGPROBS == 20
    payload = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "top_logprobs": [
                                {"token": f"token_id:{YES_TOKEN_ID}", "logprob": -0.1},
                                {"token_id": NO_TOKEN_ID, "logprob": -2.0},
                            ]
                        }
                    ]
                }
            }
        ]
    }
    assert parse_logprobs(payload) == (-0.1, -2.0)
    payload["choices"][0]["logprobs"]["content"][0]["top_logprobs"].pop()
    with pytest.raises(RuntimeError, match="exact Yes/No"):
        parse_logprobs(payload)
    client = OpenAIClient("http://example.test", LLAVA_MODEL, "key", concurrency=1, timeout=1)

    async def none_content(*args, **kwargs):
        return {"choices": [{"message": {"content": None}}]}

    monkeypatch.setattr(client, "_request", none_content)
    with pytest.raises(RuntimeError, match="response.content: expected string, got NoneType"):
        asyncio.run(client.generate(messages))


def test_query_selection_rejects_duplicate_subset_indices() -> None:
    rows = [{"subset_index": 3}, {"subset_index": 3}]
    with pytest.raises(ValueError, match="manifest.subset_index: expected unique values, got duplicate 3"):
        _select_queries(rows, [3])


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


def test_depth_weight_saturates_beyond_five_edges() -> None:
    nodes = ["1_0_0"]
    for _ in range(6):
        nodes.append(child_ids(nodes[-1])[0])
    index = build_tree_index(PyramidTree(nodes))
    leaf = nodes[-1]
    assert index.depth[leaf] == 6
    assert index.root_max_depth[nodes[0]] == 5
    assert confidence_weight(index.depth[leaf], index.root_max_depth[nodes[0]]) == 1.0


def test_tiles4_walk_matches_frozen_reference() -> None:
    root = "10_0_0"
    children = child_ids(root)
    grandchild = child_ids(children[0])[0]
    tree = PyramidTree([root, *reversed(children), grandchild])
    scorer = FakeClient()
    assert canonical_children(tree, root) == children
    result = asyncio.run(
        run_tiles4_search(
            tree,
            scorer,
            query=7,
            policy=EnginePolicy(0.5, 0.0, (0.1, 0.1, 0.2)),
            caps={5.0: 2, 10.0: 4, 25.0: 6},
            target_tile=grandchild,
        )
    )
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


def test_image_repository_rejects_duplicate_locations(monkeypatch) -> None:
    monkeypatch.setattr("datasets.load_from_disk", lambda path: {"location": ["10_0_0", "10_0_0"]})
    with pytest.raises(ValueError, match="imagery.location: expected unique values"):
        ImageRepository("fake")


@pytest.mark.parametrize(
    "preset,engine",
    [
        ("zoomeye.llava_caption_first_tiles4", LLAVA_MODEL),
        ("zoomeye.qwen3_caption_first_tiles4", QWEN3_MODEL),
    ],
)
def test_zoom_config_presets_are_registered(preset: str, engine: str) -> None:
    name = "compare_zoomeye_llava.yaml" if "llava" in preset else "compare_zoomeye_qwen3.yaml"
    path = ROOT / "run/configs" / name
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert not {"engine", "model_revision", "kind", "tiles"}.intersection(raw["parameters"])
    config = load_compare_config(path)
    assert isinstance(config, CompareConfig)
    parameters = _parameters(config.parameters)
    assert isinstance(parameters, ZoomEyeParameters)
    assert parameters.engine == engine
    assert parameters.query_indices == tuple(range(50))
    assert parameters.tiles == 4
    assert parameters.k_values == (1, 5, 10)
    assert get_comparison_spec(preset).evaluate.__module__.endswith("zoomeye.run")


@pytest.mark.parametrize("key", ("engine", "model_revision", "kind", "tiles"))
def test_zoom_config_rejects_preset_derived_yaml_keys(tmp_path: Path, key: str) -> None:
    source = ROOT / "run/configs/compare_zoomeye_llava.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw["parameters"][key] = "duplicate"
    path = tmp_path / "zoomeye.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=rf"parameters\.{key}: expected absent \(derived from preset\)",
    ):
        load_compare_config(path)


def test_shipped_zoomeye_budgets_use_shared_exact_caps() -> None:
    tree = type(
        "Tree",
        (),
        {
            "nodes": tuple(range(20_608)),
            "natural_roots": lambda self: tuple(range(256)),
        },
    )()
    assert _budget_caps(tree, (5.0, 10.0, 25.0)) == {
        5.0: 1030,
        10.0: 2060,
        25.0: 5152,
    }


def test_run_manifest_keeps_required_counts(tmp_path: Path) -> None:
    config = load_compare_config(ROOT / "run/configs/compare_zoomeye_llava.yaml")
    tree = PyramidTree(["10_0_0", "10_1_1"])
    request = ZoomEyeRequest(
        config.preset,
        config.run_id,
        config.run_seed,
        _parameters(config.parameters),
        tree,
        {"ordered_gallery_sha256": "digest"},
        (),
        {5.0: 2, 10.0: 2, 25.0: 2},
        "test",
    )
    artifact = run_manifest(
        request,
        [{"complete": True}, {"complete": False}],
    )
    required = {
        "n_nodes",
        "n_roots",
        "seed",
        "run_id",
        "n_queries_requested",
        "n_queries_complete",
        "n_queries_failed",
    }
    assert required <= set(artifact)
    assert [artifact[key] for key in ("n_queries_requested", "n_queries_complete", "n_queries_failed")] == [2, 1, 1]
    assert artifact["model_revision_source"] == "configured_request_not_endpoint_observation"


def test_run_records_follow_comparison_contract() -> None:
    root = "10_0_0"
    child = child_ids(root)[0]
    tree = PyramidTree([root, child])
    parameters = ZoomEyeParameters(
        "zoomeye",
        LLAVA_MODEL,
        "0d50680527681998e456c7b78950205bedd8a068",
        "http://127.0.0.1:8000",
        "EMPTY",
        "manifest",
        "cache",
        "imagery",
        (0,),
        (5.0, 10.0, 25.0),
        1,
        1,
        1.0,
        4,
        (1, 5, 10),
    )
    request = ZoomEyeRequest(
        "zoomeye.llava_caption_first_tiles4",
        "run",
        0,
        parameters,
        tree,
        {"ordered_gallery_sha256": "digest"},
        (),
        {5.0: 1, 10.0: 2, 25.0: 2},
        "test",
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
    path = require(reference_root, "zoomeye_manifest")
    _, rows = load_manifest(path)
    actual = [{"parent_pool_index": row["parent_pool_index"], "inst_id": row["inst_id"]} for row in rows[:50]]
    assert actual == GOLDENS["manifest_first_50"]
