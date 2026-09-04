"""Protect descent policy registration and bitwise-compatible dispatch."""

import hashlib

import numpy as np

from geodive.descent import DescentData, RunnerOptions, run_descent
from geodive.descent import core, policies
from geodive.descent.search import (
    AttentionSamplingSearch,
    GreedyPathSearch,
    LevelSyncTopKSearch,
    ZoomSearchTransplantSearch,
)
from geodive.tree import PyramidTree


def _synthetic_data() -> tuple[DescentData, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    nodes = [
        node
        for root in range(6)
        for node in (
            f"0_{root}_0", f"1_{2 * root}_0", f"1_{2 * root}_1",
            f"1_{2 * root + 1}_0", f"1_{2 * root + 1}_1",
        )
    ]
    tree = PyramidTree(nodes)
    embeddings = rng.normal(size=(len(tree.nodes), 8)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    targets = np.asarray([root * 5 + 1 for root in range(6)] +
                         [root * 5 + 2 for root in range(6)])
    arrays = {
        "node_emb": embeddings,
        "query_emb": embeddings[targets].copy(),
        "gt": targets,
        "size_fracs": np.ones(len(targets), np.float32),
        "anc_idx": np.asarray([target // 5 * 5 for target in targets]),
        "gap": np.ones(len(targets), np.float32),
        "query_idx": np.arange(len(targets)),
        "target_score": np.ones(len(targets), np.float32),
        "dzoom": np.ones(len(targets), np.int64),
    }
    return DescentData(arrays, {"dataset": "synthetic"}, tree, "synthetic"), embeddings, targets


def test_core_reexports_policy_objects() -> None:
    assert core._zoomeye_priority is policies.zoomeye_priority
    for name in (
        "ZOOMEYE_BIASES", "VARIANCE_KAPPAS", "BLOM_SCALES",
        "VARIANCE_POLICIES", "FIT_FREE_POLICIES",
    ):
        assert getattr(core, name) is getattr(policies, name)


def test_zoomeye_policy_catalog_is_frozen() -> None:
    assert sorted(policies.ZOOMEYE_BIASES) == [
        "zoomeye_b00", "zoomeye_b02", "zoomeye_b04", "zoomeye_b06",
        "zoomeye_b08", "zoomeye_b10",
    ]
    assert policies.ZOOMEYE_BIASES["zoomeye_b04"] == 0.4


def test_policy_scores_and_records_match_pre_refactor_digests() -> None:
    data, embeddings, _ = _synthetic_data()
    cosine = data.arrays["query_emb"] @ embeddings.T
    depth = data.tree.index_view().depth.astype(np.float32)
    priority = policies.zoomeye_priority(cosine, cosine[:, ::-1].copy(), depth, 0.4)
    assert hashlib.sha256(priority.tobytes()).hexdigest() == (
        "ad2985bd456d4deb942234d4a6bec285bec6f285beea2a8249cb129ff80ad3a2"
    )
    options = RunnerOptions(
        mode="fixed", policies=("cosine", "sizeaware", "oracle"), seeds=(0,), k=2,
        budget_pcts=(25.0, 50.0), n_boot=16, baseline_policy="sizeaware",
        record_visits=True,
    )
    result = run_descent(data, options)
    blob = b"".join(
        np.ascontiguousarray(result.records.columns[key]).tobytes()
        for key in sorted(result.records.columns)
    )
    assert hashlib.sha256(blob).hexdigest() == (
        "65b62d005a3fd775559b8e611f0e3616632d6723c6fc9f82bdc7865a96e2c827"
    )


def test_policy_fit_dependencies_and_unknown_name() -> None:
    assert policies.fit_policy_names(
        ("cosine", "zoomeye_b04", "variance_blom", "oracle")
    ) == ("direct_pinball", "variance_fixedk")
    assert policies.is_registered_policy("nonsense") is False


def test_search_names_are_descriptive_labels() -> None:
    # The authoritative selector keys live in geodive/comparisons/mechanisms.py.
    assert AttentionSamplingSearch.name == "attention_sampling"
    assert LevelSyncTopKSearch.name == "levelsync_topk"
    assert GreedyPathSearch.name == "greedy_path"
    assert ZoomSearchTransplantSearch.name == "zoomsearch_transplant"
    assert ZoomSearchTransplantSearch.name != "zoomsearch"
