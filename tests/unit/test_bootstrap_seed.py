"""Verify bootstrap seed defaults and deterministic resampling."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from geodive.bounds.config import FIT_DEFAULTS
from geodive.config import ConfigError
from geodive.descent import DescentData, RunnerOptions, run_descent
from geodive.descent.config import DESCENT_DEFAULTS, load_descent_config
from geodive.descent.runner import _runner_options
from geodive.rerank.config import load_rerank_config
from geodive.tree import PyramidTree

ROOT = Path(__file__).parents[2]


def _write_with_seed(source: Path, output: Path, seed: int) -> None:
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw["bootstrap_seed"] = seed
    output.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def _synthetic_data() -> DescentData:
    rng = np.random.default_rng(11)
    nodes = [
        node
        for root in range(6)
        for node in (
            f"0_{root}_0",
            f"1_{2 * root}_0",
            f"1_{2 * root}_1",
            f"1_{2 * root + 1}_0",
            f"1_{2 * root + 1}_1",
        )
    ]
    tree = PyramidTree(nodes)
    embeddings = rng.normal(size=(len(tree.nodes), 8)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    targets = np.asarray([root * 5 + 1 for root in range(6)] + [root * 5 + 2 for root in range(6)])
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
    return DescentData(arrays, {"dataset": "synthetic"}, tree, "synthetic")


def test_shipped_recipes_resolve_zero_bootstrap_seed() -> None:
    descent = load_descent_config(ROOT / "run/configs/descent_router.yaml")
    rerank = load_rerank_config(ROOT / "run/configs/rerank_canonical.yaml")
    assert descent.bootstrap_seed == 0
    assert rerank.bootstrap_seed == 0
    assert _runner_options(descent).bootstrap_seed == 0


def test_negative_bootstrap_seed_is_rejected(tmp_path: Path) -> None:
    descent = tmp_path / "descent.yaml"
    rerank = tmp_path / "rerank.yaml"
    _write_with_seed(ROOT / "run/configs/descent_smoke.yaml", descent, -1)
    _write_with_seed(ROOT / "run/configs/rerank_smoke.yaml", rerank, -1)
    message = "bootstrap_seed: expected non-negative integer"
    with pytest.raises(ConfigError, match=message):
        load_descent_config(descent)
    with pytest.raises(ConfigError, match=message):
        load_rerank_config(rerank)


def test_fit_defaults_crosswalk() -> None:
    assert DESCENT_DEFAULTS["fit"]["epochs"] == FIT_DEFAULTS["epochs"]
    assert DESCENT_DEFAULTS["fit"]["batch_pairs"] == FIT_DEFAULTS["sample_sizes"]["positives"]
    assert DESCENT_DEFAULTS["fit"]["max_descendants"] == FIT_DEFAULTS["sample_sizes"]["descendants"]


def test_default_seed_matches_explicit_zero() -> None:
    options = RunnerOptions(
        mode="fixed",
        policies=("cosine", "oracle"),
        seeds=(0,),
        k=2,
        budget_pcts=(25.0, 50.0),
        n_boot=16,
        baseline_policy="cosine",
    )
    default = run_descent(_synthetic_data(), options)
    explicit = run_descent(_synthetic_data(), replace(options, bootstrap_seed=0))
    assert default.paired == explicit.paired
