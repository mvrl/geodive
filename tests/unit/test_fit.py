"""Verify target construction and full real-cache fit replay."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from geodive.bounds.bundle import read_head_bundle, restore_head
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.targets import (
    _padded_members,
    exact_descendant_maxima,
    object_ancestor_gaps,
    sampled_subtree_max_targets,
)
from geodive.rng import fit_seed
from geodive.tree import PyramidTree, subtree_members

FIXTURES = Path(__file__).parents[1] / "fixtures"

# CPU-vs-GPU reproduction tolerance for final fit metrics.
CPU_GPU_METRIC_ATOL = 0.005


def _state_hashes(module: torch.nn.Module) -> tuple[str, dict[str, str]]:
    combined = hashlib.sha256()
    tensors = {}
    for key, value in module.state_dict().items():
        payload = value.detach().cpu().numpy().tobytes()
        tensors[key] = hashlib.sha256(payload).hexdigest()
        combined.update(key.encode())
        combined.update(payload)
    return combined.hexdigest(), tensors


def _load_real_fit_inputs(bound_cache_stem: Path):
    with np.load(bound_cache_stem.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    meta = json.loads(bound_cache_stem.with_suffix(".json").read_text())
    tree = PyramidTree(meta["node_ids"], link_mode=meta["link_mode"])
    from geodive.protocol import site_kfold

    fold = site_kfold(tree, arrays["gt"].astype(np.int64), k=3, seed=0, val_frac=0.2)[0]
    train_queries = set(fold.split.train_q.tolist())
    row_mask = np.asarray(
        [int(query) in train_queries for query in arrays["query_idx"]], dtype=np.bool_
    )
    row_fields = ("anc_idx", "gap", "query_idx", "target_score", "dzoom")
    rows = {key: arrays[key][row_mask] for key in row_fields}
    return arrays, tree, fold, rows


@pytest.fixture(scope="module")
def real_fits(bound_cache_stem: Path):
    torch.set_num_threads(4)
    arrays, tree, fold, rows = _load_real_fit_inputs(bound_cache_stem)
    members = subtree_members(tree)
    options = FitOptions(epochs=400)
    fitted = {}
    for name in ("sizeaware", "direct_pinball", "variance_fixedk", "tdm"):
        fitted[name] = fit_head(
            name, arrays["node_emb"], arrays["query_emb"], rows,
            fold.split.train_node_mask, members, base_seed=0, fold=fold.index,
            tree=tree, node_zoom=tree.index_view().zoom, options=options, device="cpu",
        )
    return fitted


def test_padded_and_sampled_targets_preserve_member_order() -> None:
    members = (
        np.asarray([0, 1, 2]), np.asarray([1]), np.asarray([2]),
        np.asarray([3, 4]), np.asarray([4]),
    )
    internal, padded, node_to_row = _padded_members(
        members, np.ones(5, dtype=np.bool_), 3, np.random.default_rng(2)
    )
    np.testing.assert_array_equal(internal, [0, 3])
    np.testing.assert_array_equal(padded[1], [3, 4, 4])
    assert node_to_row == {0: 0, 3: 1}
    nodes = torch.eye(5, dtype=torch.float32)
    queries = torch.asarray([[1.0, 1.0, 0.0, 0.0, 0.0]])
    target = sampled_subtree_max_targets(
        nodes, queries, torch.as_tensor(padded), torch.as_tensor([0])
    )
    torch.testing.assert_close(target, torch.asarray([1.0]))


def test_exact_maxima_and_gap_rows_follow_present_ancestors() -> None:
    tree = PyramidTree(["0_0_0", "1_0_0", "1_0_1"])
    cosine = np.asarray([[0.1, 0.8, 0.3]], dtype=np.float32)
    np.testing.assert_allclose(
        exact_descendant_maxima(cosine, tree), [[0.8, 0.8, 0.3]], atol=1e-7, rtol=0
    )
    nodes = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    queries = np.asarray([[0.0, 1.0]], dtype=np.float32)
    rows = object_ancestor_gaps(queries, ["1_0_0"], nodes, tree)
    np.testing.assert_array_equal(rows["anc_idx"], [0])
    np.testing.assert_allclose(rows["gap"], [1.0])
    np.testing.assert_array_equal(rows["dzoom"], [1])


@pytest.mark.parametrize(
    "name", ["sizeaware", "direct_pinball", "variance_fixedk", "tdm"]
)
@pytest.mark.reference
def test_real_cache_fits_match_frozen_cpu_references(real_fits, name) -> None:
    expected = json.loads((FIXTURES / "head_fit_goldens.json").read_text())[name]
    assert expected["fit_seed"] == fit_seed(0, 0, expected["seed_label"])
    combined, tensors = _state_hashes(real_fits[name][0])
    assert combined == expected["state_sha256"]
    assert tensors == expected["tensor_sha256"]


@pytest.mark.reference
def test_stored_sizeaware_bundle_matches_cpu_fit_claims(
    real_fits, budget_head_bundle: Path
) -> None:
    stored = read_head_bundle(budget_head_bundle).select("sizeaware", 0, 0)
    stored_head = restore_head(stored)
    cpu_head, cpu_metrics = real_fits["sizeaware"]
    cpu_state = cpu_head.state_dict()
    stored_state = stored_head.state_dict()
    assert cpu_state.keys() == stored_state.keys()
    assert {key: tuple(value.shape) for key, value in cpu_state.items()} == {
        key: tuple(value.shape) for key, value in stored_state.items()
    }
    assert stored.fit_metrics is not None
    for key in ("loss", "valid_pct", "bound_mae"):
        assert cpu_metrics[key] == pytest.approx(
            float(stored.fit_metrics[key]), abs=CPU_GPU_METRIC_ATOL, rel=0
        )
