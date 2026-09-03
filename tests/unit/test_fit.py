"""Verify target construction and full real-cache fit replay."""

from __future__ import annotations

import hashlib
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from geodive.bounds.bundle import read_head_bundle
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.registry import get_head_spec
from geodive.bounds.targets import (
    _padded_members,
    exact_descendant_maxima,
    object_ancestor_gaps,
    sampled_subtree_max_targets,
)
from geodive.rng import fit_seed
from geodive.tree import PyramidTree, subtree_members

FIXTURES = Path(__file__).parents[1] / "fixtures"
HEAD_NAMES = ("sizeaware", "direct_pinball", "variance_fixedk", "tdm")

# Cross-platform reproduction uses the observed CPU-vs-GPU final-metric tolerance.
CROSS_PLATFORM_METRIC_ATOL = 0.005


def _state_hashes(module: torch.nn.Module) -> tuple[str, dict[str, str]]:
    combined = hashlib.sha256()
    tensors = {}
    for key, value in module.state_dict().items():
        payload = value.detach().cpu().numpy().tobytes()
        tensors[key] = hashlib.sha256(payload).hexdigest()
        combined.update(key.encode())
        combined.update(payload)
    return combined.hexdigest(), tensors


def _library_name(config: str, field: str) -> str:
    marker = f"{field}="
    if marker not in config:
        return "unknown"
    return config.split(marker, 1)[1].split(",", 1)[0].strip()


def _platform_fingerprint() -> dict[str, str | int]:
    config = torch.__config__.show()
    return {
        "blas": _library_name(config, "BLAS_INFO"),
        "lapack": _library_name(config, "LAPACK_INFO"),
        "machine": platform.machine(),
        "system": platform.system(),
        "torch_threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
    }


def _fingerprint_difference(reference, current) -> str:
    return "; ".join(
        f"{key}: expected {reference.get(key)!r}, got {current.get(key)!r}"
        for key in sorted(set(reference) | set(current))
        if reference.get(key) != current.get(key)
    )


def _assert_metrics(actual, expected) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, int):
            assert actual[key] == value
        else:
            assert actual[key] == pytest.approx(
                value, abs=CROSS_PLATFORM_METRIC_ATOL, rel=0
            )


def _assert_portable_fit(first, second, expected, reference_fingerprint) -> None:
    combined, tensors = _state_hashes(first[0])
    repeated, _ = _state_hashes(second[0])
    assert combined == repeated
    current_fingerprint = _platform_fingerprint()
    if current_fingerprint == reference_fingerprint:
        assert combined == expected["state_sha256"]
        assert tensors == expected["tensor_sha256"]
        return
    difference = _fingerprint_difference(reference_fingerprint, current_fingerprint)
    warnings.warn(
        f"fit golden platform fingerprint differs: {difference}",
        pytest.PytestWarning,
        stacklevel=2,
    )
    _assert_metrics(first[1], expected["final_metrics"])


def _load_real_fit_inputs(reference_root: Path):
    stem = reference_root / "results/bound_cache/cropmid_final_dense20k"
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    meta = json.loads(stem.with_suffix(".json").read_text())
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
def real_fits(reference_root: Path):
    torch.set_num_threads(4)
    arrays, tree, fold, rows = _load_real_fit_inputs(reference_root)
    members = subtree_members(tree)
    options = FitOptions(epochs=400)
    fitted = {}
    for name in HEAD_NAMES:
        fitted[name] = tuple(
            fit_head(
                name, arrays["node_emb"], arrays["query_emb"], rows,
                fold.split.train_node_mask, members, base_seed=0, fold=fold.index,
                tree=tree, node_zoom=tree.index_view().zoom, options=options,
                device="cpu",
            )
            for _ in range(2)
        )
    return fitted


@pytest.fixture(scope="module")
def real_tdm_base_fits(reference_root: Path):
    torch.set_num_threads(4)
    arrays, tree, fold, rows = _load_real_fit_inputs(reference_root)
    options = FitOptions(epochs=400, seed_override=0)
    return tuple(
        fit_head(
            "tdm", arrays["node_emb"], arrays["query_emb"], rows,
            fold.split.train_node_mask, subtree_members(tree), base_seed=0,
            fold=fold.index, tree=tree, node_zoom=tree.index_view().zoom,
            options=options, device="cpu",
        )
        for _ in range(2)
    )


def _tiny_fit():
    tree = PyramidTree(["0_0_0", "1_0_0", "1_0_1"])
    nodes = np.asarray([[1.0, 0.0], [0.8, 0.2], [0.1, 0.9]], dtype=np.float32)
    queries = np.asarray([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    rows = {
        "anc_idx": np.asarray([0, 0], dtype=np.int64),
        "query_idx": np.asarray([0, 1], dtype=np.int64),
    }
    return fit_head(
        "direct_pinball", nodes, queries, rows, np.ones(3, dtype=np.bool_),
        subtree_members(tree), base_seed=4, fold=0, tree=tree,
        node_zoom=tree.index_view().zoom,
        options=FitOptions(epochs=3, batch_pairs=2, max_descendants=2),
    )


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
    "name", HEAD_NAMES
)
@pytest.mark.reference
def test_real_cache_fits_match_frozen_cpu_references(real_fits, name) -> None:
    golden = json.loads((FIXTURES / "head_fit_goldens.json").read_text())
    expected = golden[name]
    assert expected["fit_seed"] == fit_seed(0, 0, expected["seed_label"])
    _assert_portable_fit(
        real_fits[name][0], real_fits[name][1], expected,
        golden["platform_fingerprint"],
    )


def test_cross_platform_fit_uses_metric_tolerance(monkeypatch) -> None:
    first, second = _tiny_fit(), _tiny_fit()
    reference_fingerprint = _platform_fingerprint()
    expected_metrics = dict(first[1])
    expected_metrics["loss"] += CROSS_PLATFORM_METRIC_ATOL / 2
    expected = {
        "final_metrics": expected_metrics,
        "state_sha256": "cross-platform-sentinel",
        "tensor_sha256": {},
    }
    monkeypatch.setattr(platform, "machine", lambda: "other-machine")
    with pytest.warns(pytest.PytestWarning, match="machine: expected"):
        _assert_portable_fit(first, second, expected, reference_fingerprint)


@pytest.mark.reference
def test_corrected_tdm_fit_matches_frozen_old_path(real_fits) -> None:
    fixture = json.loads((FIXTURES / "head_fit_goldens.json").read_text())
    expected = fixture["tdm"]
    assert dict(get_head_spec("tdm").fit_kwargs) == expected["fit_kwargs"]
    _assert_metrics(real_fits["tdm"][0][1], expected["final_metrics"])


@pytest.mark.reference
def test_tdm_base_seed_fit_matches_frozen_old_path(real_tdm_base_fits) -> None:
    fixture = json.loads((FIXTURES / "head_fit_goldens.json").read_text())
    expected = fixture["tdm_base_seed"]
    assert expected["fit_seed"] == 0
    _assert_portable_fit(
        real_tdm_base_fits[0], real_tdm_base_fits[1], expected,
        fixture["platform_fingerprint"],
    )


@pytest.mark.reference
def test_stored_sizeaware_device_difference_is_exactly_characterized(
    real_fits, reference_root: Path,
) -> None:
    path = reference_root / "results_pull/unified_2026-08-28/router_all_arms.heads.pt"
    stored = read_head_bundle(path).select("sizeaware", 0, 0)
    actual = real_fits["sizeaware"][0][0].state_dict()
    assert actual.keys() == stored.state_dict.keys()
    expected_max = {
        "head.0.weight": 0.18834705650806427,
        "head.0.bias": 0.04360227286815643,
        "head.2.weight": 0.22697056829929352,
        "head.2.bias": 4.389137029647827e-05,
    }
    observed = {
        key: float((value.detach().cpu() - stored.state_dict[key]).abs().max())
        for key, value in actual.items()
    }
    assert max(observed.values()) > 1e-6
    assert observed == pytest.approx(expected_max, abs=1e-9, rel=0)
