"""Test site-fold replay and shared-draw site bootstrap behavior."""

from __future__ import annotations

import numpy as np
import pytest

from geodive.protocol import paired_site_bootstrap, site_block_indices, site_bootstrap_ci, site_kfold


class _FakeTree:
    """Represent independent root-and-leaf trees."""

    def __init__(self, n_sites: int = 12, per_site: int = 5):
        self.nodes = [(site, child) for site in range(n_sites) for child in range(per_site)]
        self.index_of = {node: index for index, node in enumerate(self.nodes)}
        self.per_site = per_site

    def parent(self, node):
        site, child = node
        return None if child == 0 else (site, 0)

    def children(self, node):
        site, child = node
        return [(site, index) for index in range(1, self.per_site)] if child == 0 else []


def test_every_site_and_query_is_tested_once() -> None:
    tree = _FakeTree()
    gt = np.arange(len(tree.nodes))
    folds = site_kfold(tree, gt, k=3, seed=0)
    tested_roots = np.concatenate([fold.split.test_roots for fold in folds])
    tested_queries = np.concatenate([fold.split.test_q for fold in folds])
    assert len(tested_roots) == len(np.unique(tested_roots))
    assert sorted(tested_roots.tolist()) == sorted(np.unique(folds[0].split.node_root).tolist())
    assert sorted(tested_queries.tolist()) == list(range(len(gt)))


def test_fold_sites_are_disjoint_and_training_nodes_are_strict() -> None:
    tree = _FakeTree()
    gt = np.arange(len(tree.nodes))
    for fold in site_kfold(tree, gt, k=3, seed=2):
        split = fold.split
        assert not np.intersect1d(split.train_roots, split.val_roots).size
        assert not np.intersect1d(split.train_roots, split.test_roots).size
        assert not np.intersect1d(split.val_roots, split.test_roots).size
        held_out = np.concatenate([split.val_roots, split.test_roots])
        assert not np.isin(split.node_root[split.train_node_mask], held_out).any()


def test_nested_validation_keeps_large_training_pool_and_seed_changes() -> None:
    tree = _FakeTree()
    gt = np.arange(len(tree.nodes))
    fold = site_kfold(tree, gt, k=3, seed=0, val_frac=0.2)[0]
    assert len(fold.split.train_roots) > len(np.unique(fold.split.node_root)) / 3
    other = site_kfold(tree, gt, k=3, seed=7)[0]
    assert not np.array_equal(fold.split.test_roots, other.split.test_roots)


@pytest.mark.parametrize("kwargs", [{"k": 1}, {"k": 3, "val_frac": 0.0}, {"k": 99}])
def test_site_kfold_rejects_bad_arguments(kwargs) -> None:
    tree = _FakeTree()
    with pytest.raises(ValueError):
        site_kfold(tree, np.arange(len(tree.nodes)), **kwargs)


GOLDEN = {
    0: [
        ((0, 4, 8, 12, 32), (20,), (16, 24, 28), (0, 1, 2, 3, 4, 5, 6, 7, 16, 17), (10, 11), (8, 9, 12, 13, 14, 15)),
        ((4, 8, 24, 28, 32), (16,), (0, 12, 20), (2, 3, 4, 5, 12, 13, 14, 15, 16, 17), (8, 9), (0, 1, 6, 7, 10, 11)),
        ((0, 12, 20, 24, 28), (16,), (4, 8, 32), (0, 1, 6, 7, 10, 11, 12, 13, 14, 15), (8, 9), (2, 3, 4, 5, 16, 17)),
    ],
    1: [
        ((4, 8, 12, 20, 24), (0,), (16, 28, 32), (2, 3, 4, 5, 6, 7, 10, 11, 12, 13), (0, 1), (8, 9, 14, 15, 16, 17)),
        ((4, 12, 16, 20, 32), (28,), (0, 8, 24), (2, 3, 6, 7, 8, 9, 10, 11, 16, 17), (14, 15), (0, 1, 4, 5, 12, 13)),
        ((0, 8, 16, 24, 32), (28,), (4, 12, 20), (0, 1, 4, 5, 8, 9, 12, 13, 16, 17), (14, 15), (2, 3, 6, 7, 10, 11)),
    ],
    2: [
        ((0, 4, 12, 24, 32), (28,), (8, 16, 20), (0, 1, 2, 3, 6, 7, 12, 13, 16, 17), (14, 15), (4, 5, 8, 9, 10, 11)),
        ((4, 12, 16, 20, 24), (8,), (0, 28, 32), (2, 3, 6, 7, 8, 9, 10, 11, 12, 13), (4, 5), (0, 1, 14, 15, 16, 17)),
        ((0, 16, 20, 28, 32), (8,), (4, 12, 24), (0, 1, 8, 9, 10, 11, 14, 15, 16, 17), (4, 5), (2, 3, 6, 7, 12, 13)),
    ],
}


def _fold_signature(fold) -> tuple[tuple[int, ...], ...]:
    split = fold.split
    return tuple(
        tuple(int(value) for value in array)
        for array in (
            split.train_roots,
            split.val_roots,
            split.test_roots,
            split.train_q,
            split.val_q,
            split.test_q,
        )
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_site_kfold_matches_frozen_source_implementation(seed: int) -> None:
    tree = _FakeTree(n_sites=9, per_site=4)
    gt = np.asarray([site * 4 + offset for site in range(9) for offset in (1, 3)])
    actual = [_fold_signature(fold) for fold in site_kfold(tree, gt, k=3, seed=seed, val_frac=0.2)]
    assert actual == GOLDEN[seed]


def test_site_block_draw_preserves_query_multiplicity() -> None:
    site = np.repeat(np.arange(40), 20)
    indices = site_block_indices(site, np.random.default_rng(0))
    assert len(indices) == len(site)
    counts = np.unique(np.bincount(site[indices], minlength=40))
    assert set(counts.tolist()) <= set(range(0, 41 * 20, 20))


def test_identical_and_uniformly_better_arms() -> None:
    site = np.repeat(np.arange(40), 20)
    baseline = np.random.default_rng(2).random(len(site))
    identical = paired_site_bootstrap(site, baseline, baseline, n_boot=200, seed=0)
    improved = paired_site_bootstrap(site, baseline + 0.1, baseline, n_boot=300, seed=0)
    assert identical.observed == pytest.approx(0.0)
    assert identical.lo <= 0.0 <= identical.hi
    assert not identical.significant
    assert improved.observed == pytest.approx(0.1)
    assert improved.significant and improved.win_rate == 1.0


def test_pairing_cancels_site_difficulty() -> None:
    site = np.repeat(np.arange(40), 20)
    rng = np.random.default_rng(3)
    site_effect = rng.normal(0, 5.0, 40)[site]
    baseline = site_effect + rng.normal(0, 0.1, len(site))
    improved = baseline + 0.2
    paired = paired_site_bootstrap(site, improved, baseline, n_boot=400, seed=0)
    _, lo, hi = site_bootstrap_ci(site, improved, n_boot=400, seed=0)
    assert paired.hi - paired.lo < (hi - lo) / 10
    assert paired.significant


def test_scale_callable_and_length_validation() -> None:
    site = np.repeat(np.arange(20), 5)
    scaled = paired_site_bootstrap(site, np.ones(len(site)), np.zeros(len(site)), n_boot=50, scale=100)
    values = np.random.default_rng(4).random(len(site))
    quantiles = paired_site_bootstrap(
        site,
        lambda index: float(np.quantile(values[index], 0.95)),
        lambda index: float(np.quantile(values[index], 0.50)),
        n_boot=100,
    )
    assert scaled.a_observed == 100.0 and scaled.observed == 100.0
    assert quantiles.observed > 0.0
    with pytest.raises(ValueError, match="a: expected"):
        paired_site_bootstrap(site, np.zeros(3), np.zeros(len(site)))
