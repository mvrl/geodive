"""Build quadtree-root-blocked folds and bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SiteSplit:
    """Store query, node, and root membership for one quadtree-root split."""

    train_q: np.ndarray
    val_q: np.ndarray
    test_q: np.ndarray
    train_node_mask: np.ndarray
    node_root: np.ndarray
    train_roots: np.ndarray
    val_roots: np.ndarray
    test_roots: np.ndarray

    def summary(self) -> str:
        """Return a compact split-size summary."""
        return (
            f"sites {len(self.train_roots)}/{len(self.val_roots)}/{len(self.test_roots)} "
            f"(train/val/test) | queries {len(self.train_q)}/{len(self.val_q)}/"
            f"{len(self.test_q)} | train nodes {int(self.train_node_mask.sum())}"
        )


@dataclass(frozen=True)
class Fold:
    """Identify one held-out fold and its nested validation split."""

    index: int
    k: int
    seed: int
    split: SiteSplit

    def summary(self) -> str:
        """Return a compact fold summary."""
        return f"fold {self.index + 1}/{self.k} (seed {self.seed}) | {self.split.summary()}"


@dataclass(frozen=True)
class BootstrapResult:
    """Store a paired site-bootstrap estimate and interval."""

    observed: float
    median: float
    lo: float
    hi: float
    win_rate: float
    alpha: float
    n_boot: int
    a_observed: float
    b_observed: float

    @property
    def significant(self) -> bool:
        """Return whether the interval excludes zero."""
        return self.lo > 0.0 or self.hi < 0.0

    def as_dict(self) -> dict[str, float | int | bool]:
        """Return the stable summary mapping."""
        return {
            "a": round(self.a_observed, 3),
            "b": round(self.b_observed, 3),
            "delta": round(self.observed, 3),
            "ci_lo": round(self.lo, 3),
            "ci_hi": round(self.hi, 3),
            "win_rate": round(self.win_rate, 4),
            "significant": bool(self.significant),
            "n_boot": self.n_boot,
        }


def node_root_index(tree: Any) -> np.ndarray:
    """Return the root-node index for every node in a forest."""
    root = np.full(len(tree.nodes), -1, dtype=np.int64)
    for node in tree.nodes:
        chain: list[int] = []
        current = node
        while True:
            current_index = tree.index_of[current]
            if root[current_index] >= 0:
                root_index = root[current_index]
                break
            parent = tree.parent(current)
            if parent is None:
                root_index = current_index
                break
            chain.append(current_index)
            current = parent
        root[tree.index_of[node]] = root_index
        for index in chain:
            root[index] = root_index
    return root


def _query_indices(query_roots: np.ndarray, roots: np.ndarray) -> np.ndarray:
    return np.sort(np.where(np.isin(query_roots, roots))[0])


def _make_split(
    node_root: np.ndarray,
    query_roots: np.ndarray,
    train_roots: np.ndarray,
    val_roots: np.ndarray,
    test_roots: np.ndarray,
    strict_nodes: bool,
) -> SiteSplit:
    train_q = _query_indices(query_roots, train_roots)
    val_q = _query_indices(query_roots, val_roots)
    test_q = _query_indices(query_roots, test_roots)
    mask = np.isin(node_root, train_roots) if strict_nodes else np.ones(len(node_root), dtype=bool)
    return SiteSplit(train_q, val_q, test_q, mask, node_root, train_roots, val_roots, test_roots)


def site_kfold(
    tree: Any,
    gt: Sequence[int],
    *,
    k: int = 3,
    seed: int = 0,
    val_frac: float = 0.2,
    strict_nodes: bool = True,
) -> list[Fold]:
    """Replay quadtree-root fold RNG and nested validation semantics."""
    if k < 2:
        raise ValueError(f"k: expected integer at least 2, got {k}")
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac: expected value in (0, 1), got {val_frac}")
    targets = np.asarray(gt, dtype=np.int64)
    node_root = node_root_index(tree)
    roots = np.unique(node_root)
    if len(roots) < k:
        raise ValueError(f"roots: expected at least {k} sites, got {len(roots)}")
    permutation = roots.copy()
    np.random.default_rng(int(seed)).shuffle(permutation)
    fold_of = np.arange(len(permutation)) % k
    query_roots = node_root[targets]
    folds: list[Fold] = []
    for index in range(k):
        test_roots = np.sort(permutation[fold_of == index])
        remaining = permutation[fold_of != index]
        n_val = max(1, int(round(val_frac * len(remaining))))
        val_roots, train_roots = np.sort(remaining[:n_val]), np.sort(remaining[n_val:])
        if len(train_roots) == 0:
            raise ValueError(f"val_frac: expected remaining training sites for k={k}, got {val_frac}")
        split = _make_split(node_root, query_roots, train_roots, val_roots, test_roots, strict_nodes)
        if min(len(split.train_q), len(split.val_q), len(split.test_q)) == 0:
            raise ValueError(f"fold[{index}]: expected non-empty query splits, got empty")
        folds.append(Fold(index=index, k=k, seed=int(seed), split=split))
    return folds


def _site_blocks(site: np.ndarray) -> list[np.ndarray]:
    _, inverse = np.unique(site, return_inverse=True)
    return [np.where(inverse == index)[0] for index in range(int(inverse.max()) + 1)] if len(site) else []


def site_block_indices(site: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw sites with replacement and retain every query in each draw."""
    blocks = _site_blocks(np.asarray(site))
    draw = rng.integers(0, len(blocks), size=len(blocks)) if blocks else np.empty(0, dtype=np.int64)
    return np.concatenate([blocks[index] for index in draw]) if len(draw) else np.empty(0, np.int64)


def _resample_draws(site: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(int(seed))
    for _ in range(n_boot):
        yield site_block_indices(site, rng)


def _statistic(values: Sequence[float] | Callable[[np.ndarray], float]) -> Callable[[np.ndarray], float]:
    if callable(values):
        return values
    array = np.asarray(values, dtype=np.float64)
    return lambda indices: float(array[indices].mean())


def _validate_bootstrap(site: np.ndarray, n_boot: int, alpha: float) -> None:
    if len(site) == 0:
        raise ValueError("site: expected at least one record, got empty")
    if n_boot <= 0:
        raise ValueError(f"n_boot: expected positive integer, got {n_boot}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha: expected value in (0, 1), got {alpha}")


def paired_site_bootstrap(
    site: Sequence[int],
    a: Sequence[float] | Callable[[np.ndarray], float],
    b: Sequence[float] | Callable[[np.ndarray], float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    scale: float = 1.0,
) -> BootstrapResult:
    """Bootstrap a paired difference using one shared site draw per replicate."""
    sites = np.asarray(site)
    _validate_bootstrap(sites, n_boot, alpha)
    if not callable(a) and len(a) != len(sites):
        raise ValueError(f"a: expected {len(sites)} values, got {len(a)}")
    if not callable(b) and len(b) != len(sites):
        raise ValueError(f"b: expected {len(sites)} values, got {len(b)}")
    stat_a, stat_b = _statistic(a), _statistic(b)
    all_indices = np.arange(len(sites))
    a_observed = stat_a(all_indices) * scale
    b_observed = stat_b(all_indices) * scale
    deltas = np.asarray(
        [(stat_a(draw) - stat_b(draw)) * scale for draw in _resample_draws(sites, n_boot, seed)],
        dtype=np.float64,
    )
    return BootstrapResult(
        observed=a_observed - b_observed,
        median=float(np.median(deltas)),
        lo=float(np.quantile(deltas, alpha / 2)),
        hi=float(np.quantile(deltas, 1 - alpha / 2)),
        win_rate=float((deltas > 0).mean()),
        alpha=alpha,
        n_boot=n_boot,
        a_observed=a_observed,
        b_observed=b_observed,
    )


def site_bootstrap_ci(
    site: Sequence[int],
    values: Sequence[float] | Callable[[np.ndarray], float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    scale: float = 1.0,
) -> tuple[float, float, float]:
    """Provide the absolute interval companion imported by paper aggregation."""
    sites = np.asarray(site)
    _validate_bootstrap(sites, n_boot, alpha)
    if not callable(values) and len(values) != len(sites):
        raise ValueError(f"values: expected {len(sites)} values, got {len(values)}")
    statistic = _statistic(values)
    observed = statistic(np.arange(len(sites))) * scale
    draws = np.asarray(
        [statistic(draw) * scale for draw in _resample_draws(sites, n_boot, seed)],
        dtype=np.float64,
    )
    return observed, float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))
