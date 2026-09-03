"""Provide exact-cap and whole-child-batch quadtree search strategies."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np
import torch

from geodive.costs import TraversalCost
from geodive.tree import PyramidTree, TreeIndexView


class SearchRule(str, Enum):
    """Name the registered traversal rules."""

    BEST_FIRST = "best_first"
    BEAM = "beam"
    ATTENTION_SAMPLING = "attention_sampling"
    LEVELSYNC_TOPK = "levelsync_topk"
    GREEDY_PATH = "greedy_path"
    ZOOMSEARCH_TRANSPLANT = "zoomsearch_transplant"


@dataclass(frozen=True)
class SearchResult:
    """Store ranked results, visit sequences, and typed cap accounting."""

    topk_idx: np.ndarray
    topk_score: np.ndarray
    visits: tuple[np.ndarray, ...]
    costs: tuple[TraversalCost, ...]

    @property
    def n_scored(self) -> np.ndarray:
        """Return realized node counts for compatibility with search consumers."""
        return np.asarray([cost.realized_cap for cost in self.costs], dtype=np.int64)

    @property
    def requested_caps(self) -> tuple[int | None, ...]:
        """Return requested caps without collapsing uncapped beam runs."""
        return tuple(cost.requested_cap for cost in self.costs)

    @property
    def realized_caps(self) -> tuple[int, ...]:
        """Return realized whole-node counts."""
        return tuple(cost.realized_cap for cost in self.costs)


class SearchStrategy(Protocol):
    """Define the shared strategy call contract."""

    def search(
        self,
        bound_mat: np.ndarray,
        retr_mat: np.ndarray,
        tree: PyramidTree,
        roots: Sequence[str | int],
        *,
        k: int,
        budget: int | None,
        query_ids: Sequence[int] | None = None,
    ) -> SearchResult: ...


def cosine_matrices(
    query_emb: np.ndarray,
    node_emb: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    batch_size: int | None = None,
) -> np.ndarray:
    """Compute float32 query-node cosine products on the configured Torch device."""
    query = np.asarray(query_emb, dtype=np.float32)
    nodes = np.asarray(node_emb, dtype=np.float32)
    if query.ndim != 2 or nodes.ndim != 2 or query.shape[1] != nodes.shape[1]:
        raise ValueError(f"embeddings: expected aligned [Q, D] and [N, D], got {query.shape} and {nodes.shape}")
    if batch_size is not None and batch_size <= 0:
        raise ValueError(f"batch_size: expected positive integer or None, got {batch_size}")
    selected = torch.device(device)
    node_tensor = torch.as_tensor(nodes, device=selected)
    step = len(query) if batch_size is None else int(batch_size)
    rows = []
    with torch.no_grad():
        for start in range(0, len(query), max(step, 1)):
            current = torch.as_tensor(query[start : start + step], device=selected)
            rows.append((current @ node_tensor.T).cpu().numpy())
    return np.concatenate(rows, axis=0) if rows else np.empty((0, len(nodes)), dtype=np.float32)


def _validate_order_inputs(
    roots: Sequence[int], children: Sequence[Sequence[int]], priority: np.ndarray, cap: int
) -> tuple[list[int], np.ndarray]:
    scores = np.asarray(priority, dtype=np.float32)
    root_list = [int(value) for value in roots]
    if scores.ndim != 1 or len(children) != len(scores):
        raise ValueError(f"priority: expected [N] aligned with {len(children)} child rows, got {scores.shape}")
    if len(set(root_list)) != len(root_list) or any(value < 0 or value >= len(scores) for value in root_list):
        raise ValueError(f"roots: expected unique indices in [0, {len(scores)}), got {root_list}")
    if cap < len(root_list):
        raise ValueError(f"cap: expected at least {len(root_list)} roots, got {cap}")
    return root_list, scores


def bestfirst_order(
    roots: Sequence[int], children: Sequence[Sequence[int]], priority: np.ndarray, cap: int
) -> list[int]:
    """Return the exact prefix produced by global best-first expansion."""
    root_list, scores = _validate_order_inputs(roots, children, priority, int(cap))
    heap = [(-float(scores[root]), root) for root in root_list]
    heapq.heapify(heap)
    seen = set(root_list)
    order = list(root_list)
    while heap and len(order) < cap:
        _, node = heapq.heappop(heap)
        for child_value in children[node]:
            child = int(child_value)
            if child in seen:
                continue
            seen.add(child)
            order.append(child)
            heapq.heappush(heap, (-float(scores[child]), child))
            if len(order) >= cap:
                break
    return order


def _push_topk_score(heap: list[float], score: float, k: int) -> None:
    value = float(score)
    if len(heap) < k:
        heapq.heappush(heap, value)
    elif value > heap[0]:
        heapq.heapreplace(heap, value)


def kth_best_visited_score(scores: Sequence[float], k: int = 1) -> float | None:
    """Return the kth-largest score or None before k values are available."""
    if k <= 0:
        raise ValueError(f"k: expected positive integer, got {k}")
    topk: list[float] = []
    for score in scores:
        _push_topk_score(topk, float(score), k)
    return topk[0] if len(topk) == k else None


def adaptive_order(
    roots: Sequence[int],
    children: Sequence[Sequence[int]],
    priority: np.ndarray,
    cosine: np.ndarray,
    tau: float,
    cap: int,
    *,
    stop_k: int = 1,
) -> list[int]:
    """Stop when the best frontier bound cannot clear the kth cosine by tau."""
    root_list, bounds = _validate_order_inputs(roots, children, priority, int(cap))
    retrieval = np.asarray(cosine, dtype=np.float32)
    if retrieval.shape != bounds.shape:
        raise ValueError(f"cosine: expected shape {bounds.shape}, got {retrieval.shape}")
    if stop_k <= 0:
        raise ValueError(f"stop_k: expected positive integer, got {stop_k}")
    if not np.isfinite(tau):
        raise ValueError(f"tau: expected finite value, got {tau}")
    frontier = [(-float(bounds[root]), root) for root in root_list]
    heapq.heapify(frontier)
    incumbent: list[float] = []
    for root in root_list:
        _push_topk_score(incumbent, retrieval[root], stop_k)
    order, seen = list(root_list), set(root_list)
    while frontier and len(order) < cap:
        negative_bound, node = heapq.heappop(frontier)
        kth = incumbent[0] if len(incumbent) == stop_k else None
        if kth is not None and -negative_bound <= kth - float(tau):
            break
        for child_value in children[node]:
            child = int(child_value)
            if child in seen:
                continue
            seen.add(child)
            order.append(child)
            _push_topk_score(incumbent, retrieval[child], stop_k)
            heapq.heappush(frontier, (-float(bounds[child]), child))
            if len(order) >= cap:
                break
    return order


def plain_rank(cosine: np.ndarray, target: int, visited: Sequence[int]) -> tuple[int, int]:
    """Return reach and strict-greater target rank over one visited sequence."""
    scores = np.asarray(cosine, dtype=np.float32)
    nodes = np.asarray(visited, dtype=np.int64)
    if scores.ndim != 1 or not 0 <= int(target) < len(scores):
        raise ValueError(f"target: expected index into one-dimensional cosine row, got {target}")
    if nodes.ndim != 1 or np.any((nodes < 0) | (nodes >= len(scores))):
        raise ValueError(f"visited: expected indices in [0, {len(scores)}), got invalid values")
    reached = bool(np.any(nodes == int(target)))
    rank = int((scores[nodes] > scores[int(target)]).sum()) + 1 if reached else len(nodes) + 1
    return int(reached), rank


def beam_order(
    roots: Sequence[int], children: Sequence[Sequence[int]], priority: np.ndarray, width: int
) -> list[int]:
    """Run width-only level-wise beam search to frontier exhaustion."""
    root_list, scores = _validate_order_inputs(roots, children, priority, len(priority))
    if width <= 0:
        raise ValueError(f"width: expected positive integer, got {width}")
    encoded = list(root_list)
    frontier = sorted(root_list, key=lambda node: -float(scores[node]))[: int(width)]
    while frontier:
        candidates = [int(child) for node in frontier for child in children[node]]
        if not candidates:
            break
        encoded.extend(candidates)
        candidates.sort(key=lambda node: -float(scores[node]))
        frontier = candidates[: int(width)]
    return encoded


def _root_indices(tree: PyramidTree, roots: Sequence[str | int]) -> list[int]:
    output = []
    for root in roots:
        if isinstance(root, str):
            if root not in tree.index_of:
                raise ValueError(f"roots: expected tree nodes, got {root!r}")
            output.append(tree.index_of[root])
        else:
            output.append(int(root))
    if len(set(output)) != len(output) or any(index < 0 or index >= len(tree.nodes) for index in output):
        raise ValueError(f"roots: expected unique indices in [0, {len(tree.nodes)}), got {output}")
    return output


def _requested_budget(budget: int | None, n_nodes: int, n_roots: int) -> int:
    requested = n_nodes if budget is None else int(budget)
    if requested < n_roots:
        raise ValueError(f"budget: expected at least {n_roots} roots, got {requested}")
    return requested


def _validate_search(
    bound_mat: np.ndarray, retr_mat: np.ndarray, tree: PyramidTree, k: int
) -> tuple[np.ndarray, np.ndarray]:
    bound = np.asarray(bound_mat, dtype=np.float32)
    retrieval = np.asarray(retr_mat, dtype=np.float32)
    expected = (bound.shape[0], len(tree.nodes)) if bound.ndim == 2 else None
    if bound.ndim != 2 or retrieval.shape != expected:
        raise ValueError(f"score matrices: expected matching [Q, {len(tree.nodes)}], got {bound.shape} and {retrieval.shape}")
    if k <= 0:
        raise ValueError(f"k: expected positive integer, got {k}")
    return bound, retrieval


def _collect_topk(visited: np.ndarray, retrieval: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    output_idx = np.full(k, -1, dtype=np.int64)
    output_score = np.full(k, -np.inf, dtype=np.float32)
    if not len(visited):
        return output_idx, output_score
    scores = np.asarray(retrieval[visited], dtype=np.float32)
    take = min(int(k), len(visited))
    order = np.lexsort((-visited, -scores))[:take]
    output_idx[:take] = visited[order]
    output_score[:take] = scores[order]
    return output_idx, output_score


def _search_result(
    visits: Sequence[Sequence[int]], retrieval: np.ndarray, k: int, requested: int | None
) -> SearchResult:
    rows = tuple(np.asarray(row, dtype=np.int64) for row in visits)
    top_idx = np.full((len(rows), k), -1, dtype=np.int64)
    top_score = np.full((len(rows), k), -np.inf, dtype=np.float32)
    for index, row in enumerate(rows):
        top_idx[index], top_score[index] = _collect_topk(row, retrieval[index], k)
    costs = tuple(TraversalCost(requested, len(row)) for row in rows)
    return SearchResult(top_idx, top_score, rows, costs)


class BestFirstSearch:
    """Run exact-cap global best-first traversal."""

    name = SearchRule.BEST_FIRST.value

    def search(self, bound_mat, retr_mat, tree, roots, *, k, budget, query_ids=None) -> SearchResult:
        del query_ids
        bound, retrieval = _validate_search(bound_mat, retr_mat, tree, k)
        root_idx = _root_indices(tree, roots)
        requested = _requested_budget(budget, len(tree.nodes), len(root_idx))
        visits = [bestfirst_order(root_idx, tree.index_view().children, row, requested) for row in bound]
        return _search_result(visits, retrieval, k, requested)


def _beam_capped(
    roots: Sequence[int], view: TreeIndexView, priority: np.ndarray, width: int, cap: int
) -> list[int]:
    root_list, scores = _validate_order_inputs(roots, view.children, priority, cap)
    order, frontier = list(root_list), list(root_list)
    while frontier and len(order) < cap:
        selected = sorted(frontier, key=lambda node: (float(scores[node]), int(node)), reverse=True)[:width]
        candidates = []
        for node in selected:
            children = view.children[node]
            if len(children) and len(order) < cap:
                batch = [int(child) for child in children]
                order.extend(batch)
                candidates.extend(batch)
        frontier = candidates
    return order


class BeamSearch:
    """Run stable level-wise beam search with whole-child-batch charging."""

    name = SearchRule.BEAM.value

    def __init__(self, beam: int = 8) -> None:
        if beam <= 0:
            raise ValueError(f"beam: expected positive integer, got {beam}")
        self.beam = int(beam)

    def search(self, bound_mat, retr_mat, tree, roots, *, k, budget, query_ids=None) -> SearchResult:
        del query_ids
        bound, retrieval = _validate_search(bound_mat, retr_mat, tree, k)
        root_idx = _root_indices(tree, roots)
        view = tree.index_view()
        if budget is None:
            visits = [beam_order(root_idx, view.children, row, self.beam) for row in bound]
        else:
            requested = _requested_budget(budget, len(tree.nodes), len(root_idx))
            visits = [_beam_capped(root_idx, view, row, self.beam, requested) for row in bound]
        return _search_result(visits, retrieval, k, None if budget is None else int(budget))


def _attention_ancestors(view: TreeIndexView, roots: Sequence[int], level: int) -> tuple[np.ndarray, np.ndarray]:
    root_set = set(roots)
    samples = np.asarray(
        [index for index in np.flatnonzero(view.is_leaf) if int(index) not in root_set],
        dtype=np.int64,
    )
    ancestors = np.empty(len(samples), dtype=np.int64)
    for output_index, node in enumerate(samples):
        current = int(node)
        while view.depth[current] > level and view.parent[current] >= 0:
            current = int(view.parent[current])
        ancestors[output_index] = current
    return samples, ancestors


def _sampling_probabilities(logits: np.ndarray, temperature: float) -> np.ndarray | None:
    values = np.asarray(logits, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return None
    values = np.where(finite, values, float(values[finite].min()))
    values = (values - values.max()) / temperature
    weights = np.exp(np.clip(values, -745.0, 0.0))
    total = float(weights.sum())
    return weights / total if total > 0.0 else None


class AttentionSamplingSearch:
    """Sample leaves from coarse-ancestor attention without replacement."""

    name = SearchRule.ATTENTION_SAMPLING.value

    def __init__(self, temperature: float = 1.0, ancestor_level: int = 0, seed: int = 0) -> None:
        if not np.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature: expected positive finite value, got {temperature}")
        if ancestor_level < 0:
            raise ValueError(f"ancestor_level: expected non-negative integer, got {ancestor_level}")
        self.temperature, self.ancestor_level, self.seed = float(temperature), int(ancestor_level), int(seed)

    def search(self, bound_mat, retr_mat, tree, roots, *, k, budget, query_ids=None) -> SearchResult:
        bound, retrieval = _validate_search(bound_mat, retr_mat, tree, k)
        root_idx = _root_indices(tree, roots)
        requested = _requested_budget(budget, len(tree.nodes), len(root_idx))
        samples, ancestors = _attention_ancestors(tree.index_view(), root_idx, self.ancestor_level)
        take = min(len(samples), max(0, requested - len(root_idx)))
        stable_ids = range(len(bound)) if query_ids is None else query_ids
        if len(stable_ids) != len(bound):
            raise ValueError(f"query_ids: expected {len(bound)} values, got {len(stable_ids)}")
        visits = []
        for row, query_id in enumerate(stable_ids):
            probabilities = _sampling_probabilities(bound[row, ancestors], self.temperature)
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(query_id)]))
            chosen = rng.choice(samples, size=take, replace=False, p=probabilities) if take else []
            visits.append([*root_idx, *np.asarray(chosen, dtype=np.int64).tolist()])
        return _search_result(visits, retrieval, k, requested)


class LevelSyncTopKSearch(BeamSearch):
    """Apply the named top-k-per-level beam rule."""

    name = SearchRule.LEVELSYNC_TOPK.value

    def __init__(self, topk: int = 8) -> None:
        super().__init__(beam=topk)
        self.topk = self.beam


class GreedyPathSearch(BeamSearch):
    """Follow one global path while paying for every child choice."""

    name = SearchRule.GREEDY_PATH.value

    def __init__(self) -> None:
        super().__init__(beam=1)


def _zoom_priorities(
    bound: np.ndarray, retrieval: np.ndarray, indices: np.ndarray, depth: np.ndarray, bias: float
) -> np.ndarray:
    node_depth = depth[indices].astype(np.float64) + 1.0
    weight = (1.0 - bias) * (1.0 - np.exp2(-(node_depth - 1.0))) + bias
    fused = (1.0 - weight) * retrieval[indices] + weight * bound[indices]
    return 1.0 / (1.0 + np.exp(-np.clip(fused, -60.0, 60.0)))


def _zoom_order(
    roots: Sequence[int], view: TreeIndexView, bound: np.ndarray, retrieval: np.ndarray,
    cap: int, threshold: float, bias: float, max_branches: int,
) -> list[int]:
    order = list(roots)
    root_array = np.asarray(roots, dtype=np.int64)
    priorities = _zoom_priorities(bound, retrieval, root_array, view.depth, bias)
    frontier = list(zip((-priorities).tolist(), order))
    heapq.heapify(frontier)
    while frontier and len(order) < cap:
        _, node = heapq.heappop(frontier)
        children = view.children[node]
        if not len(children):
            continue
        order.extend(int(child) for child in children)
        scores = _zoom_priorities(bound, retrieval, children, view.depth, bias)
        keep = np.flatnonzero(scores >= threshold)
        ranked = np.lexsort((-children, -scores))
        if len(keep):
            keep_set = set(keep.tolist())
            ranked = np.asarray([index for index in ranked if int(index) in keep_set])
        else:
            ranked = ranked[:1]
        for index in ranked[:max_branches]:
            child = int(children[int(index)])
            heapq.heappush(frontier, (-float(scores[int(index)]), child))
    return order


class ZoomSearchTransplantSearch:
    """Apply the sigmoid-threshold ZoomSearch branching schedule."""

    name = SearchRule.ZOOMSEARCH_TRANSPLANT.value

    def __init__(self, threshold: float = 0.6, depth_bias: float = 0.3, max_branches: int = 6) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold: expected value in [0, 1], got {threshold}")
        if not 0.0 <= depth_bias <= 1.0:
            raise ValueError(f"depth_bias: expected value in [0, 1], got {depth_bias}")
        if max_branches < 1:
            raise ValueError(f"max_branches: expected positive integer, got {max_branches}")
        self.threshold = float(threshold)
        self.depth_bias = float(depth_bias)
        self.max_branches = int(max_branches)

    def search(self, bound_mat, retr_mat, tree, roots, *, k, budget, query_ids=None) -> SearchResult:
        del query_ids
        bound, retrieval = _validate_search(bound_mat, retr_mat, tree, k)
        root_idx = _root_indices(tree, roots)
        requested = _requested_budget(budget, len(tree.nodes), len(root_idx))
        view = tree.index_view()
        visits = [
            _zoom_order(root_idx, view, bound[row], retrieval[row], requested,
                        self.threshold, self.depth_bias, self.max_branches)
            for row in range(len(bound))
        ]
        return _search_result(visits, retrieval, k, requested)


_STRATEGIES: dict[SearchRule, type] = {
    SearchRule.BEST_FIRST: BestFirstSearch,
    SearchRule.BEAM: BeamSearch,
    SearchRule.ATTENTION_SAMPLING: AttentionSamplingSearch,
    SearchRule.LEVELSYNC_TOPK: LevelSyncTopKSearch,
    SearchRule.GREEDY_PATH: GreedyPathSearch,
    SearchRule.ZOOMSEARCH_TRANSPLANT: ZoomSearchTransplantSearch,
}


def build_search(name: str | SearchRule = SearchRule.BEST_FIRST, **config) -> SearchStrategy:
    """Construct a registered strategy from its stable rule name."""
    try:
        rule = name if isinstance(name, SearchRule) else SearchRule(str(name).lower())
    except ValueError as exc:
        raise ValueError(f"name: expected one of {[rule.value for rule in SearchRule]}, got {name!r}") from exc
    return _STRATEGIES[rule](**config)


__all__ = [
    "AttentionSamplingSearch",
    "BeamSearch",
    "BestFirstSearch",
    "GreedyPathSearch",
    "LevelSyncTopKSearch",
    "SearchResult",
    "SearchRule",
    "ZoomSearchTransplantSearch",
    "adaptive_order",
    "beam_order",
    "bestfirst_order",
    "build_search",
    "cosine_matrices",
    "kth_best_visited_score",
    "plain_rank",
]
