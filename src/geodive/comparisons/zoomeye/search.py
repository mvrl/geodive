"""Run deterministic caption-first ZoomEye traversal on a quadtree forest."""

from __future__ import annotations

import asyncio
import heapq
from dataclasses import dataclass
from typing import Mapping, Protocol

from geodive.compare_config import LLAVA_MODEL, QWEN3_MODEL
from geodive.tree import PyramidTree, child_ids

ZOOMEYE_ARMS = {
    LLAVA_MODEL: "zoomeye_sys_llava_onevision_qwen2_7b_ov_caption_first_tiles4",
    QWEN3_MODEL: "zoomeye_sys_qwen3_vl_8b_instruct_caption_first_tiles4",
}


class ConfidenceScorer(Protocol):
    """Describe the injected asynchronous scoring boundary."""

    async def score(self, node: str, probe_type: str) -> float:
        """Return one signed confidence score."""


@dataclass(frozen=True)
class EnginePolicy:
    """Define the original engine-specific stopping schedule."""

    upper: float
    lower: float
    threshold_decreases: tuple[float, ...]
    initial_pop_limit: int = 12
    interval: int = 2
    bias: float = 0.6

    @classmethod
    def for_engine(cls, engine: str) -> EnginePolicy:
        """Return the maintained schedule for one engine."""
        if engine == LLAVA_MODEL:
            return cls(0.60, 0.0, (0.10, 0.10, 0.20))
        if engine == QWEN3_MODEL:
            return cls(0.95, 0.0, (0.05, 0.10, 0.20))
        raise ValueError(f"engine: expected maintained ZoomEye engine, got {engine!r}")


@dataclass
class NodeScore:
    """Hold the priority inputs assigned when a tile is first visited."""

    tile: str
    root: str
    depth: int
    visit_step: int
    existence: float
    latent: float
    priority: float
    answering: float | None = None


@dataclass(frozen=True)
class SearchResult:
    """Return compact visit records and exact-prefix summaries."""

    visits: tuple[dict[str, object], ...]
    visit_order: tuple[str, ...]
    pop_order: tuple[str, ...]
    checkpoints: Mapping[str, Mapping[str, object]]
    natural_stop: Mapping[str, object] | None


@dataclass(frozen=True)
class TreeIndex:
    """Store root ownership and per-root maximum depths."""

    roots: tuple[str, ...]
    root_of: Mapping[str, str]
    depth: Mapping[str, int]
    root_max_depth: Mapping[str, int]


def build_tree_index(tree: PyramidTree) -> TreeIndex:
    """Build root-relative depth metadata for every present node."""
    roots = tree.natural_roots()
    root_for: dict[str, str] = {}
    depths: dict[str, int] = {}
    maximum = {root: 0 for root in roots}
    for tile in tree.nodes:
        current, depth = tile, 0
        while tree.parent(current) is not None:
            current = str(tree.parent(current))
            depth += 1
        root_for[tile], depths[tile] = current, depth
        maximum[current] = max(maximum[current], depth)
    return TreeIndex(roots, root_for, depths, {root: min(depth, 5) for root, depth in maximum.items()})


def confidence_weight(depth: int, root_max_depth: int, bias: float = 0.6) -> float:
    """Return the root-relative quadratic existence weight."""
    if depth < 0 or root_max_depth < 0 or depth > root_max_depth:
        raise ValueError(f"depth: expected 0 <= depth <= {root_max_depth}, got {depth}")
    if root_max_depth == 0:
        return 1.0
    return bias + (1.0 - bias) * (depth / min(root_max_depth, 5)) ** 2


def canonical_children(tree: PyramidTree, tile: str) -> tuple[str, ...]:
    """Return present children in arithmetic quadtree order."""
    present = set(tree.children(tile))
    return tuple(child for child in child_ids(tile) if child in present)


def arm_name(engine: str) -> str:
    """Return the stable result identifier for one maintained engine."""
    if engine not in ZOOMEYE_ARMS:
        raise ValueError(f"engine: expected maintained ZoomEye engine, got {engine!r}")
    return ZOOMEYE_ARMS[engine]


def _target_rank(scores: Mapping[str, NodeScore], target: str | None) -> int | None:
    ranking = sorted(scores, key=lambda tile: (-scores[tile].existence, scores[tile].visit_step, tile))
    return ranking.index(target) + 1 if target is not None and target in scores else None


class _Traversal:
    """Maintain one query's heap and immutable first-score cache."""

    def __init__(self, tree: PyramidTree, scorer: ConfidenceScorer, query: int, policy: EnginePolicy):
        self.tree, self.scorer, self.query, self.policy = tree, scorer, query, policy
        self.index = build_tree_index(tree)
        self.scores: dict[str, NodeScore] = {}
        self.heap: list[tuple[float, int, str]] = []
        self.pop_order: list[str] = []
        self.natural_stop: dict[str, object] | None = None
        self.threshold = policy.upper
        self.pop_limit = policy.initial_pop_limit
        self.decrease_index = 0

    async def push(self, tile: str) -> None:
        """Score a new tile once and add it to the priority heap."""
        if tile in self.scores:
            return
        existence, latent = await asyncio.gather(
            self.scorer.score(tile, "existence"), self.scorer.score(tile, "latent"),
        )
        root, depth = self.index.root_of[tile], self.index.depth[tile]
        weight = confidence_weight(depth, self.index.root_max_depth[root], self.policy.bias)
        score = NodeScore(
            tile, root, depth, len(self.scores) + 1, float(existence), float(latent),
            weight * float(existence) + (1.0 - weight) * float(latent),
        )
        self.scores[tile] = score
        heapq.heappush(self.heap, (-score.priority, score.visit_step, tile))

    async def pop(self) -> str:
        """Pop one tile, score answering, and update natural stopping state."""
        _, _, tile = heapq.heappop(self.heap)
        score = self.scores[tile]
        self.pop_order.append(tile)
        score.answering = float(await self.scorer.score(tile, "answering"))
        if self.natural_stop is None:
            self._update_stop(score)
        return tile

    def _update_stop(self, score: NodeScore) -> None:
        reason: str | None = None
        if score.answering is not None and score.answering >= self.threshold:
            reason = "answering_confidence"
        elif len(self.pop_order) >= self.pop_limit:
            decrease = self.policy.threshold_decreases[self.decrease_index]
            self.threshold -= decrease
            if self.decrease_index < len(self.policy.threshold_decreases) - 1:
                self.decrease_index += 1
            self.pop_limit += self.policy.interval
            eligible = any(
                item.answering is not None and item.answering >= self.threshold
                for item in self.scores.values()
            )
            if eligible:
                reason = "threshold_drop_candidate"
            elif self.threshold < self.policy.lower:
                reason = "threshold_below_lower"
        if reason is not None:
            self.natural_stop = {
                "reason": reason, "visit_step": len(self.scores),
                "pop_step": len(self.pop_order), "threshold": self.threshold,
            }

    def snapshot(self, target: str | None) -> dict[str, object]:
        """Summarize the exact current visited prefix."""
        rank = _target_rank(self.scores, target)
        return {
            "unique_tiles_visited": len(self.scores), "target_reached": rank is not None,
            "native_rank": rank,
        }

    def result(self, caps: Mapping[float, int], target: str | None) -> SearchResult:
        """Materialize compact rows and exact-cap checkpoints."""
        ordered = tuple(sorted(self.scores.values(), key=lambda score: score.visit_step))
        visits = tuple(
            {"query": self.query, "step": score.visit_step, "tile": score.tile, "existence": score.existence}
            for score in ordered
        )
        checkpoints: dict[str, Mapping[str, object]] = {}
        for pct, cap in caps.items():
            prefix = {score.tile: score for score in ordered[:cap]}
            checkpoints[str(float(pct))] = {
                "unique_tiles_visited": len(prefix), "target_reached": target in prefix,
                "native_rank": _target_rank(prefix, target),
            }
        return SearchResult(
            visits, tuple(score.tile for score in ordered), tuple(self.pop_order),
            checkpoints, self.natural_stop,
        )


async def run_tiles4_search(
    tree: PyramidTree,
    scorer: ConfidenceScorer,
    *,
    query: int,
    policy: EnginePolicy,
    caps: Mapping[float, int],
    target_tile: str | None = None,
) -> SearchResult:
    """Explore all roots first, then expand the best present children."""
    if not tree.nodes or not tree.natural_roots():
        raise ValueError("tree: expected non-empty forest, got empty")
    if not caps:
        raise ValueError("caps: expected at least one budget, got empty")
    maximum, minimum = max(caps.values()), min(caps.values())
    if minimum < len(tree.natural_roots()) or maximum > len(tree.nodes):
        raise ValueError(f"caps: expected root floor through {len(tree.nodes)}, got {dict(caps)}")
    state = _Traversal(tree, scorer, query, policy)
    for root in state.index.roots:
        await state.push(root)
    while state.heap and len(state.scores) < maximum:
        tile = await state.pop()
        for child in canonical_children(tree, tile):
            if len(state.scores) >= maximum:
                break
            await state.push(child)
    return state.result(caps, target_tile)


__all__ = [
    "EnginePolicy", "SearchResult", "TreeIndex", "arm_name", "build_tree_index", "canonical_children",
    "confidence_weight", "run_tiles4_search",
]
