"""Define the exact-cap environment and pointer feature contract."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from geodive.comparisons.rl_pointer.recipe import DEFAULT_RECIPE, PointerRecipe, validate_feature_contract

NODE_FEATURE_DIM = 9
STATE_FEATURE_DIM = 29


def _postorder(children: Sequence[Sequence[int]]) -> np.ndarray:
    state, output = np.zeros(len(children), dtype=np.int8), []
    for start in range(len(children)):
        if state[start] == 2:
            continue
        stack = [(start, False)]
        while stack:
            node, exiting = stack.pop()
            if exiting:
                state[node] = 2
                output.append(node)
                continue
            if state[node] == 2:
                continue
            if state[node] == 1:
                raise ValueError("children: expected acyclic forest, got cycle")
            state[node] = 1
            stack.append((node, True))
            for child in reversed(children[node]):
                child = int(child)
                if not 0 <= child < len(children) or state[child] == 1:
                    raise ValueError(f"children: expected valid acyclic edge, got {node}->{child}")
                if state[child] == 0:
                    stack.append((child, False))
    return np.asarray(output, dtype=np.int64)


@dataclass(frozen=True)
class TreeSpec:
    """Store an integer-indexed forest with global node identities."""

    roots: np.ndarray
    children: tuple[tuple[int, ...], ...]
    depth: np.ndarray
    zoom: np.ndarray
    subtree_size: np.ndarray
    zoom_normalized: np.ndarray
    postorder: np.ndarray
    node_ids: np.ndarray

    @property
    def n_nodes(self) -> int:
        """Return the local node count."""
        return len(self.children)

    @classmethod
    def from_arrays(cls, roots, children, depth, zoom=None, node_ids=None):
        """Validate arrays and construct a local forest view."""
        child_rows = tuple(tuple(int(value) for value in row) for row in children)
        n_nodes = len(child_rows)
        root_array, depth_array = np.asarray(roots, np.int64), np.asarray(depth, np.int64)
        if root_array.ndim != 1 or not len(root_array) or depth_array.shape != (n_nodes,):
            raise ValueError(
                f"topology: expected roots and depth[{n_nodes}], got {root_array.shape} and {depth_array.shape}"
            )
        parent = np.full(n_nodes, -1, dtype=np.int64)
        for node, row in enumerate(child_rows):
            for child in row:
                if not 0 <= child < n_nodes or parent[child] >= 0 or depth_array[child] != depth_array[node] + 1:
                    raise ValueError(f"children: expected one depth-consistent parent, got {node}->{child}")
                parent[child] = node
        if set(np.flatnonzero(parent < 0)) != set(root_array.tolist()):
            raise ValueError("roots: expected exactly parentless nodes, got mismatch")
        zoom_array = depth_array.astype(np.float32) if zoom is None else np.asarray(zoom, np.float32)
        ids = np.arange(n_nodes, dtype=np.int64) if node_ids is None else np.asarray(node_ids, np.int64)
        if zoom_array.shape != (n_nodes,) or ids.shape != (n_nodes,) or len(np.unique(ids)) != n_nodes:
            raise ValueError("node arrays: expected aligned zoom and unique node ids, got invalid")
        span = float(zoom_array.max() - zoom_array.min())
        normalized = ((zoom_array - zoom_array.min()) / span if span > 0 else np.zeros(n_nodes)).astype(np.float32)
        post = _postorder(child_rows)
        sizes = np.ones(n_nodes, dtype=np.int64)
        for node in post:
            sizes[node] = 1 + sum(int(sizes[child]) for child in child_rows[node])
        return cls(root_array, child_rows, depth_array, zoom_array, sizes, normalized, post, ids)

    @classmethod
    def from_pyramid_tree(cls, tree):
        """Construct a full view from the shared tree contract."""
        view = tree.index_view()
        return cls.from_arrays(view.roots, view.children, view.depth, view.zoom)

    def induced_subforest(self, node_mask: Sequence[bool]):
        """Compact complete selected root trees while retaining global ids."""
        mask = np.asarray(node_mask, dtype=np.bool_)
        if mask.shape != (self.n_nodes,) or not mask.any():
            raise ValueError(f"node_mask: expected non-empty shape ({self.n_nodes},), got {mask.shape}")
        selected = np.flatnonzero(mask)
        inverse = np.full(self.n_nodes, -1, dtype=np.int64)
        inverse[selected] = np.arange(len(selected))
        for parent, row in enumerate(self.children):
            if any(mask[int(child)] != mask[parent] for child in row):
                raise ValueError("node_mask: expected complete root trees, got cut edge")
        children = [tuple(int(inverse[child]) for child in self.children[node]) for node in selected]
        roots = [int(inverse[root]) for root in self.roots if mask[root]]
        return TreeSpec.from_arrays(roots, children, self.depth[selected], self.zoom[selected], self.node_ids[selected])

    def local_indices(self, global_ids: Sequence[int]) -> np.ndarray:
        """Map global node ids to this forest."""
        requested = np.asarray(global_ids, dtype=np.int64)
        size = max(int(self.node_ids.max(initial=-1)), int(requested.max(initial=-1))) + 1
        inverse = np.full(size, -1, dtype=np.int64)
        inverse[self.node_ids] = np.arange(self.n_nodes)
        if np.any(requested < 0) or np.any(requested >= size) or np.any(inverse[requested] < 0):
            raise ValueError("global_ids: expected nodes in forest, got outside value")
        return inverse[requested]


@dataclass(frozen=True)
class SearchSnapshot:
    """Store one selectable-frontier state."""

    frontier: np.ndarray
    used: int
    visited_top_cosine: np.ndarray
    visited_depth_counts: np.ndarray


class SearchEnvironment:
    """Materialize exact-cap child expansions with roots charged at reset."""

    def __init__(
        self, tree: TreeSpec, cosine: np.ndarray, budget: int, *, max_depth: int = DEFAULT_RECIPE.max_depth
    ) -> None:
        validate_feature_contract(max_depth=max_depth)
        self.max_depth = max_depth
        self.tree, self.cosine = tree, np.asarray(cosine, dtype=np.float32)
        if self.cosine.shape != (tree.n_nodes,):
            raise ValueError(f"cosine: expected shape ({tree.n_nodes},), got {self.cosine.shape}")
        self.budget = min(int(budget), tree.n_nodes)
        if self.budget < len(tree.roots):
            raise ValueError(f"budget: expected at least {len(tree.roots)}, got {budget}")
        self.visit_order = [int(value) for value in tree.roots]
        self.seen, self.frontier = set(self.visit_order), [node for node in self.visit_order if tree.children[node]]
        self._top = sorted((float(self.cosine[node]) for node in self.visit_order), reverse=True)[:10]
        self._depth = np.zeros(self.max_depth + 1, dtype=np.int64)
        for node in self.visit_order:
            self._depth[min(int(tree.depth[node]), self.max_depth)] += 1

    @property
    def done(self) -> bool:
        """Return whether no further charged expansion is possible."""
        return len(self.visit_order) >= self.budget or not self.frontier

    def snapshot(self) -> SearchSnapshot:
        """Return an immutable feature snapshot."""
        return SearchSnapshot(
            np.asarray(self.frontier, np.int64),
            len(self.visit_order),
            np.asarray(self._top, np.float32),
            self._depth.copy(),
        )

    def expand(self, action: int) -> tuple[int, ...]:
        """Expand one selectable node and charge its children up to the cap."""
        if self.done:
            raise RuntimeError("environment: expected unfinished state, got done")
        try:
            self.frontier.remove(int(action))
        except ValueError as exc:
            raise ValueError(f"action: expected current frontier node, got {action}") from exc
        added = []
        for child in self.tree.children[int(action)]:
            if len(self.visit_order) >= self.budget:
                break
            if child in self.seen:
                raise RuntimeError(f"child: expected unseen node, got {child}")
            self.seen.add(child)
            self.visit_order.append(child)
            added.append(child)
            self._top = sorted([*self._top, float(self.cosine[child])], reverse=True)[:10]
            self._depth[min(int(self.tree.depth[child]), self.max_depth)] += 1
            if self.tree.children[child]:
                self.frontier.append(child)
        return tuple(added)


@dataclass(frozen=True)
class RawFeatures:
    """Store unstandardized frontier-node and global-state features."""

    node: np.ndarray
    state: np.ndarray


class FeatureBuilder:
    """Build nine node features and twenty-nine state features."""

    def __init__(self, tree: TreeSpec, *, recipe: PointerRecipe = DEFAULT_RECIPE) -> None:
        self.tree = tree
        self.recipe = recipe
        self._subtree_den = math.log1p(max(int(tree.subtree_size.max()), 1))
        self._node_den = math.log1p(max(tree.n_nodes, 1))

    def raw(self, snapshot, cosine, mu, sigma, *, budget: int, budget_pct: int) -> RawFeatures:
        """Build one ragged frontier feature matrix and state vector."""
        if budget_pct not in self.recipe.budget_pcts:
            raise ValueError(f"budget_pct: expected checkpoint token in {self.recipe.budget_pcts}, got {budget_pct}")
        frontier = np.asarray(snapshot.frontier, dtype=np.int64)
        cosine, mu, sigma = map(lambda value: np.asarray(value, np.float32), (cosine, mu, sigma))
        if not len(frontier) or any(value.shape != (self.tree.n_nodes,) for value in (cosine, mu, sigma)):
            raise ValueError(f"signals: expected non-empty frontier and three [{self.tree.n_nodes}] rows, got invalid")
        if np.any(sigma <= 0) or not np.isfinite(sigma).all():
            raise ValueError("sigma: expected positive finite values, got invalid")
        fcos, fmu, fsigma = cosine[frontier], mu[frontier], sigma[frontier]
        top = snapshot.visited_top_cosine
        best, second = (float(top[0]) if len(top) else -1.0), (float(top[1]) if len(top) > 1 else -1.0)
        tenth, tenth_ok = (float(top[9]) if len(top) > 9 else -1.0), float(len(top) > 9)
        node = np.column_stack(
            (
                fcos,
                fmu,
                np.log(fsigma + 1e-6),
                self.tree.zoom_normalized[frontier],
                self.tree.depth[frontier].astype(np.float32) / self.recipe.max_depth,
                np.log1p(self.tree.subtree_size[frontier].astype(np.float32)) / self._subtree_den,
                np.asarray([len(self.tree.children[node]) for node in frontier], np.float32) / 4.0,
                fcos - best,
                fmu - float(fmu.max()),
            )
        ).astype(np.float32)
        depth_used = snapshot.visited_depth_counts.astype(np.float32)
        depth_used /= max(depth_used.sum(), 1.0)
        depth_frontier = np.bincount(
            np.minimum(self.tree.depth[frontier], self.recipe.max_depth), minlength=self.recipe.max_depth + 1
        ).astype(np.float32)
        depth_frontier /= max(depth_frontier.sum(), 1.0)
        onehot = np.zeros(len(self.recipe.budget_pcts), dtype=np.float32)
        onehot[self.recipe.budget_pcts.index(budget_pct)] = 1.0
        used = snapshot.used
        state = np.concatenate(
            (
                np.asarray(
                    [
                        used / budget,
                        (budget - used) / budget,
                        used / self.tree.n_nodes,
                        math.log1p(len(frontier)) / self._node_den,
                        best,
                        second,
                        tenth,
                        tenth_ok,
                        fcos.max(),
                        fcos.mean(),
                        fcos.std(),
                        fmu.max(),
                        fmu.mean(),
                        fmu.std(),
                        fsigma.mean(),
                        fsigma.max(),
                    ],
                    np.float32,
                ),
                depth_used,
                depth_frontier,
                onehot,
            )
        ).astype(np.float32)
        if node.shape[1] != NODE_FEATURE_DIM or state.shape != (STATE_FEATURE_DIM,):
            raise AssertionError(
                f"features: expected widths {NODE_FEATURE_DIM}/{STATE_FEATURE_DIM}, got {node.shape}/{state.shape}"
            )
        return RawFeatures(node, state)

    def pointwise_raw(self, cosine, mu, sigma) -> np.ndarray:
        """Build the seven state-free control features."""
        cosine, mu, sigma = map(lambda value: np.asarray(value, np.float32), (cosine, mu, sigma))
        return np.column_stack(
            (
                cosine,
                mu,
                np.log(sigma + 1e-6),
                self.tree.zoom_normalized,
                self.tree.depth.astype(np.float32) / self.recipe.max_depth,
                np.log1p(self.tree.subtree_size.astype(np.float32)) / self._subtree_den,
                np.asarray([len(row) for row in self.tree.children], np.float32) / 4.0,
            )
        ).astype(np.float32)


@dataclass(frozen=True)
class FeatureScaler:
    """Store train-only moments and a fixed standardized clip."""

    node_mean: np.ndarray
    node_scale: np.ndarray
    state_mean: np.ndarray
    state_scale: np.ndarray
    clip: float = 8.0

    def transform(self, raw: RawFeatures) -> RawFeatures:
        """Standardize and clip one raw feature state."""
        node = np.clip((raw.node - self.node_mean) / self.node_scale, -self.clip, self.clip)
        state = np.clip((raw.state - self.state_mean) / self.state_scale, -self.clip, self.clip)
        return RawFeatures(node.astype(np.float32), state.astype(np.float32))

    def clip_rates(self, raws: Iterable[RawFeatures]) -> dict[str, object]:
        """Measure per-feature clipping rates on the fitting states."""
        node_hit = np.zeros(NODE_FEATURE_DIM, dtype=np.int64)
        state_hit = np.zeros(STATE_FEATURE_DIM, dtype=np.int64)
        n_node = n_state = 0
        for raw in raws:
            node = (raw.node - self.node_mean) / self.node_scale
            state = (raw.state - self.state_mean) / self.state_scale
            node_hit += (np.abs(node) > self.clip).sum(0)
            state_hit += (np.abs(state) > self.clip).astype(np.int64)
            n_node += len(node)
            n_state += 1
        return {
            "node_overall": float(node_hit.sum() / max(n_node * NODE_FEATURE_DIM, 1)),
            "state_overall": float(state_hit.sum() / max(n_state * STATE_FEATURE_DIM, 1)),
            "node_by_feature": (node_hit / max(n_node, 1)).astype(float).tolist(),
            "state_by_feature": (state_hit / max(n_state, 1)).astype(float).tolist(),
        }


class _RunningMoments:
    """Accumulate float64 pooled moments in demonstration order."""

    def __init__(self, dim: int) -> None:
        self.dim, self.count = int(dim), 0
        self.total = np.zeros(dim, dtype=np.float64)
        self.total_sq = np.zeros(dim, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64).reshape(-1, self.dim)
        if not np.isfinite(values).all():
            raise ValueError("values: expected finite moment inputs, got non-finite")
        self.count += len(values)
        self.total += values.sum(0)
        self.total_sq += np.square(values).sum(0)

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        if self.count == 0:
            raise ValueError("moments: expected at least one value, got 0")
        mean = self.total / self.count
        variance = np.maximum(self.total_sq / self.count - np.square(mean), 0.0)
        scale = np.sqrt(variance)
        scale[scale < 1e-6] = 1.0
        return mean.astype(np.float32), scale.astype(np.float32)


def fit_scaler(raws: Iterable[RawFeatures]) -> FeatureScaler:
    """Fit pooled node and state moments from training examples."""
    node_moments = _RunningMoments(NODE_FEATURE_DIM)
    state_moments = _RunningMoments(STATE_FEATURE_DIM)
    for raw in raws:
        node_moments.update(raw.node)
        state_moments.update(raw.state[None, :])
    node_mean, node_scale = node_moments.finish()
    state_mean, state_scale = state_moments.finish()
    return FeatureScaler(node_mean, node_scale, state_mean, state_scale)


def derived_seed(base_seed: int, fold: int, stream: str) -> int:
    """Derive a stable RNG stream independent of salted hashes."""
    payload = f"rl-pointer|{int(base_seed)}|{int(fold)}|{stream}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


__all__ = [
    "FeatureBuilder",
    "FeatureScaler",
    "NODE_FEATURE_DIM",
    "RawFeatures",
    "STATE_FEATURE_DIM",
    "SearchEnvironment",
    "SearchSnapshot",
    "TreeSpec",
    "derived_seed",
    "fit_scaler",
]
