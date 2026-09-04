"""Mine stable probe-then-abandon transitions from canonical visit records."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from geodive.records import CanonicalRecords
from geodive.tree import PyramidTree, parse_tile_id, subtree_sizes


@dataclass(frozen=True)
class TransitionLevel:
    """Describe one visited level split into carried and pruned nodes."""

    level: int
    ancestor: str
    carried: tuple[str, ...]
    pruned: tuple[str, ...]
    pruned_size: int
    carried_size: int

    @property
    def fraction_pruned(self) -> float:
        """Return the fraction of probed descendant surface pruned."""
        total = self.pruned_size + self.carried_size
        return self.pruned_size / total if total else 0.0


def _target_chain(tree: PyramidTree, target: str) -> tuple[str, ...]:
    chain = [target]
    while tree.parent(chain[-1]) is not None:
        chain.append(tree.parent(chain[-1]))
    return tuple(reversed(chain))


def _site_levels(tree: PyramidTree, root: str, visited: set[str]) -> dict[int, list[str]]:
    parsed_root = parse_tile_id(root)
    if parsed_root is None:
        raise ValueError(f"root: expected z_x_y id, got {root}")
    root_zoom, root_x, root_y = parsed_root
    levels: dict[int, list[str]] = {}
    for tile in visited:
        parsed = parse_tile_id(tile)
        if parsed is None or parsed[0] < root_zoom:
            continue
        zoom, x, y = parsed
        scale = 2 ** (zoom - root_zoom)
        if x // scale == root_x and y // scale == root_y:
            levels.setdefault(zoom - root_zoom, []).append(tile)
    for nodes in levels.values():
        nodes.sort(key=tree.index_of.__getitem__)
    return levels


def _level_details(
    tree: PyramidTree,
    chain: Sequence[str],
    visited: set[str],
    sizes: np.ndarray,
) -> tuple[TransitionLevel, ...]:
    levels = _site_levels(tree, chain[0], visited)
    details: list[TransitionLevel] = []
    for level in range(len(chain) - 1):
        nodes = levels.get(level, [])
        carried = tuple(tile for tile in nodes if any(child in visited for child in tree.children(tile)))
        pruned = tuple(tile for tile in nodes if tile not in carried)
        details.append(
            TransitionLevel(
                level,
                chain[level],
                carried,
                pruned,
                sum(int(sizes[tree.index_of[tile]]) for tile in pruned),
                sum(int(sizes[tree.index_of[tile]]) for tile in carried),
            )
        )
    return tuple(details)


def _eligible_best(
    levels: Sequence[TransitionLevel],
    min_tiles: int,
    min_pruned_size: int,
) -> TransitionLevel | None:
    eligible = [
        level
        for level in levels
        if len(level.carried) + len(level.pruned) >= min_tiles and level.pruned_size >= min_pruned_size
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda level: (level.fraction_pruned, level.pruned_size, -level.level))


def _case_payload(
    query: int,
    rank: int,
    chain: Sequence[str],
    best: TransitionLevel,
    levels: Sequence[TransitionLevel],
) -> dict:
    return {
        "query": query,
        "rank": rank,
        "root": chain[0],
        "target": chain[-1],
        "best_fraction": round(best.fraction_pruned, 4),
        "best_level": best.level,
        "best_cut": [
            best.pruned_size,
            best.pruned_size + best.carried_size,
            len(best.pruned),
            len(best.pruned) + len(best.carried),
        ],
        "levels": [
            {
                "level": level.level,
                "ancestor": level.ancestor,
                "carried": list(level.carried),
                "pruned": list(level.pruned),
                "pruned_size": level.pruned_size,
                "carried_size": level.carried_size,
                "fraction_pruned": round(level.fraction_pruned, 4),
            }
            for level in levels
        ],
    }


def _matching_rows(records: CanonicalRecords, arm: str, seed: int, cap: int) -> np.ndarray:
    methods = np.asarray([records.method(index) for index in range(len(records))])
    columns = records.columns
    return np.flatnonzero(
        (methods == arm)
        & (np.asarray(columns["seed"]) == seed)
        & (np.asarray(columns["requested_cap"]) == cap)
        & (np.asarray(columns["reached"]) != 0)
    )


def mine_transition_cases(
    records: CanonicalRecords,
    tree: PyramidTree,
    targets: Sequence[int],
    *,
    arm: str,
    seed: int,
    caps: Sequence[int],
    limit: int,
    min_tiles: int,
    min_pruned_size: int,
    case_ids: Sequence[int] = (),
) -> dict:
    """Rank reached cases by the best discarded descendant-surface fraction."""
    if records.visits is None:
        raise ValueError("records.visits: expected CSR visits, got none")
    target_array = np.asarray(targets, dtype=np.int64)
    allowed = {int(value) for value in case_ids}
    sizes = subtree_sizes(tree)
    output = {"arm": arm, "seed": seed, "min_tiles": min_tiles, "min_pruned_size": min_pruned_size, "caps": {}}
    for cap in caps:
        candidates = []
        for row in _matching_rows(records, arm, seed, int(cap)):
            query = int(records.columns["query"][row])
            if allowed and query not in allowed:
                continue
            target = tree.nodes[int(target_array[query])]
            visited = {tree.nodes[int(index)] for index in records.visits.row(int(row))}
            chain = _target_chain(tree, target)
            levels = _level_details(tree, chain, visited, sizes)
            best = _eligible_best(levels, min_tiles, min_pruned_size)
            if best is not None:
                candidates.append(_case_payload(query, int(records.columns["rank"][row]), chain, best, levels))
        candidates.sort(key=lambda case: (-case["best_fraction"], -case["best_cut"][0], case["query"]))
        output["caps"][str(cap)] = {"candidate_count": len(candidates), "cases": candidates[:limit]}
    return output


__all__ = ["TransitionLevel", "mine_transition_cases"]
