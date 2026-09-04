"""Replay stored visit cohorts with plain cosine and MaxSim scoring."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geodive.costs import budget_label, budget_percent_to_cap
from geodive.rerank.maxsim import (
    PatchCache,
    cosine_shortlist_maxsim_ranks,
    full_gallery_maxsim_ranks,
    visited_set_maxsim_ranks,
)
from geodive.metrics import (
    arm_budget_mask,
    paired_percentage_cell,
    retrieval_metrics,
    strict_ranks,
)
from geodive.records import CanonicalRecords, make_canonical_records
from geodive.descent.search import plain_rank


@dataclass(frozen=True)
class VisitedBatch:
    """Reference exact prefixes without duplicating the source CSR storage."""

    source: CanonicalRecords
    source_index: np.ndarray
    caps: np.ndarray
    columns: Mapping[str, np.ndarray]
    arm_names: tuple[str, ...]

    def __post_init__(self) -> None:
        count = len(self.source_index)
        lengths = {key: len(np.asarray(value)) for key, value in self.columns.items()}
        if self.source.visits is None:
            raise ValueError("visits: expected source CSR storage, got none")
        if len(self.caps) != count or len(set(lengths.values())) != 1 or next(iter(lengths.values()), count) != count:
            raise ValueError(f"batch columns: expected {count} aligned rows, got {lengths}")

    def __len__(self) -> int:
        return len(self.source_index)

    def visit(self, index: int) -> np.ndarray:
        """Return the exact selected source prefix for one row."""
        if self.source.visits is None:
            raise ValueError("visits: expected source CSR storage, got none")
        return self.source.visits.row(int(self.source_index[index]), int(self.caps[index]))


@dataclass(frozen=True)
class RerankScores:
    """Store paired plain and MaxSim outcomes for one visited batch."""

    reached: np.ndarray
    plain_rank: np.ndarray
    maxsim_rank: np.ndarray | None


@dataclass(frozen=True)
class VisitedEvaluation:
    """Bundle one same-cohort reranking result."""

    batch: VisitedBatch
    scores: RerankScores
    records: CanonicalRecords
    table: Mapping[str, Any]


def _arm_ids(records: CanonicalRecords, names: Sequence[str]) -> tuple[int, ...]:
    requested = tuple(str(value) for value in names) if names else records.arms
    missing = sorted(set(requested).difference(records.arms))
    if missing:
        raise ValueError(f"arms: expected names in records, got missing {missing}")
    if len(set(requested)) != len(requested):
        raise ValueError(f"arms: expected unique names, got {requested}")
    return tuple(records.arms.index(name) for name in requested)


def select_visited(records: CanonicalRecords, arms: Sequence[str] = ()) -> VisitedBatch:
    """Select configured arms without changing their exact CSR visits."""
    ids = _arm_ids(records, arms)
    arm = np.asarray(records.columns["arm"], dtype=np.int64)
    selected = np.flatnonzero(np.isin(arm, ids))
    columns = {key: np.asarray(value)[selected] for key, value in records.columns.items()}
    caps = np.asarray(columns["realized_cap"], dtype=np.int64)
    return VisitedBatch(records, selected.astype(np.int64), caps, columns, tuple(records.arms[value] for value in ids))


def _source_groups(records: CanonicalRecords, ids: Sequence[int]) -> list[list[int]]:
    columns = records.columns
    keys = ("seed", "fold", "query", "site", "arm")
    grouped: dict[tuple[int, ...], list[int]] = {}
    for index in np.flatnonzero(np.isin(np.asarray(columns["arm"]), ids)):
        key = tuple(int(np.asarray(columns[name])[index]) for name in keys)
        grouped.setdefault(key, []).append(int(index))
    if not grouped:
        raise ValueError("records: expected at least one selected visited row, got none")
    return list(grouped.values())


def _covering_source(records: CanonicalRecords, candidates: Sequence[int], cap: int, pct: float) -> int:
    if records.visits is None:
        raise ValueError("visits: expected source CSR storage, got none")
    lengths = np.diff(records.visits.offsets)
    budget = np.asarray(records.columns["budget_pct"], dtype=np.float64)
    covering = [index for index in candidates if int(lengths[index]) >= cap]
    if not covering:
        raise ValueError(f"budget {pct:g}: expected every trajectory to cover {cap} nodes, got uncovered row")
    exact = [index for index in covering if math.isclose(float(budget[index]), pct, abs_tol=1e-9)]
    return min(exact or covering, key=lambda index: (int(lengths[index]), float(budget[index])))


def expand_budget_prefixes(
    records: CanonicalRecords,
    budget_pcts: Sequence[float],
    *,
    n_nodes: int,
    n_roots: int,
    arms: Sequence[str] = (),
) -> VisitedBatch:
    """Expand stored trajectories to exact requested prefixes and fail on gaps."""
    if records.visits is None:
        raise ValueError("visits: expected CSR storage for prefix expansion, got none")
    ids = _arm_ids(records, arms)
    groups = _source_groups(records, ids)
    points = tuple(budget_percent_to_cap(value, n_nodes, n_roots) for value in budget_pcts)
    if not points or len({point.requested_cap for point in points}) != len(points):
        raise ValueError(f"budget_pcts: expected non-aliasing non-empty values, got {budget_pcts}")
    source_index, caps, rows = [], [], {key: [] for key in records.columns}
    lengths = np.diff(records.visits.offsets)
    for point in sorted(points, key=lambda value: value.requested_percent):
        for group in groups:
            source = _covering_source(records, group, point.requested_cap, point.requested_percent)
            source_index.append(source)
            caps.append(point.requested_cap)
            for key, values in records.columns.items():
                value = np.asarray(values)[source]
                if key == "budget_pct":
                    value = point.requested_percent
                elif key in {"requested_cap", "realized_cap"}:
                    value = point.requested_cap
                elif key in {"reached", "rank"} and point.requested_cap != int(lengths[source]):
                    value = -1
                rows[key].append(value)
    columns = {key: np.asarray(values) for key, values in rows.items()}
    names = tuple(records.arms[value] for value in ids)
    return VisitedBatch(records, np.asarray(source_index), np.asarray(caps), columns, names)


def _validate_visit(visited: np.ndarray, n_nodes: int, row: int) -> None:
    if len(visited) == 0 or np.any((visited < 0) | (visited >= n_nodes)):
        raise ValueError(f"visits[{row}]: expected non-empty indices in [0, {n_nodes}), got invalid values")
    if len(np.unique(visited)) != len(visited):
        raise ValueError(f"visits[{row}]: expected unique indices, got duplicates")


def _tie_width(scores: np.ndarray, target: int, visited: np.ndarray, reached: int) -> int:
    """Return how many visited tiles score exactly what the target scores.

    A descent records the target's ordinal position, which places tiles it tied
    with ahead of it, while :func:`plain_rank` counts only strictly greater
    tiles. The two agree whenever nothing ties and otherwise differ by less than
    the size of the tie group, so that group is how far apart a stored rank and
    a recomputed one may sit before the record is the thing at fault.
    """
    if not reached:
        return 1
    return int((scores[visited] == scores[int(target)]).sum())


def rescore_plain(
    batch: VisitedBatch,
    cosine: np.ndarray,
    targets: Sequence[int],
    *,
    verify_expected: bool = True,
) -> RerankScores:
    """Recompute plain ranks and validate every stored endpoint when available."""
    matrix, gt = np.asarray(cosine, dtype=np.float32), np.asarray(targets, dtype=np.int64)
    reached, ranks = np.empty(len(batch), np.int8), np.empty(len(batch), np.int32)
    queries = np.asarray(batch.columns["query"], dtype=np.int64)
    expected_reach = np.asarray(batch.columns["reached"], dtype=np.int64)
    expected_rank = np.asarray(batch.columns["rank"], dtype=np.int64)
    if matrix.ndim != 2 or gt.shape != (matrix.shape[0],):
        raise ValueError(f"cosine and targets: expected [Q, N] and [Q], got {matrix.shape} and {gt.shape}")
    for row, query in enumerate(queries):
        if not 0 <= int(query) < len(gt):
            raise ValueError(f"query[{row}]: expected index in [0, {len(gt)}), got {query}")
        visited = batch.visit(row)
        _validate_visit(visited, matrix.shape[1], row)
        reached[row], ranks[row] = plain_rank(matrix[query], int(gt[query]), visited)
        if verify_expected and expected_reach[row] >= 0 and reached[row] != expected_reach[row]:
            raise ValueError(f"reached[{row}]: expected {expected_reach[row]}, got {reached[row]}")
        if verify_expected and expected_rank[row] >= 0:
            width = _tie_width(matrix[query], int(gt[query]), visited, int(reached[row]))
            if not ranks[row] <= expected_rank[row] < ranks[row] + width:
                raise ValueError(
                    f"rank[{row}]: expected {expected_rank[row]}, got {ranks[row]} with {width} tied tiles"
                )
    return RerankScores(reached, ranks, None)


def rescore_visited(
    batch: VisitedBatch,
    cosine: np.ndarray,
    targets: Sequence[int],
    patches: PatchCache,
    *,
    shortlist: int = 200,
    device: str = "cpu",
    visited_batch: int = 32,
    candidate_batch: int = 64,
) -> RerankScores:
    """Score plain and visited-set MaxSim ranks on one identical cohort."""
    plain = rescore_plain(batch, cosine, targets)
    gt, queries = np.asarray(targets, np.int64), np.asarray(batch.columns["query"], np.int64)
    maxsim = visited_set_maxsim_ranks(
        patches.query,
        patches.gallery,
        cosine,
        gt,
        queries,
        batch.visit,
        batch.caps,
        shortlist=shortlist,
        device=device,
        visited_batch=visited_batch,
        candidate_batch=candidate_batch,
    ).astype(np.int32, copy=False)
    return RerankScores(plain.reached, plain.plain_rank, maxsim)


def _paired(
    site: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    k_values: Sequence[int],
    n_boot: int,
    reached: np.ndarray | None = None,
    *,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    mask = np.ones(len(left), dtype=bool) if reached is None else np.asarray(reached, dtype=bool)
    left_values = retrieval_metrics(mask, left, k_values).vectors
    right_values = retrieval_metrics(mask, right, k_values).vectors
    return paired_percentage_cell(
        site,
        left_values,
        right_values,
        n_boot=n_boot,
        seed=bootstrap_seed,
    )


def _summary_cell(
    batch: VisitedBatch,
    scores: RerankScores,
    mask: np.ndarray,
    k_values: Sequence[int],
    n_boot: int,
    *,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    reached, plain = scores.reached[mask], scores.plain_rank[mask]
    cell: dict[str, Any] = {"plain": retrieval_metrics(reached, plain, k_values).summary(6)}
    if scores.maxsim_rank is not None:
        maxsim = scores.maxsim_rank[mask]
        cell["maxsim"] = retrieval_metrics(reached, maxsim, k_values).summary(6)
        cell["paired_maxsim_vs_plain"] = _paired(
            np.asarray(batch.columns["site"])[mask],
            maxsim,
            plain,
            k_values,
            n_boot,
            reached,
            bootstrap_seed=bootstrap_seed,
        )
    cell["identical_visited_cohort"] = True
    return cell


def summarize_visited(
    batch: VisitedBatch,
    scores: RerankScores,
    *,
    n_nodes: int,
    k_values: Sequence[int] = (1, 5, 10),
    n_boot: int = 1000,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    """Summarize fixed or adaptive same-cohort reranking by arm."""
    arms, budget = np.asarray(batch.columns["arm"]), np.asarray(batch.columns["budget_pct"])
    output: dict[str, Any] = {}
    for name in batch.arm_names:
        arm_index = batch.source.arms.index(name)
        arm_mask = arms == arm_index
        finite = np.isfinite(budget[arm_mask])
        if not finite.any():
            cell = _summary_cell(
                batch,
                scores,
                arm_mask,
                k_values,
                n_boot,
                bootstrap_seed=bootstrap_seed,
            )
            realized = np.asarray(batch.columns["realized_cap"])[arm_mask]
            cell.update(
                {
                    "reach": cell["plain"]["reach"],
                    "mean_encode_pct": round(100.0 * float(realized.mean()) / n_nodes, 8),
                    "mean_encoded_tile_count": round(float(realized.mean()), 6),
                    "taus_selected": sorted(set(float(value) for value in np.asarray(batch.columns["tau"])[arm_mask])),
                }
            )
            output[name] = cell
            continue
        cells = {}
        for pct in sorted(set(float(value) for value in budget[arm_mask])):
            mask = arm_budget_mask(arms, budget, arm_index, pct, atol=1e-9, rtol=0.0)
            cell = _summary_cell(
                batch,
                scores,
                mask,
                k_values,
                n_boot,
                bootstrap_seed=bootstrap_seed,
            )
            cell.update({"requested_encode_pct": pct, "encoded_tile_count": int(np.unique(batch.caps[mask]).item())})
            cells[budget_label(pct)] = cell
        output[name] = cells
    return output


def reranked_records(batch: VisitedBatch, scores: RerankScores) -> CanonicalRecords:
    """Build scalar plain and MaxSim records without duplicating visits."""
    source_arm = np.asarray(batch.columns["arm"], dtype=np.int64)
    names = batch.arm_names
    local = np.asarray([names.index(batch.source.arms[value]) for value in source_arm], np.int16)
    arms = tuple(f"{name}_plain" for name in names)
    rank_parts, arm_parts = [scores.plain_rank], [local]
    if scores.maxsim_rank is not None:
        arms += tuple(f"{name}_maxsim" for name in names)
        rank_parts.append(scores.maxsim_rank)
        arm_parts.append(local + len(names))
    repeats = len(rank_parts)
    columns = {
        key: np.concatenate([np.asarray(value)] * repeats)
        for key, value in batch.columns.items()
        if key not in {"arm", "rank", "reached"}
    }
    columns["arm"] = np.concatenate(arm_parts)
    columns["rank"] = np.concatenate(rank_parts)
    columns["reached"] = np.concatenate([scores.reached] * repeats)
    return make_canonical_records(arms, columns)


def evaluate_visited(
    records: CanonicalRecords,
    cosine: np.ndarray,
    targets: Sequence[int],
    patches: PatchCache | None,
    *,
    budget_pcts: Sequence[float] = (),
    n_nodes: int,
    n_roots: int,
    arms: Sequence[str] = (),
    shortlist: int = 200,
    k_values: Sequence[int] = (1, 5, 10),
    n_boot: int = 1000,
    bootstrap_seed: int = 0,
    device: str = "cpu",
    visited_batch: int = 32,
    candidate_batch: int = 64,
) -> VisitedEvaluation:
    """Evaluate one fixed-prefix or adaptive visited-record source."""
    batch = (
        expand_budget_prefixes(records, budget_pcts, n_nodes=n_nodes, n_roots=n_roots, arms=arms)
        if budget_pcts
        else select_visited(records, arms)
    )
    scores = (
        rescore_plain(batch, cosine, targets)
        if patches is None
        else rescore_visited(
            batch,
            cosine,
            targets,
            patches,
            shortlist=shortlist,
            device=device,
            visited_batch=visited_batch,
            candidate_batch=candidate_batch,
        )
    )
    table = summarize_visited(
        batch,
        scores,
        n_nodes=n_nodes,
        k_values=k_values,
        n_boot=n_boot,
        bootstrap_seed=bootstrap_seed,
    )
    return VisitedEvaluation(batch, scores, reranked_records(batch, scores), table)


def evaluate_maxsim_universes(
    query_global: np.ndarray,
    gallery_global: np.ndarray,
    targets: Sequence[int],
    sites: Sequence[int],
    patches: PatchCache,
    universes: Sequence[str],
    *,
    cosine: np.ndarray | None = None,
    shortlist: int = 200,
    k_values: Sequence[int] = (1, 5, 10),
    device: str = "cpu",
    query_batch: int = 4,
    gallery_batch: int = 256,
    candidate_batch: int = 64,
    n_boot: int = 1000,
    bootstrap_seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Evaluate full-gallery and cosine-shortlist MaxSim as separate universes."""
    requested = set(universes)
    cosine_values = query_global @ gallery_global.T if cosine is None else np.asarray(cosine)
    ranks = {"cosine": strict_ranks(cosine_values, targets)}
    if "full_gallery" in requested:
        ranks["full_gallery"] = full_gallery_maxsim_ranks(
            patches.query,
            patches.gallery,
            targets,
            device=device,
            query_batch=query_batch,
            gallery_batch=gallery_batch,
        )
    if "cosine_shortlist" in requested:
        ranks["cosine_shortlist"] = cosine_shortlist_maxsim_ranks(
            query_global,
            gallery_global,
            patches.query,
            patches.gallery,
            targets,
            cosine_scores=cosine_values,
            shortlist=shortlist,
            device=device,
            query_batch=query_batch,
            candidate_batch=candidate_batch,
        )
    reached = np.ones(len(ranks["cosine"]), dtype=np.int8)
    table = {name: retrieval_metrics(reached, values, k_values).summary(6) for name, values in ranks.items()}
    table["paired"] = {
        name: _paired(
            np.asarray(sites),
            values,
            ranks["cosine"],
            k_values,
            n_boot,
            bootstrap_seed=bootstrap_seed,
        )
        for name, values in ranks.items()
        if name != "cosine"
    }
    return ranks, table


__all__ = [
    "RerankScores",
    "VisitedBatch",
    "VisitedEvaluation",
    "evaluate_maxsim_universes",
    "evaluate_visited",
    "expand_budget_prefixes",
    "reranked_records",
    "rescore_plain",
    "rescore_visited",
    "select_visited",
    "summarize_visited",
]
