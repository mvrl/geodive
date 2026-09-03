"""Run fixed-budget or validation-selected adaptive quadtree descent."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geodive.bounds.bundle import HeadBundle, HeadRecord, make_head_record, restore_head
from geodive.bounds.calibration import kappa_blom
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.heads import HeadScorer, M1cModule, RungModule, rung_matrices
from geodive.bounds.registry import HEAD_SPECS
from geodive.bounds.targets import oracle_priority, subtree_member_rows
from geodive.cache.schema import validate_bound_cache
from geodive.costs import CapAccounting, budget_fraction_to_cap
from geodive.metrics import mean_reciprocal_rank
from geodive.protocol import Fold, paired_site_bootstrap, site_kfold
from geodive.records import CanonicalRecords, make_canonical_records
from geodive.search import adaptive_order, bestfirst_order, cosine_matrices, plain_rank
from geodive.tree import PyramidTree, subtree_sizes

ZOOMEYE_BIASES = {f"zoomeye_b{value:02d}": value / 10.0 for value in range(0, 11, 2)}
VARIANCE_KAPPAS = (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
BLOM_SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
VARIANCE_ARMS = {"variance_fixedk", "variance_blom"}
FIT_FREE_ARMS = {"cosine", "oracle"}
ROW_FIELDS = ("anc_idx", "gap", "query_idx", "target_score", "dzoom")


@dataclass(frozen=True)
class DescentData:
    """Hold one validated cache and its immutable tree."""

    arrays: Mapping[str, np.ndarray]
    metadata: Mapping[str, Any]
    tree: PyramidTree
    identity: str


@dataclass(frozen=True)
class RunnerOptions:
    """Configure one in-process descent run."""

    mode: str
    arms: tuple[str, ...]
    seeds: tuple[int, ...] = (0, 1, 2)
    k: int = 3
    val_frac: float = 0.2
    strict_nodes: bool = True
    budget_pcts: tuple[float, ...] = (5.0, 10.0, 15.0, 25.0)
    tau_grid: tuple[float, ...] = ()
    tau_source: str = ""
    stop_k: int = 1
    target_reach: float = 95.0
    cap_frac: float = 0.6
    k_values: tuple[int, ...] = (1, 5, 10)
    n_boot: int = 1000
    baseline_arm: str = "sizeaware"
    record_visits: bool = False
    device: str = "cpu"
    fit: FitOptions = FitOptions()
    fit_seed_mode: str = "labeled"
    query_limit: int | None = None


@dataclass(frozen=True)
class DescentResult:
    """Return canonical records, summaries, selections, and fitted heads."""

    records: CanonicalRecords
    table: Mapping[str, Any]
    paired: Mapping[str, Any]
    selection: tuple[Mapping[str, Any], ...]
    fit: Mapping[str, tuple[Mapping[str, Any], ...]]
    heads: tuple[HeadRecord, ...]


def load_descent_data(stem: str | Path) -> DescentData:
    """Load arrays after validating the bound-cache pair."""
    info = validate_bound_cache(stem)
    with np.load(info.stem.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    tree = PyramidTree(info.metadata["node_ids"])
    return DescentData(arrays, info.metadata, tree, info.identity)


def _known_arm(arm: str) -> bool:
    return arm in HEAD_SPECS or arm in FIT_FREE_ARMS or arm in ZOOMEYE_BIASES or arm == "variance_blom"


def _validate_options(options: RunnerOptions) -> None:
    unknown = sorted(arm for arm in options.arms if not _known_arm(arm))
    if unknown:
        raise ValueError(f"arms: expected maintained names, got {unknown}")
    if options.mode not in {"fixed", "adaptive"}:
        raise ValueError(f"mode: expected fixed or adaptive, got {options.mode}")
    if not options.arms or len(set(options.arms)) != len(options.arms):
        raise ValueError(f"arms: expected unique non-empty names, got {options.arms}")
    if options.baseline_arm not in options.arms:
        raise ValueError(f"baseline_arm: expected configured arm, got {options.baseline_arm}")
    if options.query_limit is not None and options.query_limit <= 0:
        raise ValueError(f"query_limit: expected positive integer or None, got {options.query_limit}")
    if options.mode == "adaptive" and not options.tau_grid:
        raise ValueError("tau_grid: expected non-empty adaptive grid, got empty")
    if options.fit_seed_mode not in {"labeled", "base"}:
        raise ValueError(
            f"fit_seed_mode: expected labeled or base, got {options.fit_seed_mode}"
        )
    if options.fit_seed_mode == "base" and options.arms != ("tdm",):
        raise ValueError(f"arms: expected tdm-only base seed mode, got {options.arms}")


def _validated_tau_grid(values: Sequence[float]) -> tuple[float, ...]:
    grid = tuple(float(value) for value in values)
    if not grid or any(not math.isfinite(value) for value in grid):
        raise ValueError(f"tau_grid: expected non-empty finite values, got {grid}")
    if len(set(grid)) != len(grid):
        raise ValueError(f"tau_grid: expected unique values, got {grid}")
    return tuple(sorted(grid))


def resolve_tau_grid(values: Sequence[float], source: str | Path = "") -> tuple[float, ...]:
    """Resolve an adaptive grid from an explicit artifact or configured values."""
    if not source:
        return _validated_tau_grid(values)
    path = Path(source)
    if not path.is_file():
        raise ValueError(f"tau_source: expected readable JSON, got {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"tau_source: expected readable JSON, got {path}") from exc
    grid = payload.get("tau_grid") if isinstance(payload, Mapping) else None
    if grid is None and isinstance(payload, Mapping) and isinstance(payload.get("meta"), Mapping):
        grid = payload["meta"].get("tau_grid")
    if not isinstance(grid, list):
        raise ValueError(f"tau_source.tau_grid: expected non-empty list, got {type(grid).__name__}")
    return _validated_tau_grid(grid)


def _fit_arm_names(arms: Sequence[str]) -> tuple[str, ...]:
    output: list[str] = []
    for arm in arms:
        candidate = "variance_fixedk" if arm == "variance_blom" else arm
        if arm in ZOOMEYE_BIASES:
            candidate = "direct_pinball"
        if candidate not in FIT_FREE_ARMS and candidate not in output:
            output.append(candidate)
    return tuple(output)


def _train_rows(data: DescentData, fold: Fold) -> dict[str, np.ndarray]:
    train = set(int(value) for value in fold.split.train_q)
    mask = np.asarray([int(value) in train for value in data.arrays["query_idx"]], dtype=np.bool_)
    return {key: np.asarray(data.arrays[key])[mask] for key in ROW_FIELDS}


def _check_bundle_split(record: HeadRecord, fold: Fold) -> None:
    for name in ("train_q", "val_q", "test_q"):
        actual = np.asarray(getattr(record, name), dtype=np.int64)
        expected = np.asarray(getattr(fold.split, name), dtype=np.int64)
        if not np.array_equal(actual, expected):
            raise ValueError(f"head.{name}: expected fold {fold.index} partition, got mismatch")


def _obtain_heads(
    data: DescentData, options: RunnerOptions, fold: Fold, bundle: HeadBundle | None,
    members: Sequence[np.ndarray], node_zoom: np.ndarray,
) -> tuple[dict[str, torch.nn.Module], list[HeadRecord], dict[str, Mapping[str, Any]]]:
    modules, records, metrics = {}, [], {}
    for arm in _fit_arm_names(options.arms):
        if bundle is not None:
            record = bundle.select(arm, fold.seed, fold.index)
            _check_bundle_split(record, fold)
            module, fit_metrics = restore_head(record, device=options.device), dict(record.fit_metrics or {})
        else:
            fit_options = options.fit
            if options.fit_seed_mode == "base":
                fit_options = replace(fit_options, seed_override=fold.seed)
            module, fit_metrics = fit_head(
                arm, data.arrays["node_emb"], data.arrays["query_emb"], _train_rows(data, fold),
                fold.split.train_node_mask, members, base_seed=fold.seed, fold=fold.index,
                tree=data.tree, node_zoom=node_zoom, options=fit_options, device=options.device,
            )
            record = make_head_record(
                arm, fold.seed, fold.index, module, train_q=fold.split.train_q,
                val_q=fold.split.val_q, test_q=fold.split.test_q, fit_metrics=fit_metrics,
            )
        modules[arm], metrics[arm] = module, fit_metrics
        records.append(record)
    return modules, records, metrics


def _score_head(
    module: torch.nn.Module, data: DescentData, queries: np.ndarray,
    sizes: np.ndarray, zoom: np.ndarray, device: str,
) -> np.ndarray:
    if type(module) is M1cModule:
        return _direct_priority(module, data, queries, device)
    scorer = HeadScorer(
        module, data.arrays["node_emb"], subtree_size=sizes, node_zoom=zoom,
        device=device, optimized=True,
    )
    priority, _ = scorer.matrices(data.arrays["query_emb"][queries])
    return np.asarray(priority, dtype=np.float32)


@torch.no_grad()
def _direct_priority(
    module: M1cModule, data: DescentData, queries: np.ndarray, device: str,
) -> np.ndarray:
    target = torch.device(device)
    head = module.eval().to(target)
    nodes = torch.as_tensor(
        np.asarray(data.arrays["node_emb"], dtype=np.float32), device=target
    )
    query_values = torch.as_tensor(
        np.asarray(data.arrays["query_emb"][queries], dtype=np.float32), device=target
    )
    output = np.empty((len(query_values), len(nodes)), dtype=np.float32)
    for index, query in enumerate(query_values):
        aligned = query.unsqueeze(0).expand(len(nodes), -1)
        residual = head.sp(head.head(torch.cat([aligned, nodes], -1))).squeeze(-1)
        output[index] = ((nodes @ query) + residual).cpu().numpy()
    return output


def _zscore(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    return (values - values.mean(1, keepdims=True)) / (values.std(1, keepdims=True) + 1e-9)


def _zoomeye_priority(
    cosine: np.ndarray, direct: np.ndarray, depth: np.ndarray, bias: float,
) -> np.ndarray:
    max_depth = float(depth.max())
    weight = ((1.0 - bias) / max_depth**2) * depth**2 + bias
    return (_zscore(cosine) * weight[None, :] + _zscore(direct) * (1.0 - weight[None, :])).astype(np.float32)


def _variance_outputs(
    module: RungModule, data: DescentData, queries: np.ndarray, device: str,
) -> tuple[np.ndarray, np.ndarray]:
    location, scale, _ = rung_matrices(
        module, data.arrays["node_emb"], data.arrays["query_emb"], queries, device=device,
    )
    return np.asarray(location, np.float32), np.asarray(scale, np.float32)


def _budget_points(options: RunnerOptions, data: DescentData) -> tuple[CapAccounting, ...]:
    view = data.tree.index_view()
    points = tuple(
        budget_fraction_to_cap(value, len(data.tree.nodes), len(view.roots))
        for value in sorted(options.budget_pcts)
    )
    caps = [point.requested_cap for point in points]
    if not points or len(set(caps)) != len(caps):
        raise ValueError(f"budget_pcts: expected non-aliasing non-empty grid, got {options.budget_pcts}")
    return points


def _empty_rows() -> dict[str, list[Any]]:
    return {key: [] for key in (*("seed", "fold", "query", "site", "arm"), "budget_pct",
                                "requested_cap", "realized_cap", "reached", "rank", "tau")}


def _append_row(
    rows: dict[str, list[Any]], *, fold: Fold, query: int, site: int, arm: int,
    budget_pct: float, requested_cap: int, visited: Sequence[int], reached: int,
    rank: int, tau: float = math.nan,
) -> None:
    values = (fold.seed, fold.index, query, site, arm, budget_pct, requested_cap,
              len(visited), reached, rank, tau)
    for key, value in zip(rows, values, strict=True):
        rows[key].append(value)


def _fixed_records(
    rows: dict[str, list[Any]], visits: list[Sequence[int]] | None, priority: np.ndarray,
    cosine: np.ndarray, queries: np.ndarray, data: DescentData, fold: Fold,
    arm_index: int, points: Sequence[CapAccounting],
) -> None:
    view, targets = data.tree.index_view(), np.asarray(data.arrays["gt"], dtype=np.int64)
    maximum = max(point.requested_cap for point in points)
    for local, query in enumerate(queries):
        order = bestfirst_order(view.roots, view.children, priority[local], maximum)
        target, site = int(targets[query]), int(fold.split.node_root[targets[query]])
        for point in points:
            prefix = order[: point.requested_cap]
            reached, rank = plain_rank(cosine[local], target, prefix)
            _append_row(
                rows, fold=fold, query=int(query), site=site, arm=arm_index,
                budget_pct=point.requested_percent, requested_cap=point.requested_cap,
                visited=prefix, reached=reached, rank=rank,
            )
            if visits is not None:
                visits.append(prefix)


def _validation_reach(
    queries: np.ndarray, priority: np.ndarray, cosine: np.ndarray, data: DescentData,
    tau: float, cap: int, stop_k: int,
) -> float:
    view, targets = data.tree.index_view(), np.asarray(data.arrays["gt"], dtype=np.int64)
    reached = 0
    for local, query in enumerate(queries):
        visited = adaptive_order(
            view.roots, view.children, priority[local], cosine[local], tau, cap, stop_k=stop_k,
        )
        reached += int(int(targets[query]) in set(visited))
    return 100.0 * reached / len(queries)


def _select_tau(
    grid: Sequence[float], callback, target_reach: float,
) -> tuple[float, float, bool]:
    best_tau, best_reach = None, -math.inf
    for tau in sorted(float(value) for value in grid):
        reach = float(callback(tau))
        if reach > best_reach:
            best_tau, best_reach = tau, reach
        if reach >= target_reach:
            return tau, reach, True
    if best_tau is None:
        raise ValueError("tau_grid: expected non-empty grid, got empty")
    return best_tau, best_reach, False


def _adaptive_records(
    rows: dict[str, list[Any]], visits: list[Sequence[int]] | None, priority: np.ndarray,
    cosine: np.ndarray, queries: np.ndarray, data: DescentData, fold: Fold,
    arm_index: int, tau: float, cap: int, stop_k: int,
) -> None:
    view, targets = data.tree.index_view(), np.asarray(data.arrays["gt"], dtype=np.int64)
    for local, query in enumerate(queries):
        visited = adaptive_order(
            view.roots, view.children, priority[local], cosine[local], tau, cap, stop_k=stop_k,
        )
        target = int(targets[query])
        reached, rank = plain_rank(cosine[local], target, visited)
        _append_row(
            rows, fold=fold, query=int(query), site=int(fold.split.node_root[target]),
            arm=arm_index, budget_pct=math.nan, requested_cap=cap, visited=visited,
            reached=reached, rank=rank, tau=tau,
        )
        if visits is not None:
            visits.append(visited)


def _budget_label(value: float) -> str:
    return f"{value:.1f}" if math.isclose(value * 10.0, round(value * 10.0), abs_tol=1e-9) else f"{value:.2f}".rstrip("0")


def _summary_cell(records: CanonicalRecords, mask: np.ndarray, k_values: Sequence[int]) -> dict[str, Any]:
    rank = np.asarray(records.columns["rank"])[mask]
    reached = np.asarray(records.columns["reached"])[mask].astype(np.bool_)
    return {
        "reach": round(100.0 * float(reached.mean()), 2),
        **{f"R@{k}": round(100.0 * float((reached & (rank <= k)).mean()), 2) for k in k_values},
        "MRR": round(100.0 * mean_reciprocal_rank(np.where(reached, rank, 0)), 3),
        "n": int(mask.sum()),
    }


def _fixed_table(records: CanonicalRecords, options: RunnerOptions) -> dict[str, Any]:
    arm_col, budget = np.asarray(records.columns["arm"]), np.asarray(records.columns["budget_pct"])
    table = {}
    for arm_index, arm in enumerate(records.arms):
        table[arm] = {}
        for pct in sorted(options.budget_pcts):
            mask = (arm_col == arm_index) & np.isclose(budget, pct, rtol=0.0, atol=1e-9)
            table[arm][_budget_label(pct)] = _summary_cell(records, mask, options.k_values)
    return table


def _adaptive_table(
    records: CanonicalRecords, options: RunnerOptions, n_nodes: int,
) -> dict[str, Any]:
    arm_col, realized = np.asarray(records.columns["arm"]), np.asarray(records.columns["realized_cap"])
    table = {}
    for arm_index, arm in enumerate(records.arms):
        mask = arm_col == arm_index
        cell = _summary_cell(records, mask, options.k_values)
        cell["mean_encode_pct"] = round(100.0 * float(realized[mask].mean()) / n_nodes, 8)
        cell["mean_encoded"] = round(float(realized[mask].mean()), 6)
        cell["taus"] = sorted(set(float(value) for value in np.asarray(records.columns["tau"])[mask]))
        table[arm] = cell
    return table


def _aligned_masks(
    records: CanonicalRecords, arm: int, baseline: int, budget: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    arms, pcts = np.asarray(records.columns["arm"]), np.asarray(records.columns["budget_pct"])
    left, right = arms == arm, arms == baseline
    if budget is not None:
        left &= np.isclose(pcts, budget, rtol=0.0, atol=1e-9)
        right &= np.isclose(pcts, budget, rtol=0.0, atol=1e-9)
    seed, query = np.asarray(records.columns["seed"]), np.asarray(records.columns["query"])
    left_idx, right_idx = np.flatnonzero(left), np.flatnonzero(right)
    left_order = np.lexsort((query[left_idx], seed[left_idx]))
    right_order = np.lexsort((query[right_idx], seed[right_idx]))
    left_idx, right_idx = left_idx[left_order], right_idx[right_order]
    if not np.array_equal(seed[left_idx], seed[right_idx]) or not np.array_equal(query[left_idx], query[right_idx]):
        raise ValueError("records: expected paired seed-query surfaces, got misalignment")
    return left_idx, right_idx


def _paired_cell(
    records: CanonicalRecords, left: np.ndarray, right: np.ndarray,
    options: RunnerOptions,
) -> dict[str, Any]:
    rank, reached = np.asarray(records.columns["rank"]), np.asarray(records.columns["reached"])
    site = np.asarray(records.columns["site"])[left]
    left_reached, right_reached = reached[left].astype(bool), reached[right].astype(bool)
    pairs = {"reach": (left_reached, right_reached, 100.0)}
    pairs.update({
        f"R@{k}": (left_reached & (rank[left] <= k), right_reached & (rank[right] <= k), 100.0)
        for k in options.k_values
    })
    left_mrr = np.where(left_reached, 1.0 / np.maximum(rank[left], 1), 0.0)
    right_mrr = np.where(right_reached, 1.0 / np.maximum(rank[right], 1), 0.0)
    pairs["MRR"] = (left_mrr, right_mrr, 100.0)
    return {
        name: paired_site_bootstrap(site, a, b, n_boot=options.n_boot, seed=0, scale=scale).as_dict()
        for name, (a, b, scale) in pairs.items()
    }


def _paired_summary(records: CanonicalRecords, options: RunnerOptions) -> dict[str, Any]:
    baseline = records.arms.index(options.baseline_arm)
    output = {}
    budgets = sorted(options.budget_pcts) if options.mode == "fixed" else [None]
    for arm_index, arm in enumerate(records.arms):
        if arm_index == baseline:
            continue
        cells = {}
        for budget in budgets:
            left, right = _aligned_masks(records, arm_index, baseline, budget)
            cells["adaptive" if budget is None else _budget_label(budget)] = _paired_cell(
                records, left, right, options,
            )
        output[arm] = cells if options.mode == "fixed" else cells["adaptive"]
    return output


def summarize_records(
    records: CanonicalRecords, options: RunnerOptions, n_nodes: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Summarize an existing canonical record batch under runner options."""
    table = (_fixed_table(records, options) if options.mode == "fixed"
             else _adaptive_table(records, options, n_nodes))
    return table, _paired_summary(records, options)


def _query_ids(fold: Fold, limit: int | None) -> np.ndarray:
    values = np.asarray(fold.split.test_q, dtype=np.int64)
    return values if limit is None else values[:limit]


def _variance_priorities(
    arm: str, module: RungModule, data: DescentData, fold: Fold, test_q: np.ndarray,
    cosine_val: np.ndarray, options: RunnerOptions, sizes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Mapping[str, Any]]:
    del sizes
    val_q = np.asarray(fold.split.val_q, dtype=np.int64)
    mu_val, sigma_val = _variance_outputs(module, data, val_q, options.device)
    mu_test, sigma_test = _variance_outputs(module, data, test_q, options.device)
    view = data.tree.index_view()
    cap = budget_fraction_to_cap(5.0, len(data.tree.nodes), len(view.roots)).requested_cap
    targets = np.asarray(data.arrays["gt"], dtype=np.int64)
    scale = np.asarray(kappa_blom(subtree_sizes(data.tree)), np.float32) if arm == "variance_blom" else 1.0
    grid = BLOM_SCALES if arm == "variance_blom" else VARIANCE_KAPPAS
    best_value, best_hits = None, -1
    for value in grid:
        priority = mu_val + float(value) * scale * sigma_val
        hits = sum(int(int(targets[q]) in set(bestfirst_order(view.roots, view.children, priority[i], cap))) for i, q in enumerate(val_q))
        if hits > best_hits:
            best_value, best_hits = float(value), hits
    val = mu_val + float(best_value) * scale * sigma_val
    test = mu_test + float(best_value) * scale * sigma_test
    return test.astype(np.float32), val.astype(np.float32), {"scale": best_value, "val_reach": round(100.0 * best_hits / len(val_q), 2)}


def _priority_pair(
    arm: str, modules: Mapping[str, torch.nn.Module], data: DescentData, fold: Fold,
    test_q: np.ndarray, cosine_val: np.ndarray, cosine_test: np.ndarray,
    options: RunnerOptions, sizes: np.ndarray, zoom: np.ndarray, depth: np.ndarray,
    direct: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray | None, Mapping[str, Any]]:
    val_q = np.asarray(fold.split.val_q, dtype=np.int64)
    if arm == "cosine":
        return cosine_test, cosine_val, {}
    if arm == "oracle":
        return oracle_priority(cosine_test, data.tree), oracle_priority(cosine_val, data.tree), {}
    if arm in ZOOMEYE_BIASES:
        if direct is None:
            raise ValueError(f"arm: expected direct_pinball dependency, got missing for {arm}")
        test = _zoomeye_priority(cosine_test, direct[1], depth, ZOOMEYE_BIASES[arm])
        val = (_zoomeye_priority(cosine_val, direct[0], depth, ZOOMEYE_BIASES[arm])
               if len(cosine_val) else None)
        return test, val, {"bias": ZOOMEYE_BIASES[arm]}
    if arm == "direct_pinball" and direct is not None:
        return direct[1], direct[0] if options.mode == "adaptive" else None, {}
    if arm in VARIANCE_ARMS:
        return _variance_priorities(arm, modules["variance_fixedk"], data, fold, test_q, cosine_val, options, sizes)
    test = _score_head(modules[arm], data, test_q, sizes, zoom, options.device)
    val = _score_head(modules[arm], data, val_q, sizes, zoom, options.device) if options.mode == "adaptive" else None
    return test, val, {}


def _run_fold(
    data: DescentData, options: RunnerOptions, fold: Fold, bundle: HeadBundle | None,
    rows: dict[str, list[Any]], visits: list[Sequence[int]] | None,
) -> tuple[list[HeadRecord], dict[str, Mapping[str, Any]], list[Mapping[str, Any]]]:
    view = data.tree.index_view()
    sizes = subtree_sizes(data.tree).astype(np.float32)
    zoom, depth = view.zoom.astype(np.float32), view.depth.astype(np.float32)
    members = subtree_member_rows(data.tree)
    modules, heads, fit_metrics = _obtain_heads(data, options, fold, bundle, members, zoom)
    test_q, val_q = _query_ids(fold, options.query_limit), np.asarray(fold.split.val_q, np.int64)
    cosine_test = cosine_matrices(data.arrays["query_emb"][test_q], data.arrays["node_emb"], device=options.device)
    needs_val = options.mode == "adaptive" or any(arm in VARIANCE_ARMS for arm in options.arms)
    cosine_val = cosine_matrices(data.arrays["query_emb"][val_q], data.arrays["node_emb"], device=options.device) if needs_val else np.empty((0, len(data.tree.nodes)), np.float32)
    direct = None
    if any(arm in ZOOMEYE_BIASES for arm in options.arms):
        direct = (_score_head(modules["direct_pinball"], data, val_q, sizes, zoom, options.device),
                  _score_head(modules["direct_pinball"], data, test_q, sizes, zoom, options.device))
    points = _budget_points(options, data) if options.mode == "fixed" else ()
    cap = max(len(data.tree.index_view().roots) + 1, int(options.cap_frac * len(data.tree.nodes)))
    selections = []
    for arm_index, arm in enumerate(options.arms):
        test, val, extra = _priority_pair(
            arm, modules, data, fold, test_q, cosine_val, cosine_test,
            options, sizes, zoom, depth, direct,
        )
        fit_metrics[arm] = {**fit_metrics.get(arm, {}), **extra}
        if options.mode == "fixed":
            _fixed_records(rows, visits, test, cosine_test, test_q, data, fold, arm_index, points)
        else:
            callback = lambda tau: _validation_reach(val_q, val, cosine_val, data, tau, cap, options.stop_k)
            tau, reach, cleared = _select_tau(options.tau_grid, callback, options.target_reach)
            selections.append({"seed": fold.seed, "fold": fold.index, "arm": arm,
                               "tau": tau, "val_reach": round(reach, 2), "cleared_target": cleared})
            _adaptive_records(rows, visits, test, cosine_test, test_q, data, fold, arm_index, tau, cap, options.stop_k)
    return heads, fit_metrics, selections


def run_descent(
    data: DescentData, options: RunnerOptions, *, head_bundle: HeadBundle | None = None,
) -> DescentResult:
    """Run all seeds and folds and return canonical records plus summaries."""
    if options.mode == "adaptive":
        options = replace(options, tau_grid=resolve_tau_grid(options.tau_grid, options.tau_source))
    _validate_options(options)
    rows, visits = _empty_rows(), [] if options.record_visits else None
    heads, selections = [], []
    fit: dict[str, list[Mapping[str, Any]]] = {arm: [] for arm in options.arms}
    targets = np.asarray(data.arrays["gt"], dtype=np.int64)
    for seed in options.seeds:
        folds = site_kfold(data.tree, targets, k=options.k, seed=seed, val_frac=options.val_frac,
                           strict_nodes=options.strict_nodes)
        for fold in folds:
            fold_heads, metrics, selected = _run_fold(data, options, fold, head_bundle, rows, visits)
            heads.extend(fold_heads)
            selections.extend(selected)
            for arm, values in metrics.items():
                if arm in fit:
                    fit[arm].append({"seed": seed, "fold": fold.index, **values})
    records = make_canonical_records(options.arms, rows, visits)
    table, paired = summarize_records(records, options, len(data.tree.nodes))
    frozen_fit = {arm: tuple(values) for arm, values in fit.items()}
    return DescentResult(records, table, paired, tuple(selections), frozen_fit, tuple(heads))


def with_query_limit(options: RunnerOptions, limit: int | None) -> RunnerOptions:
    """Return options with a test-only per-fold query limit."""
    return replace(options, query_limit=limit)


__all__ = [
    "DescentData", "DescentResult", "RunnerOptions", "ZOOMEYE_BIASES",
    "load_descent_data", "resolve_tau_grid", "run_descent", "summarize_records", "with_query_limit",
]
