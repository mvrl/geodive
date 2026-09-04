"""Build normalized paper inputs from compact summaries and per-query records."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geodive.io import ArtifactInfo, atomic_write, portable_payload, roots
from geodive.publication.config import ReportConfig
from geodive.metrics import PIXEL_AREA_BUCKETS, POLICY_SIZE_BUCKETS
from geodive.protocol import paired_site_bootstrap, site_bootstrap_ci
from geodive.publication.assets import PROSE_FIELDS
from geodive.publication.numbers_gate import (
    MECHANISM_PROFILE_SOURCES,
    mechanism_profile_reference,
    mechanism_source_path,
    router_profile_reference,
    router_record_key,
)
from geodive.publication.text import encoder_text_rows
from geodive.tree import tree_from_metadata

IMAGE_AREA = 256 * 256
POLICY_BUDGETS = (5.0, 10.0, 25.0)
POLICY_ARMS = ("otm_r0", "vas_flat_leaf", "rl_pointer_bc", "rl_pointer_ctrl")
CAMERA_READY_ONLY_INPUTS = frozenset({"mechanism_exact_cap"})


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a mapping-valued JSON artifact."""
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"input: expected readable JSON, got {source}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"input: expected JSON mapping, got {type(value).__name__}")
    return value


def source_paths(config: ReportConfig) -> dict[str, Path]:
    """Resolve configured inputs beneath the data root."""
    root = roots().data
    return {name: root / value for name, value in config.bundle_inputs.items()}


def required_source_paths(config: ReportConfig) -> dict[str, Path]:
    """Return inputs that must exist for the selected publication profile."""
    paths = source_paths(config)
    if config.profile == "camera_ready":
        return paths
    return {name: path for name, path in paths.items() if name not in CAMERA_READY_ONLY_INPUTS}


def _decode(values: np.ndarray) -> tuple[str, ...]:
    return tuple(
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values.tolist()
    )


def load_records(path: str | Path) -> dict[str, Any]:
    """Load only scalar columns shared by persisted report records."""
    source = Path(path)
    try:
        with np.load(source, allow_pickle=False) as archive:
            arms = _decode(np.asarray(archive["arms"]))
            budget_key = "pct" if "pct" in archive.files else "budget_pct"
            fields = ("seed", "query", "site", "arm", "reached")
            output = {name: np.asarray(archive[name]) for name in fields}
            if "fold" in archive.files:
                output["fold"] = np.asarray(archive["fold"])
            if "policy_ms_query" in archive.files:
                output["policy_ms_query"] = np.asarray(archive["policy_ms_query"], dtype=np.float64)
            output["budget"] = np.asarray(archive[budget_key], dtype=np.float64)
            rank_key = "rank" if "rank" in archive.files else "plain_rank"
            output["rank"] = np.asarray(archive[rank_key], dtype=np.int64)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"records: expected scalar report columns, got {source}") from exc
    lengths = {len(value) for value in output.values()}
    if len(lengths) != 1:
        raise ValueError(f"records: expected aligned columns, got lengths {sorted(lengths)}")
    output.update({"arms": arms, "path": str(source)})
    return output


def _records_from_cells(root: Path, pattern: str, expected_queries: int) -> dict[str, Any]:
    paths = sorted(root.glob(pattern))
    if len(paths) != 9:
        raise ValueError(f"pointer cells: expected 9 files, got {len(paths)}")
    records = [load_records(path) for path in paths]
    if len({record["arms"] for record in records}) != 1:
        raise ValueError("pointer cells: expected one arm catalog, got mismatch")
    _validate_pointer_cells(paths, records, expected_queries)
    names = ["seed", "fold", "query", "site", "arm", "reached", "budget", "rank"]
    if all("policy_ms_query" in record for record in records):
        names.append("policy_ms_query")
    output = {name: np.concatenate([record[name] for record in records]) for name in names}
    output.update({"arms": records[0]["arms"], "path": str(root)})
    return output


def _pointer_row_keys(record: Mapping[str, Any]) -> list[tuple[int, int, float]]:
    return list(zip(
        np.asarray(record["query"], dtype=int).tolist(),
        np.asarray(record["arm"], dtype=int).tolist(),
        np.asarray(record["budget"], dtype=float).tolist(),
    ))


def _validate_pointer_rows(record: Mapping[str, Any], key: tuple[int, int]) -> set[int]:
    queries = set(np.asarray(record["query"], dtype=int).tolist())
    expected = {(query, arm, budget) for query in queries
                for arm in range(len(record["arms"])) for budget in POLICY_BUDGETS}
    observed = _pointer_row_keys(record)
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError(f"pointer cell rows {key}: expected query-arm-budget grid, got mismatch")
    return queries


def _validate_pointer_cells(
    paths: Sequence[Path], records: Sequence[Mapping[str, Any]], expected_queries: int,
) -> None:
    expected = {(seed, fold) for seed in range(3) for fold in range(3)}
    identities: dict[tuple[int, int], set[int]] = {}
    for path, record in zip(paths, records):
        match = re.fullmatch(r"cell_s(\d+)_f(\d+)\.records\.npz", path.name)
        if match is None:
            raise ValueError(f"pointer cell name: expected seed-fold identity, got {path.name}")
        key = tuple(int(value) for value in match.groups())
        observed = (set(np.asarray(record["seed"], dtype=int).tolist()),
                    set(np.asarray(record.get("fold", []), dtype=int).tolist()))
        if observed != ({key[0]}, {key[1]}):
            raise ValueError(f"pointer cell identity: expected {key}, got {observed}")
        identities[key] = _validate_pointer_rows(record, key)
    if set(identities) != expected:
        raise ValueError(f"pointer cells: expected {sorted(expected)}, got {sorted(identities)}")
    universes = []
    for seed in range(3):
        partitions = [identities[(seed, fold)] for fold in range(3)]
        overlap = ((partitions[0] & partitions[1]) | (partitions[0] & partitions[2]) |
                   (partitions[1] & partitions[2]))
        if overlap:
            raise ValueError(f"pointer seed {seed} folds: expected disjoint queries, got overlap")
        universes.append(set().union(*partitions))
    if any(universe != universes[0] for universe in universes[1:]):
        raise ValueError("pointer seed coverage: expected identical query sets, got mismatch")
    if len(universes[0]) != expected_queries:
        raise ValueError(
            f"pointer query coverage: expected {expected_queries}, got {len(universes[0])}"
        )


def _arm_mask(records: Mapping[str, Any], arm: str, budget: float) -> np.ndarray:
    if arm not in records["arms"]:
        raise ValueError(f"arm: expected one of {list(records['arms'])}, got {arm}")
    arm_id = records["arms"].index(arm)
    return (records["arm"] == arm_id) & np.isclose(records["budget"], budget, atol=1e-8)


def _metric(records: Mapping[str, Any], mask: np.ndarray, name: str) -> np.ndarray:
    if name == "reach":
        return np.asarray(records["reached"])[mask].astype(np.float64)
    if name.startswith("R@"):
        return (np.asarray(records["rank"])[mask] <= int(name[2:])).astype(np.float64)
    if name == "MRR":
        rank = np.asarray(records["rank"])[mask].astype(np.float64)
        reached = np.asarray(records["reached"])[mask].astype(bool)
        return np.divide(1.0, rank, out=np.zeros_like(rank), where=reached & (rank > 0))
    raise ValueError(f"metric: expected reach, recall, or MRR, got {name}")


def _summary(records: Mapping[str, Any], arm: str, budget: float) -> dict[str, float | int]:
    mask = _arm_mask(records, arm, budget)
    if not mask.any():
        raise ValueError(f"records: expected {arm} at {budget:g}, got empty")
    result = {
        "n": int(mask.sum()),
        "reach": 100.0 * float(_metric(records, mask, "reach").mean()),
        "R@1": 100.0 * float(_metric(records, mask, "R@1").mean()),
        "R@5": 100.0 * float(_metric(records, mask, "R@5").mean()),
        "R@10": 100.0 * float(_metric(records, mask, "R@10").mean()),
        "MRR": float(_metric(records, mask, "MRR").mean()),
    }
    if "policy_ms_query" in records:
        result["seconds_per_query"] = float(np.asarray(records["policy_ms_query"])[mask].mean() / 1000.0)
    return result


def nine_cell_summary(root: str | Path, expected_queries: int = 5000) -> dict[str, Any]:
    """Pool the persisted image pointer cells by arm and budget."""
    records = _records_from_cells(Path(root), "cell_s*_f*.records.npz", expected_queries)
    table = {
        arm: {str(int(budget)): _summary(records, arm, budget) for budget in POLICY_BUDGETS}
        for arm in records["arms"]
    }
    return {"schema_version": 1, "cells": 9, "table": table, "records": records}


def _size_row(records: Mapping[str, Any], arm: str, bucket: np.ndarray) -> dict[str, Any]:
    mask = _arm_mask(records, arm, 5.0)
    labels = [item.label for item in POLICY_SIZE_BUCKETS.buckets]
    row = {}
    for index, label in enumerate(labels):
        selected = mask & (bucket[np.asarray(records["query"], dtype=np.int64)] == index)
        row[label] = {"R@10": round(100.0 * float(_metric(records, selected, "R@10").mean()), 2),
                      "n_records": int(selected.sum())}
    row["all"] = {"R@10": round(100.0 * float(_metric(records, mask, "R@10").mean()), 2),
                  "n_records": int(mask.sum())}
    return row


def size_policy_table(paths: Mapping[str, Path], pointer: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute the size-stratified policy table from record endpoints."""
    with np.load(paths["bound_cache"], allow_pickle=False) as archive:
        fractions = np.asarray(archive["size_fracs"], dtype=np.float64)
    bucket = POLICY_SIZE_BUCKETS.assign(fractions)
    base = load_records(paths["budget_records"])
    otm, vas = load_records(paths["policy_otm"]), load_records(paths["policy_vas"])
    sources = {
        "sizeaware": (base, "sizeaware"), "direct_pinball": (base, "direct_pinball"),
        "cosine": (base, "cosine"), "zoomeye_b00": (base, "zoomeye_b00"),
        "oracle": (base, "oracle"), "otm_r0": (otm, "otm_r0"),
        "rl_pointer_bc": (pointer["records"], "rl_pointer_bc"),
        "vas_flat_leaf": (vas, "vas_flat_leaf"),
    }
    table = {name: _size_row(records, arm, bucket) for name, (records, arm) in sources.items()}
    counts = {item.label: int((bucket == index).sum()) for index, item in enumerate(POLICY_SIZE_BUCKETS.buckets)}
    if tuple(counts.values()) != (2582, 1311, 783, 324):
        raise ValueError(f"size buckets: expected [2582, 1311, 783, 324], got {list(counts.values())}")
    return {"schema_version": 1, "bucket_counts": counts, "table": table}


def _sort_pair(records: Mapping[str, Any], mask: np.ndarray) -> np.ndarray:
    index = np.flatnonzero(mask)
    return index[np.lexsort((records["query"][index], records["seed"][index]))]


def _paired_policy(
    policy: Mapping[str, Any], arm: str, reference: Mapping[str, Any], budget: float,
) -> dict[str, Any]:
    left = _sort_pair(policy, _arm_mask(policy, arm, budget))
    right = _sort_pair(reference, _arm_mask(reference, "sizeaware", budget))
    left_key = np.column_stack((policy["seed"][left], policy["query"][left]))
    right_key = np.column_stack((reference["seed"][right], reference["query"][right]))
    if left_key.shape != right_key.shape or not np.array_equal(left_key, right_key):
        raise ValueError(f"policy.{arm}.{budget:g}: expected exact seed-query join, got mismatch")
    if not np.array_equal(policy["site"][left], reference["site"][right]):
        raise ValueError(f"policy.{arm}.{budget:g}: expected identical sites, got mismatch")
    a = (policy["rank"][left] <= 10).astype(np.float64)
    b = (reference["rank"][right] <= 10).astype(np.float64)
    result = paired_site_bootstrap(policy["site"][left], a, b, n_boot=1000, seed=0, scale=100.0)
    return {**result.as_dict(), "n": len(left)}


def policy_rows(paths: Mapping[str, Path], pointer: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute learned-policy levels and paired unified-reference deltas."""
    reference = load_records(paths["budget_records"])
    sources = {
        "otm_r0": load_records(paths["policy_otm"]),
        "vas_flat_leaf": load_records(paths["policy_vas"]),
        "rl_pointer_bc": pointer["records"], "rl_pointer_ctrl": pointer["records"],
    }
    rows = {}
    for arm in POLICY_ARMS:
        rows[arm] = {}
        for budget in POLICY_BUDGETS:
            rows[arm][str(float(budget))] = {
                **_summary(sources[arm], arm, budget),
                "paired": _paired_policy(sources[arm], arm, reference, budget),
            }
    timing_sources = {"otm": (load_json(paths["policy_otm_timing"]), "otm_r0"),
                      "vas": (load_json(paths["policy_vas_timing"]), "vas_flat_leaf")}
    timing = {name: {str(budget): source["timing"]["table"][arm][str(budget)]["mean_s_per_query"]
                     for budget in POLICY_BUDGETS}
              for name, (source, arm) in timing_sources.items()}
    reference_rows = {str(budget): _summary(reference, "sizeaware", budget)
                      for budget in POLICY_BUDGETS}
    return {"schema_version": 1, "reference": reference_rows, "rows": rows, "timing": timing}


def _pair_cell(
    records: Mapping[str, Any], left: np.ndarray, right: np.ndarray, metric: str,
) -> dict[str, Any]:
    a, b = _metric(records, left, metric), _metric(records, right, metric)
    result = paired_site_bootstrap(records["site"][left], a, b, n_boot=1000, seed=0, scale=100.0)
    return {"delta": round(result.observed, 2), "ci": [round(result.lo, 2), round(result.hi, 2)]}


def _stratum_cell(
    records: Mapping[str, Any], include: np.ndarray, budget: float,
) -> dict[str, Any]:
    left = _sort_pair(records, _arm_mask(records, "sizeaware", budget) & include)
    right = _sort_pair(records, _arm_mask(records, "direct_pinball", budget) & include)
    left_key = np.column_stack((records["seed"][left], records["query"][left]))
    right_key = np.column_stack((records["seed"][right], records["query"][right]))
    if not np.array_equal(left_key, right_key):
        raise ValueError(f"stratum.{budget:g}: expected paired seed-query rows, got mismatch")
    return {"n": len(left), "paired": {
        metric: _pair_cell(records, left, right, metric) for metric in ("reach", "R@1", "R@10")
    }}


def stratified_rows(paths: Mapping[str, Path]) -> dict[str, Any]:
    """Recompute object-area and target-depth gains on unified records."""
    records = load_records(paths["router_records"])
    cache_path = paths["bound_cache"]
    with np.load(cache_path, allow_pickle=False) as archive:
        fractions, targets = np.asarray(archive["size_fracs"]), np.asarray(archive["gt"])
    metadata = load_json(cache_path.with_suffix(".json"))
    tree = tree_from_metadata(metadata)
    depths = tree.index_view().depth[targets]
    leaves = tree.index_view().is_leaf[targets]
    query = np.asarray(records["query"], dtype=np.int64)
    areas = PIXEL_AREA_BUCKETS.assign(fractions * IMAGE_AREA)
    by_size, by_depth, leaf = {}, {}, {}
    for budget in POLICY_BUDGETS:
        key = str(float(budget))
        by_size[key] = {
            bucket.key: _stratum_cell(records, areas[query] == index, budget)
            for index, bucket in enumerate(PIXEL_AREA_BUCKETS.buckets) if index > 0
        }
        by_depth[key] = {str(depth): _stratum_cell(records, depths[query] == depth, budget)
                         for depth in range(5)}
        leaf[key] = _stratum_cell(records, leaves[query], budget)
    return {"schema_version": 1, "by_size": by_size, "by_depth": by_depth, "leaf": leaf}


def zoomeye_rows(root: str | Path) -> dict[str, Any]:
    """Pool the two disjoint LLaVA completion cohorts into fifty queries."""
    base = load_json(Path(root) / "ranking_harmonized.json")
    extra = load_json(Path(root) / "ranking_harmonized_completion16_r2.json")
    rows = list(base["runs"]["llava_caption_first_tiles4"]["per_query"])
    rows += list(extra["runs"]["llava_caption_first_tiles4_completion16_r2"]["per_query"])
    budgets = (1.5, 2.0, 3.0, 5.0, 10.0, 25.0)
    actual_budgets = {float(row["requested_encode_pct"]) for row in rows}
    if actual_budgets != set(budgets):
        raise ValueError(f"zoomeye budgets: expected {list(budgets)}, got {sorted(actual_budgets)}")
    keys = {(int(row["parent_pool_index"]), float(row["requested_encode_pct"])) for row in rows}
    if len(rows) != 300 or len(keys) != 300:
        raise ValueError(f"zoomeye rows: expected 300 unique query-budget rows, got {len(keys)}")
    counts = {budget: sum(float(row["requested_encode_pct"]) == budget for row in rows)
              for budget in budgets}
    if set(counts.values()) != {50}:
        raise ValueError(f"zoomeye budget counts: expected 50 each, got {counts}")
    query_sets = [{int(row["parent_pool_index"]) for row in rows
                   if float(row["requested_encode_pct"]) == budget} for budget in budgets]
    if any(queries != query_sets[0] for queries in query_sets[1:]):
        raise ValueError("zoomeye queries: expected identical cohort per budget, got mismatch")
    output = {}
    for budget in budgets:
        selected = [row for row in rows if float(row["requested_encode_pct"]) == budget]
        reach = sum(bool(row["reached"]) for row in selected)
        native = sum(row["native_rank"] is not None and int(row["native_rank"]) <= 10 for row in selected)
        cosine = sum(int(row["harmonized_cosine_rank"]) <= 10 for row in selected)
        output[str(budget)] = {"n": 50, "reach": 2 * reach, "native_R@10": 2 * native,
                               "cosine_R@10": 2 * cosine}
    return {"schema_version": 1, "table": output, "attrition": {"initial": 34, "replayed": 16}}


def _source_table(path: Path, arm: str, budget: str) -> Mapping[str, Any]:
    return load_json(path)["table"][arm][budget]


def _record_mrr(path: Path, arm: str, budget: float | None = None) -> float:
    with np.load(path, allow_pickle=False) as archive:
        arms = _decode(np.asarray(archive["arms"]))
        selected = np.asarray(archive["arm"]) == arms.index(arm)
        if budget is not None:
            budget_key = "pct" if "pct" in archive.files else "budget_pct"
            selected &= np.isclose(np.asarray(archive[budget_key]), budget, atol=1e-8)
        reached = np.asarray(archive["reached"])[selected].astype(bool)
        rank_key = "rank" if "rank" in archive.files else "maxsim_rank"
        rank = np.asarray(archive[rank_key])[selected].astype(np.float64)
    values = np.divide(1.0, rank, out=np.zeros_like(rank), where=reached & (rank > 0))
    return float(values.mean())


def _object_ablation(paths: Mapping[str, Path], submitted_path: Path) -> dict[str, Any]:
    records = load_records(paths["router_records"])
    text = load_json(paths["ablation_text"])["table"]
    arms = ("cosine", "variance_fixedk", "zoomaware", "direct_pinball",
            "zoomeye_b00", "sizeaware", "oracle")
    submitted = load_json(submitted_path).get("rows")
    if not isinstance(submitted, Mapping):
        raise ValueError(f"ablation submitted rows: expected mapping, got {type(submitted).__name__}")
    if set(submitted) != set(arms):
        raise ValueError(f"ablation submitted rows: expected {sorted(arms)}, got {sorted(submitted)}")
    invalid = {arm: len(submitted[arm]) if isinstance(submitted[arm], Sequence) else None
               for arm in arms if not isinstance(submitted[arm], Sequence) or len(submitted[arm]) != 6}
    if invalid:
        raise ValueError(f"ablation submitted cells: expected 6 per row, got {invalid}")
    rows = []
    for arm in arms:
        obj = _summary(records, arm, 10.0)
        txt = text[arm]["10.0"]
        rows.append({"arm": arm, "object": obj, "submitted_display": submitted[arm],
                     "text": {"R@50": txt["R@50"], "R@100": submitted[arm][4],
                              "MRR": txt["MRR"]}})
    return {
        "schema_version": 1,
        "submitted_basis": {
            "path": str(submitted_path),
            "submitted_fields": ["submitted_display"],
            "camera_ready_frozen_fields": ["text.R@100"],
        },
        "rows": rows,
    }


def _image_encoder_rows(paths: Mapping[str, Path]) -> dict[str, Any]:
    files = ("enc_frozen_dinov3.json", "enc_georsclip_vitl14.json",
             "enc_remoteclip_vitl14.json", "enc_dinov2_vitl14.json", "enc_clip_vitb32.json")
    rows = {}
    base = load_json(paths["router_summary"])["table"]
    catalogs = {"adapted": base, **{name.removeprefix("enc_").removesuffix(".json"):
                                    load_json(paths["encoders"] / name)["table"] for name in files}}
    for name, table in catalogs.items():
        values = {arm: float(table[arm]["10.0"]["R@10"])
                  for arm in ("cosine", "direct_pinball", "sizeaware", "oracle")}
        values["gain"] = values["sizeaware"] - values["direct_pinball"]
        values["closed"] = 100.0 * values["gain"] / (values["oracle"] - values["direct_pinball"])
        rows[name] = values
    return {"schema_version": 1, "rows": rows}


def _text_grid(paths: Mapping[str, Path], profile: str) -> dict[str, Any]:
    table = load_json(paths["text_results"] / "gallery_s74_ext.json")["table"]
    rows = {str(budget): {arm: {name: table[arm][str(budget)][name] for name in ("reach", "R@50")}
                          for arm in ("cosine", "direct_pinball", "sizeaware", "oracle")}
            for budget in (2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 50.0)}
    count = 4000 if profile == "submitted" else 4522
    return {"schema_version": 1, "query_count": count, "rows": rows}


def _submitted_strata(paths: Mapping[str, Path]) -> dict[str, Any]:
    size = load_json(paths["strata_submitted_basis_size"])
    depth = load_json(paths["strata_submitted_basis_depth"])
    return {"schema_version": 1, "by_size": size["by_size"],
            "by_depth": depth["by_depth"], "leaf": depth["leaf"]}


def _mechanism_rows(paths: Mapping[str, Path], profile: str) -> dict[str, Any]:
    references = {}
    for source in MECHANISM_PROFILE_SOURCES[profile]:
        references[source.source] = load_json(mechanism_source_path(source, paths))
    resolved = mechanism_profile_reference(profile, references)
    return {"schema_version": 1, **resolved}


def _main_full(paths: Mapping[str, Path], config: ReportConfig) -> dict[str, Any]:
    basis = config.costs
    n_nodes = 20608
    latency_forwards = n_nodes * basis.cascade_latency_ratio + basis.cascade_shortlist
    flop_forwards = n_nodes * basis.cascade_flops_ratio + basis.cascade_shortlist
    router_summary = load_json(paths["router_summary"])
    router = router_profile_reference(
        config.profile, router_summary, router_summary, load_json(paths["tdm_verification"]),
    )
    router_records = load_records(paths[router_record_key(config.profile, "cosine", 5.0)])
    record_metrics = {
        arm: {str(budget): _summary(router_records, arm, budget) for budget in POLICY_BUDGETS}
        for arm in ("cosine", "zoomeye_b00", "sizeaware", "oracle")
    }
    late_mrr = {str(budget): _record_mrr(paths["rerank_maxsim_records"], "sizeaware", budget)
                for budget in POLICY_BUDGETS}
    return {
        "schema_version": 1, "router": router["table"],
        "budget": load_json(paths["budget_summary"])["table"],
        "adaptive": load_json(paths["adaptive_summary"])["table"],
        "adaptive_oracle": load_json(paths["adaptive_oracle"])["val_selected"],
        "rerank": load_json(paths["rerank_canonical"])["table"],
        "record_metrics": record_metrics, "late_mrr": late_mrr,
        "adaptive_mrr": _record_mrr(paths["adaptive_records"], "sizeaware"),
        "adaptive_oracle_mrr": _record_mrr(paths["adaptive_oracle_records"], "oracle"),
        "tdm_mrr": _record_mrr(
            paths[router_record_key(config.profile, "tdm", 10.0)], "tdm", 10.0,
        ),
        "tdm": load_json(paths["tdm_verification"])["full_precision_cells"]["fixed"],
        "controls": {name: load_json(paths["main_controls"] / filename) for name, filename in
                     (("uniform", "subsample_cv.json"), ("coarse", "coarse_level_cv.json"),
                      ("cascade", "cascade_cv.json"))},
        "costs": {"forward_ms_per_tile": basis.forward_ms_per_tile,
                  "gflops_per_tile": basis.gflops_per_tile,
                  "cascade_shortlist": basis.cascade_shortlist,
                  "cascade_encode_pct": 100.0 * latency_forwards / n_nodes,
                  "cascade_seconds": basis.forward_ms_per_tile * latency_forwards / 1000.0,
                  "cascade_latency_forwards": latency_forwards,
                  "cascade_flop_forwards": flop_forwards,
                  "cascade_tflops": basis.gflops_per_tile *
                  (latency_forwards if config.profile == "submitted" else flop_forwards) / 1000.0},
    }


def _blom_rows(paths: Mapping[str, Path]) -> dict[str, Any]:
    blom, gaps = load_json(paths["blom"]), load_json(paths["blom_gaps"])
    rows = {key: {**cell, "mean_gap": gaps["buckets"][key]["mean_gap"],
                  "q99_gap": gaps["buckets"][key]["q99_gap"]}
            for key, cell in blom["buckets"].items()}
    return {"schema_version": 1, "n_pairs": blom["protocol"]["n_pairs"], "rows": rows}


def _prose_controls(paths: Mapping[str, Path]) -> dict[str, Any]:
    excluded = {"adaptive_summary", "adaptive_oracle", "router_summary",
                "rerank_canonical", "rerank_maxsim", "rerank_plain"}
    fields = {name: selected for sources in PROSE_FIELDS.values()
              for name, selected in sources.items() if name not in excluded}
    fields["closure"] = (("status",), ("verdict",), *fields["closure"])
    sources = {}
    for name, selected in fields.items():
        data = load_json(paths[name])
        sources[name] = {".".join(field): _field_value(data, field) for field in selected}
    return {"schema_version": 1, "sources": sources}


def _field_value(value: Mapping[str, Any], field: Sequence[str]) -> Any:
    current: Any = value
    for key in field:
        if not isinstance(current, Mapping) or key not in current:
            raise ValueError(f"{'.'.join(field)}: expected source field, got missing")
        current = current[key]
    return current


def build_inputs(config: ReportConfig, mode: str) -> dict[str, ArtifactInfo]:
    """Build all normalized JSON inputs consumed by paper artifacts."""
    paths, output = source_paths(config), Path(config.output) / "inputs"
    submitted_values = Path(config.output) / config.submitted_values
    pointer = nine_cell_summary(paths["rl_pointer"])
    strata = stratified_rows(paths)
    payloads = {
        "m_f3_pareto": {"budget": load_json(paths["budget_summary"]), "adaptive": load_json(paths["adaptive_summary"]), "pointer": pointer["table"]},
        "m_t1_ablation": _object_ablation(paths, submitted_values / "tab_ablation_joint.json"), "m_t2_rerank": {"fixed": load_json(paths["rerank_canonical"]), "adaptive": load_json(paths["adaptive_maxsim"]), "exhaustive": load_json(paths["exhaustive_maxsim"])},
        "m_t3_size_strata": size_policy_table(paths, pointer),
        "s_t1_text_grid": _text_grid(paths, config.profile),
        "s_t2_text_encoders": {"schema_version": 1, "rows": encoder_text_rows(paths["text_results"])},
        "s_t3_image_encoders": _image_encoder_rows(paths),
        "s_t4_strata": {"schema_version": 1, "submitted": _submitted_strata(paths),
                        "camera_ready": strata},
        "s_t5_main_full": _main_full(paths, config), "s_t6_blom": _blom_rows(paths),
        "s_t7_zoomeye": zoomeye_rows(paths["zoomeye"]), "s_t8_policies": policy_rows(paths, pointer),
        "s_t9_mechanisms": _mechanism_rows(paths, config.profile), "s_t10_synthetic_depth": load_json(paths["synthetic_depth"]),
        "prose_controls": _prose_controls(paths),
    }
    path_roots = {"data": roots().data, "results": roots().results,
                  "repo": Path(__file__).parents[2]}
    return {name: atomic_write(output / f"{name}.json", portable_payload(value, path_roots),
                               kind="json", mode=mode)
            for name, value in payloads.items()}


__all__ = ["build_inputs", "load_json", "load_records", "nine_cell_summary",
           "policy_rows", "required_source_paths", "size_policy_table", "source_paths",
           "stratified_rows", "zoomeye_rows"]
