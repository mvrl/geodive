"""Build normalized paper inputs from compact summaries and per-query records."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geodive.config import ReportConfig
from geodive.io import ArtifactInfo, atomic_write, portable_payload
from geodive.metrics import PIXEL_AREA_BUCKETS, POLICY_SIZE_BUCKETS
from geodive.protocol import paired_site_bootstrap, site_bootstrap_ci
from geodive.reports.text import encoder_text_rows
from geodive.tree import tree_from_metadata

IMAGE_AREA = 256 * 256
POLICY_BUDGETS = (5.0, 10.0, 25.0)
POLICY_ARMS = ("otm_r0", "vas_flat_leaf", "rl_pointer_bc", "rl_pointer_ctrl")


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
    root = config.paths.data_root
    return {name: root / value for name, value in config.bundle_inputs.items()}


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


def _records_from_cells(root: Path, pattern: str) -> dict[str, Any]:
    paths = sorted(root.glob(pattern))
    if len(paths) != 9:
        raise ValueError(f"pointer cells: expected 9 files, got {len(paths)}")
    records = [load_records(path) for path in paths]
    if len({record["arms"] for record in records}) != 1:
        raise ValueError("pointer cells: expected one arm catalog, got mismatch")
    names = ["seed", "query", "site", "arm", "reached", "budget", "rank"]
    if all("policy_ms_query" in record for record in records):
        names.append("policy_ms_query")
    output = {name: np.concatenate([record[name] for record in records]) for name in names}
    output.update({"arms": records[0]["arms"], "path": str(root)})
    return output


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


def nine_cell_summary(root: str | Path) -> dict[str, Any]:
    """Pool the persisted image pointer cells by arm and budget."""
    records = _records_from_cells(Path(root), "cell_s*_f*.records.npz")
    table = {
        arm: {str(int(budget)): _summary(records, arm, budget) for budget in POLICY_BUDGETS}
        for arm in records["arms"]
    }
    return {"schema_version": 1, "cells": 9, "table": table, "records": records}


def text_pointer_summary(root: str | Path) -> dict[str, Any]:
    """Pool the persisted text pointer cells by arm and budget."""
    records = _records_from_cells(Path(root), "s*f*.records.npz")
    table = {}
    for arm in records["arms"]:
        table[arm] = {}
        for budget in POLICY_BUDGETS:
            cell = _summary(records, arm, budget)
            mask = _arm_mask(records, arm, budget)
            cell.update({name: 100.0 * float(_metric(records, mask, name).mean())
                         for name in ("R@50", "R@100")})
            table[arm][str(float(budget))] = cell
    return {"schema_version": 1, "cells": 9, "query_count": 4522, "table": table}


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
    keys = {(int(row["parent_pool_index"]), float(row["requested_encode_pct"])) for row in rows}
    if len(rows) != 300 or len(keys) != 300:
        raise ValueError(f"zoomeye rows: expected 300 unique query-budget rows, got {len(keys)}")
    output = {}
    for budget in (1.5, 2.0, 3.0, 5.0, 10.0, 25.0):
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


def _reference_ablation(path: Path) -> dict[str, list[float]]:
    labels = {"Cosine": "cosine", "Variance": "variance_fixedk", "Node zoom": "zoomaware",
              "Scalar bound": "direct_pinball", "$+$ ZoomEye sched.": "zoomeye_b00",
              "$\\mathbf{+}$ \\textbf{subtree size}": "sizeaware", "\\emph{Oracle}": "oracle"}
    output = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key = next((arm for prefix, arm in labels.items() if line.startswith(prefix)), None)
        if key is not None:
            cleaned = line.replace("\\textbf{", "").replace("\\emph{", "").replace("}", "")
            output[key] = [float(cell.strip().rstrip("\\").strip()) for cell in cleaned.split("&")[1:]]
    if set(output) != set(labels.values()):
        raise ValueError(f"ablation reference: expected {sorted(labels.values())}, got {sorted(output)}")
    return output


def _object_ablation(paths: Mapping[str, Path], reference_root: Path) -> dict[str, Any]:
    records = load_records(paths["router_records"])
    text = load_json(paths["ablation_text"])["table"]
    submitted = _reference_ablation(reference_root / "tab_ablation_joint.tex")
    arms = ("cosine", "variance_fixedk", "zoomaware", "direct_pinball",
            "zoomeye_b00", "sizeaware", "oracle")
    rows = []
    for arm in arms:
        obj = _summary(records, arm, 10.0)
        txt = text[arm]["10.0"]
        rows.append({"arm": arm, "object": obj, "submitted_display": submitted[arm],
                     "text": {"R@50": txt["R@50"], "R@100": submitted[arm][4],
                              "MRR": txt["MRR"]}})
    return {"schema_version": 1, "rows": rows}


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
    size = load_json(paths["strata_camera_size"])
    depth = load_json(paths["strata_camera_depth"])
    return {"schema_version": 1, "by_size": size["by_size"],
            "by_depth": depth["by_depth"], "leaf": depth["leaf"]}


def _mechanism_rows(paths: Mapping[str, Path], profile: str) -> dict[str, Any]:
    beam = load_json(paths["mechanism_beam"])["table"]["tdm"]
    root = paths["mechanisms_submitted"]
    rows = {f"beam_{width}": beam[str(width)] for width in (16, 64, 128, 512)}
    for name, filename in (("greedy", "greedy_path.json"), ("attention", "attention_sampling.json"),
                           ("levelsync", "levelsync_fixed_w512.json"),
                           ("zoomsearch", "zoomsearch_transplant.json")):
        source_root = paths["mechanisms"] if name == "levelsync" else root
        data = load_json(source_root / filename)
        arm = next(key for key in data["table"] if key != "sizeaware")
        rows[name] = {"method": data["table"][arm], "reference": data["table"]["sizeaware"],
                      "enc_pct": data["cost_accounting"]["avg_encode_pct"][arm]}
    if profile == "camera_ready":
        exact = load_json(paths["mechanism_exact_cap"])
        if exact.get("reference_cap") != "exact":
            raise ValueError(
                f"mechanism_exact_cap.reference_cap: expected exact, got {exact.get('reference_cap')}"
            )
        for name in ("greedy", "attention", "levelsync", "zoomsearch"):
            if name not in exact.get("rows", {}):
                raise ValueError(f"mechanism_exact_cap.rows: expected {name}, got missing")
            rows[name]["reference"] = exact["rows"][name]
    return {"schema_version": 1, "profile": profile, "rows": rows}


def _main_full(paths: Mapping[str, Path], config: ReportConfig) -> dict[str, Any]:
    basis = config.costs
    n_nodes = 20608
    latency_forwards = n_nodes * basis.cascade_latency_ratio + basis.cascade_shortlist
    flop_forwards = n_nodes * basis.cascade_flops_ratio + basis.cascade_shortlist
    router_records = load_records(paths["router_records"])
    record_metrics = {
        arm: {str(budget): _summary(router_records, arm, budget) for budget in POLICY_BUDGETS}
        for arm in ("cosine", "zoomeye_b00", "sizeaware", "oracle")
    }
    late_mrr = {str(budget): _record_mrr(paths["rerank_maxsim_records"], "sizeaware", budget)
                for budget in POLICY_BUDGETS}
    return {
        "schema_version": 1, "router": load_json(paths["router_summary"])["table"],
        "budget": load_json(paths["budget_summary"])["table"],
        "adaptive": load_json(paths["adaptive_summary"])["table"],
        "adaptive_oracle": load_json(paths["adaptive_oracle"])["val_selected"],
        "rerank": load_json(paths["rerank_canonical"])["table"],
        "record_metrics": record_metrics, "late_mrr": late_mrr,
        "adaptive_mrr": _record_mrr(paths["adaptive_records"], "sizeaware"),
        "adaptive_oracle_mrr": _record_mrr(paths["adaptive_oracle_records"], "oracle"),
        "tdm_mrr": _record_mrr(paths["tdm_records"], "tdm", 10.0),
        "tdm": load_json(paths["tdm_verification"])["full_precision_cells"]["fixed"],
        "controls": {name: load_json(paths["main_controls"] / filename) for name, filename in
                     (("uniform", "subsample_cv.json"), ("coarse", "coarse_level_cv.json"),
                      ("cascade", "cascade_cv.json"))},
        "costs": {"forward_ms_per_tile": basis.forward_ms_per_tile,
                  "gflops_per_tile": basis.gflops_per_tile,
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
    fields = {
        "mechanism_summary": (("table",),),
        "head_decomposition": (("delta_sizeaware_minus_c_n",),),
        "n_counterfactual": (("delta_vs_true_n",),),
        "direct_l2_control": (("fit",),),
        "bound_admissibility": (("arms",),),
        "adaptive_stopk": (("selection",),),
        "closure": (("status",), ("verdict",), ("metrics",), ("exact_rank_comparison",), ("tie_rate",)),
        "sampled_target": (("primary",),),
        "overlap": (("population",), ("headline_metrics",), ("verdict",)),
        "adapter_pool": (("metadata",), ("_systems_measurements_heldout_pool",)),
        "embargo_comparison": (("bootstrap",), ("rows",)),
        "seed_variance": (("summary",),),
        "training_recipe": (("config",),),
        "latency": (("latency_summary_seconds",),),
        "ann": (("amortized_seconds_convention",),),
    }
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
    references = Path(config.output) / config.reference_tables
    pointer = nine_cell_summary(paths["rl_pointer"])
    strata = stratified_rows(paths)
    payloads = {
        "m_f3_pareto": {"budget": load_json(paths["budget_summary"]), "adaptive": load_json(paths["adaptive_summary"]), "pointer": pointer["table"]},
        "m_f5_rerank": {"fixed": load_json(paths["rerank_canonical"]), "adaptive": load_json(paths["adaptive_maxsim"]), "exhaustive": load_json(paths["exhaustive_maxsim"])},
        "m_t1_ablation": _object_ablation(paths, references), "m_t2_rerank": {"fixed": load_json(paths["rerank_canonical"]), "adaptive": load_json(paths["adaptive_maxsim"]), "exhaustive": load_json(paths["exhaustive_maxsim"])},
        "m_t3_size_strata": size_policy_table(paths, pointer), "s_f3_order_stats": _blom_rows(paths),
        "s_t1_text_grid": _text_grid(paths, config.profile),
        "rlp_text": text_pointer_summary(paths["text_results"] / "rlp_cells"),
        "s_t2_text_encoders": {"schema_version": 1, "rows": encoder_text_rows(paths["text_results"])},
        "s_t3_image_encoders": _image_encoder_rows(paths),
        "s_t4_strata": {"schema_version": 1, "submitted": _submitted_strata(paths),
                        "camera_ready": strata},
        "s_t5_main_full": _main_full(paths, config), "s_t6_blom": _blom_rows(paths),
        "s_t7_zoomeye": zoomeye_rows(paths["zoomeye"]), "s_t8_policies": policy_rows(paths, pointer),
        "s_t9_mechanisms": _mechanism_rows(paths, config.profile), "s_t10_synthetic_depth": load_json(paths["synthetic_depth"]),
        "prose_controls": _prose_controls(paths),
    }
    roots = {"data": config.paths.data_root, "results": config.paths.results_root,
             "repo": Path(__file__).parents[3]}
    return {name: atomic_write(output / f"{name}.json", portable_payload(value, roots),
                               kind="json", mode=mode)
            for name, value in payloads.items()}


__all__ = ["build_inputs", "load_json", "load_records", "nine_cell_summary",
           "policy_rows", "size_policy_table", "source_paths", "stratified_rows", "zoomeye_rows"]
