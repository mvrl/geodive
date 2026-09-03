"""Dispatch the descent stage."""

from __future__ import annotations

import argparse
from pathlib import Path

from geodive.bounds.bundle import read_head_bundle, write_head_bundle
from geodive.bounds.fit import FitOptions
from geodive.config import DescentConfig
from geodive.descent import RunnerOptions, load_descent_data, resolve_tau_grid, run_descent
from geodive.io import artifact_sibling, atomic_write
from geodive.metrics import retrieval_summary_schema
from geodive.records import write_canonical_records
from geodive.stages import validate_or_raise


def _runner_options(config: DescentConfig) -> RunnerOptions:
    fit = FitOptions(
        epochs=config.fit.epochs,
        learning_rate=config.fit.learning_rate,
        batch_pairs=config.fit.batch_pairs,
        max_descendants=config.fit.max_descendants,
        quantile=config.fit.quantile,
    )
    return RunnerOptions(
        mode=config.mode, arms=config.arms, seeds=config.folds.seeds, k=config.folds.k,
        val_frac=config.folds.val_frac, strict_nodes=config.folds.strict_nodes,
        budget_pcts=config.budget_pcts, tau_grid=config.tau_grid,
        tau_source=config.tau_source, stop_k=config.stop_k,
        target_reach=config.target_reach, cap_frac=config.cap_frac,
        k_values=config.k_values, n_boot=config.n_boot, baseline_arm=config.baseline_arm,
        record_visits=config.record_mode == "visited_csr", device=config.run.device, fit=fit,
        fit_seed_mode=config.fit.seed_mode,
    )


def _summary(config: DescentConfig, result, records_path: Path, heads_path: Path | None) -> dict:
    artifacts = {} if heads_path is None else {"heads": str(heads_path)}
    tau_grid = resolve_tau_grid(config.tau_grid, config.tau_source) if config.mode == "adaptive" else ()
    return {
        "schema_version": 1,
        "run_id": config.run.id,
        "method": "descent",
        "dataset": config.preset.split(".", 1)[0],
        "split": "site_kfold",
        "config": {
            "preset": config.preset, "mode": config.mode, "arms": list(config.arms),
            "seeds": list(config.folds.seeds), "k": config.folds.k,
            "val_frac": config.folds.val_frac, "tau_source": config.tau_source,
            "fit_seed_mode": config.fit.seed_mode,
        },
        "metrics": {
            "table": result.table, "paired": result.paired,
            "selection": list(result.selection), "fit": result.fit,
        },
        "metric_schema": retrieval_summary_schema(),
        "records": str(records_path),
        "artifacts": artifacts,
        "tau_grid": list(tau_grid),
        "status": "ok",
    }


def execute(config: DescentConfig, mode: str) -> None:
    """Run descent and atomically write its records, heads, and summary."""
    data = load_descent_data(config.cache)
    bundle = None
    if config.head_bundle:
        bundle = read_head_bundle(
            config.head_bundle,
            expected_nodes=len(data.tree.nodes),
            expected_queries=len(data.arrays["query_emb"]),
        )
    result = run_descent(data, _runner_options(config), head_bundle=bundle)
    output = Path(config.output)
    records_path = artifact_sibling(output, ".records.npz")
    write_canonical_records(records_path, result.records, mode=mode)
    heads_path = None
    if result.heads:
        heads_path = artifact_sibling(output, ".heads.pt")
        write_head_bundle(
            heads_path, result.heads,
            cache_identity={
                "identity": data.identity, "n_nodes": len(data.tree.nodes),
                "n_queries": len(data.arrays["query_emb"]),
            },
            config_identity={
                "preset": config.preset, "mode": config.mode,
                "fit_seed_mode": config.fit.seed_mode,
            },
            mode=mode,
        )
    atomic_write(output, _summary(config, result, records_path, heads_path), kind="json", mode=mode)


def run(args: argparse.Namespace) -> int:
    """Validate configuration and execute descent."""
    return validate_or_raise("descent", args, execute)
