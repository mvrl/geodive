"""Run the registered tree-deep model comparison preset."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from geodive.bounds.bundle import HeadBundle, read_head_bundle
from geodive.bounds.fit import FitOptions
from geodive.comparisons.spec import ComparisonSpec, ComparisonOutput
from geodive.descent import DescentData, RunnerOptions, load_descent_data, run_descent


@dataclass(frozen=True)
class TDMRequest:
    """Hold the cache, optional fitted bundle, and fixed protocol."""

    data: DescentData
    bundle: HeadBundle | None
    parameters: Mapping[str, Any]
    device: str


def prepare(config: Any) -> TDMRequest:
    """Load TDM inputs and an optional head bundle matched to the cache."""
    parameters = config.parameters
    data = load_descent_data(parameters["cache"])
    source = str(parameters["head_bundle"])
    bundle = None
    if source:
        bundle = read_head_bundle(
            source, expected_nodes=len(data.tree.nodes), expected_queries=len(data.arrays["query_emb"])
        )
        if bundle.cache_identity.get("identity") != data.identity:
            raise ValueError(
                f"head_bundle.cache_identity: expected {data.identity}, got {bundle.cache_identity.get('identity')}"
            )
    return TDMRequest(data, bundle, parameters, config.device)


def _options(request: TDMRequest) -> RunnerOptions:
    parameters = request.parameters
    fit = FitOptions(
        epochs=int(parameters["epochs"]),
        learning_rate=float(parameters["learning_rate"]),
        batch_pairs=int(parameters["batch_pairs"]),
        max_descendants=int(parameters["max_descendants"]),
    )
    return RunnerOptions(
        mode="fixed",
        policies=("tdm",),
        seeds=tuple(parameters["seeds"]),
        k=int(parameters["k"]),
        val_frac=float(parameters["val_frac"]),
        strict_nodes=True,
        budget_pcts=tuple(parameters["budget_pcts"]),
        k_values=tuple(parameters["k_values"]),
        n_boot=int(parameters["n_boot"]),
        baseline_policy="tdm",
        record_visits=True,
        device=request.device,
        fit=fit,
        query_limit=parameters["query_limit"],
        bootstrap_seed=int(parameters["bootstrap_seed"]),
    )


def evaluate(request: TDMRequest) -> ComparisonOutput:
    """Fit or restore TDM and evaluate exact-cap best-first descent."""
    result = run_descent(request.data, _options(request), head_bundle=request.bundle)
    summary = {
        "schema_version": 1,
        "method": "compare",
        "preset": "tdm.paper",
        "dataset": str(request.data.metadata.get("dataset", "")),
        "metrics": {"table": result.table, "paired": result.paired},
        "fit": result.fit,
        "details": {
            "negative_sampling": "level",
            "negatives_per_positive": 4,
            "heap_penalty": 0.0,
            "loaded_heads": request.bundle is not None,
        },
        "status": "ok",
    }
    head_payload = {
        "records": result.heads,
        "cache_identity": {
            "identity": request.data.identity,
            "n_nodes": len(request.data.tree.nodes),
            "n_queries": len(request.data.arrays["query_emb"]),
        },
    }
    artifacts = {} if not result.heads else {"heads": ("head_records", head_payload)}
    return ComparisonOutput(result.records, summary, artifacts)


PRESETS = (ComparisonSpec("tdm.paper", "fit_seed", "exact_cap", prepare, evaluate),)


__all__ = ["PRESETS"]
