"""Fit and bundle registered bound heads."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from geodive.bounds.bundle import make_head_record, read_head_bundle, write_head_bundle
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.registry import expand_head_spec
from geodive.cache.store import load_bound_cache
from geodive.config import config_to_dict
from geodive.bounds.config import FitConfig
from geodive.protocol import site_kfold
from geodive.tree import subtree_members

_ROW_FIELDS = ("anc_idx", "gap", "query_idx", "target_score", "dzoom")


def _fit_options(config: FitConfig) -> FitOptions:
    return FitOptions(
        epochs=config.epochs,
        learning_rate=config.optimizer.learning_rate,
        batch_pairs=config.sample_sizes.positives,
        max_descendants=config.sample_sizes.descendants,
        loss_kind=None if config.loss.kind == "default" else config.loss.kind,
        quantile=config.loss.quantile,
    )


def _train_rows(arrays: dict[str, np.ndarray], train_q: np.ndarray) -> dict[str, np.ndarray]:
    selected = np.zeros(len(arrays["query_emb"]), dtype=np.bool_)
    selected[train_q] = True
    keep = selected[np.asarray(arrays["query_idx"], dtype=np.int64)]
    return {field: np.asarray(arrays[field])[keep] for field in _ROW_FIELDS}


def _resume_bundle(
    output: Path,
    config: FitConfig,
    cache_identity: str,
    n_nodes: int,
    n_queries: int,
) -> bool:
    if not output.is_file():
        return False
    bundle = read_head_bundle(
        output,
        expected_nodes=n_nodes,
        expected_queries=n_queries,
    )
    if bundle.cache_identity.get("identity") != cache_identity:
        raise ValueError("cache_identity: expected current cache, got mismatch")
    if dict(bundle.config_identity) != config_to_dict(config):
        raise ValueError("config_identity: expected current fit config, got mismatch")
    expected = {
        (head, int(seed), fold)
        for head in expand_head_spec(config.head_spec)
        for seed in config.folds.seeds
        for fold in range(config.folds.k)
    }
    actual = {(record.arm, record.seed, record.fold) for record in bundle.heads}
    if actual != expected:
        missing, extra = sorted(expected - actual), sorted(actual - expected)
        raise ValueError(f"heads: expected complete configured coverage, got missing {missing} extra {extra}")
    return True


def execute(config: FitConfig, mode: str) -> None:
    output = Path(config.output)
    arrays, metadata, tree, cache_info = load_bound_cache(config.cache)
    if mode == "error" and output.exists():
        raise FileExistsError(f"output: expected absent artifact, got {output}")
    if mode == "resume" and _resume_bundle(
        output,
        config,
        cache_info.identity,
        len(arrays["node_emb"]),
        len(arrays["query_emb"]),
    ):
        return
    members = subtree_members(tree)
    options = _fit_options(config)
    records = []
    for seed in config.folds.seeds:
        folds = site_kfold(
            tree,
            arrays["gt"],
            k=config.folds.k,
            seed=seed,
            val_frac=config.folds.val_frac,
            strict_nodes=config.folds.strict_nodes,
        )
        for fold in folds:
            rows = _train_rows(arrays, fold.split.train_q)
            for head_name in expand_head_spec(config.head_spec):
                module, metrics = fit_head(
                    head_name,
                    arrays["node_emb"],
                    arrays["query_emb"],
                    rows,
                    fold.split.train_node_mask,
                    members,
                    base_seed=seed,
                    fold=fold.index,
                    tree=tree,
                    node_zoom=tree.index_view().zoom,
                    options=options,
                    device=config.device,
                )
                records.append(
                    make_head_record(
                        head_name,
                        seed,
                        fold.index,
                        module,
                        train_q=fold.split.train_q,
                        val_q=fold.split.val_q,
                        test_q=fold.split.test_q,
                        fit_metrics=metrics,
                    )
                )
    write_mode = "replace" if mode == "replace" else "error"
    write_head_bundle(
        output,
        records,
        cache_identity={
            "identity": cache_info.identity,
            "cache_stem": str(config.cache),
            "dataset": metadata.get("dataset"),
            "n_nodes": len(arrays["node_emb"]),
            "n_queries": len(arrays["query_emb"]),
        },
        config_identity=config_to_dict(config),
        mode=write_mode,
    )
