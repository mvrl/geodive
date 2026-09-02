"""Fit every maintained head through one deterministic optimization loop."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from geodive.bounds.heads import (
    M1cModule,
    RungModule,
    SizeAwareBound,
    SizeZoomBound,
    TDMHead,
)
from geodive.bounds.registry import HeadSpec, get_head_spec
from geodive.bounds.targets import _padded_members, sampled_subtree_max_targets
from geodive.rng import seed_fit
from geodive.tree import PyramidTree


@dataclass(frozen=True)
class FitOptions:
    """Configure sampling, optimization, and objective overrides."""

    epochs: int = 400
    learning_rate: float = 1e-3
    batch_pairs: int = 2048
    n_neg: int | None = None
    max_descendants: int = 24
    loss_kind: str | None = None
    quantile: float | None = None
    margin: float | None = None
    lambda_tight: float | None = None
    beta: float | None = None
    neg_mode: str | None = None
    lambda_heap: float = 0.0
    n_heap: int = 512
    seed_override: int | None = None


@dataclass
class _SubtreeData:
    nodes: torch.Tensor
    queries: torch.Tensor
    internal: np.ndarray
    members: torch.Tensor
    pos_query: torch.Tensor
    pos_row: torch.Tensor
    subtree_size: torch.Tensor
    zoom: torch.Tensor
    extra: np.ndarray | None


@dataclass
class _TDMData:
    nodes: torch.Tensor
    queries: torch.Tensor
    pos_query: np.ndarray
    pos_node: np.ndarray
    pos_key: np.ndarray
    depth: np.ndarray
    by_depth: np.ndarray
    by_depth_count: np.ndarray
    train_nodes: np.ndarray
    internal_nodes: np.ndarray
    child_pad: np.ndarray


def _reset_parameter_children(module: nn.Module) -> None:
    resettable = [
        child for child in module.modules()
        if child is not module and callable(getattr(child, "reset_parameters", None))
    ]
    if not resettable:
        raise TypeError(
            f"module: expected resettable parameter children, got {type(module).__name__}"
        )
    for child in resettable:
        child.reset_parameters()


def _loss_hparams(spec: HeadSpec, options: FitOptions, loss_name: str) -> dict[str, Any]:
    defaults = {
        "pinball": {"quantile": 0.99},
        "l2": {},
        "trapezoid": {"quantile": 0.9, "margin": 0.05, "lambda_tight": 0.5},
        "beta_nll": {"beta": 0.5},
        "bce": {"neg_mode": "level"},
    }
    if loss_name not in defaults:
        raise ValueError(f"loss_kind: expected registered loss, got {loss_name!r}")
    values = dict(defaults[loss_name])
    if loss_name == spec.default_loss.name:
        values.update(spec.default_loss.hparams)
    for field in ("quantile", "margin", "lambda_tight", "beta", "neg_mode"):
        value = getattr(options, field)
        if value is not None:
            values[field] = value
    return values


def _selected_loss(spec: HeadSpec, options: FitOptions) -> tuple[str, dict[str, Any]]:
    name = options.loss_kind or spec.default_loss.name
    return name, _loss_hparams(spec, options, name)


def _validate_head_loss(module: nn.Module, loss_name: str) -> None:
    if isinstance(module, TDMHead):
        allowed = {"bce"}
    elif isinstance(module, RungModule):
        allowed = {"beta_nll"}
    else:
        allowed = {"pinball", "l2", "trapezoid"}
    if loss_name not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"loss_kind: expected one of {choices}, got {loss_name!r}")


def _seeded_head(
    spec: HeadSpec, dim: int, base_seed: int, fold: int,
    head_hparams: Mapping[str, Any], options: FitOptions,
) -> tuple[int, nn.Module, str, dict[str, Any]]:
    seed = (
        seed_fit(base_seed, fold, spec.seed_label)
        if options.seed_override is None else int(options.seed_override)
    )
    if options.seed_override is not None:
        torch.manual_seed(seed)
    module = spec.create(dim, **dict(head_hparams))
    torch.manual_seed(seed)
    if spec.seed_owned_reset:
        _reset_parameter_children(module)
    loss_name, loss_hparams = _selected_loss(spec, options)
    _validate_head_loss(module, loss_name)
    return seed, module, loss_name, loss_hparams


def _validate_options(options: FitOptions) -> None:
    if options.epochs < 0:
        raise ValueError(f"epochs: expected non-negative integer, got {options.epochs}")
    if options.learning_rate <= 0:
        raise ValueError(
            f"learning_rate: expected positive value, got {options.learning_rate}"
        )
    if options.batch_pairs <= 0:
        raise ValueError(
            f"batch_pairs: expected positive integer, got {options.batch_pairs}"
        )
    if options.n_neg is not None and options.n_neg <= 0:
        raise ValueError(f"n_neg: expected positive integer, got {options.n_neg}")


def _tensor(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(values, dtype=np.float32), device=device)


def _positive_rows(
    rows: Mapping[str, np.ndarray],
    train_mask: np.ndarray,
    node_to_row: Mapping[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    ancestors = np.asarray(rows["anc_idx"], dtype=np.int64)
    queries = np.asarray(rows["query_idx"], dtype=np.int64)
    keep = np.asarray(
        [train_mask[node] and int(node) in node_to_row for node in ancestors],
        dtype=np.bool_,
    )
    positive_rows = np.asarray(
        [node_to_row[int(node)] for node in ancestors[keep]], dtype=np.int64
    )
    if not len(positive_rows):
        raise ValueError("rows: expected positive internal training ancestors, got empty")
    return queries[keep], positive_rows


def _prepare_subtree_data(
    node_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    rows: Mapping[str, np.ndarray],
    train_node_mask: np.ndarray,
    member_rows: Sequence[Sequence[int]],
    node_zoom: np.ndarray | None,
    extra: np.ndarray | None,
    options: FitOptions,
    rng: np.random.Generator,
    device: torch.device,
) -> _SubtreeData:
    nodes, queries = _tensor(node_embeddings, device), _tensor(query_embeddings, device)
    train_mask = np.asarray(train_node_mask, dtype=np.bool_)
    internal, padded, node_to_row = _padded_members(
        member_rows, train_mask, options.max_descendants, rng
    )
    if not len(internal):
        raise ValueError("train_node_mask: expected internal training nodes, got empty")
    positive_query, positive_row = _positive_rows(rows, train_mask, node_to_row)
    sizes = torch.as_tensor(
        np.asarray([len(member_rows[node]) for node in internal], dtype=np.float32),
        device=device,
    )
    zoom_values = (
        np.zeros(len(node_embeddings), dtype=np.float32)
        if node_zoom is None else np.asarray(node_zoom, dtype=np.float32)
    )
    return _SubtreeData(
        nodes=nodes,
        queries=queries,
        internal=internal,
        members=torch.as_tensor(padded, device=device),
        pos_query=torch.as_tensor(positive_query, device=device),
        pos_row=torch.as_tensor(positive_row, device=device),
        subtree_size=sizes,
        zoom=torch.as_tensor(zoom_values, device=device)[
            torch.as_tensor(internal, device=device)
        ],
        extra=extra,
    )


def _tdm_arrays(
    tree: PyramidTree, train_node_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    view = tree.index_view()
    train_nodes = np.flatnonzero(train_node_mask).astype(np.int64)
    if not len(train_nodes):
        raise ValueError("train_node_mask: expected training nodes, got empty")
    depth = np.asarray(view.depth, dtype=np.int64)
    groups = [train_nodes[depth[train_nodes] == level] for level in range(int(depth.max()) + 1)]
    counts = np.asarray([max(len(group), 1) for group in groups], dtype=np.int64)
    by_depth = np.full((len(groups), int(counts.max())), int(train_nodes[0]), dtype=np.int64)
    for level, group in enumerate(groups):
        if len(group):
            by_depth[level, : len(group)] = group
    width = max(1, max(len(children) for children in view.children))
    child_pad = np.empty((len(tree.nodes), width), dtype=np.int64)
    for index, children in enumerate(view.children):
        values = list(children) if len(children) else [index]
        child_pad[index] = np.asarray((values * width)[:width], dtype=np.int64)
    internal = np.asarray(
        [node for node in train_nodes if len(view.children[int(node)])], dtype=np.int64
    )
    return depth, by_depth, counts, child_pad, internal


def _prepare_tdm_data(
    node_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    rows: Mapping[str, np.ndarray],
    train_node_mask: np.ndarray,
    tree: PyramidTree,
    device: torch.device,
) -> _TDMData:
    ancestors = np.asarray(rows["anc_idx"], dtype=np.int64)
    queries = np.asarray(rows["query_idx"], dtype=np.int64)
    train_mask = np.asarray(train_node_mask, dtype=np.bool_)
    keep = train_mask[ancestors]
    pos_query, pos_node = queries[keep], ancestors[keep]
    if not len(pos_query):
        raise ValueError("rows: expected TDM positive pairs, got empty")
    depth, by_depth, counts, child_pad, internal = _tdm_arrays(tree, train_mask)
    count = len(node_embeddings)
    return _TDMData(
        nodes=_tensor(node_embeddings, device),
        queries=_tensor(query_embeddings, device),
        pos_query=pos_query,
        pos_node=pos_node,
        pos_key=np.sort(queries * count + ancestors),
        depth=depth,
        by_depth=by_depth,
        by_depth_count=counts,
        train_nodes=np.flatnonzero(train_mask).astype(np.int64),
        internal_nodes=internal,
        child_pad=child_pad,
    )


def _subtree_batch(
    data: _SubtreeData, module: nn.Module, rng: np.random.Generator,
    options: FitOptions,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    size = min(options.batch_pairs, data.pos_query.numel())
    if isinstance(module, RungModule):
        selected = rng.integers(0, data.pos_query.numel(), size=size)
        query_pos = data.pos_query.cpu().numpy()[selected]
        row_pos = data.pos_row.cpu().numpy()[selected]
        row_neg = rng.integers(0, len(data.internal), size=size * int(options.n_neg or 2))
        query_index = np.concatenate([query_pos, np.tile(query_pos, int(options.n_neg or 2))])
        row_index = np.concatenate([row_pos, row_neg])
        return (
            torch.as_tensor(query_index, device=data.nodes.device),
            torch.as_tensor(row_index, device=data.nodes.device),
            torch.as_tensor(data.internal[row_index], device=data.nodes.device),
        )
    selected = torch.as_tensor(
        rng.integers(0, data.pos_query.numel(), size=size), device=data.nodes.device
    )
    query_pos, row_pos = data.pos_query[selected], data.pos_row[selected]
    row_neg = torch.as_tensor(
        rng.integers(0, len(data.internal), size=size * int(options.n_neg or 2)),
        device=data.nodes.device,
    )
    query_index = torch.cat([query_pos, query_pos.repeat(int(options.n_neg or 2))])
    row_index = torch.cat([row_pos, row_neg])
    node_index = torch.as_tensor(
        data.internal[row_index.cpu().numpy()], device=data.nodes.device
    )
    return query_index, row_index, node_index


def _regression_loss(
    name: str, target: torch.Tensor, bound: torch.Tensor, hparams: Mapping[str, Any]
) -> torch.Tensor:
    if name == "pinball":
        residual = target - bound
        quantile = float(hparams["quantile"])
        return (quantile * torch.relu(residual) + (1 - quantile) * torch.relu(-residual)).mean()
    if name == "l2":
        return ((target - bound) ** 2).mean()
    if name == "trapezoid":
        validity = torch.nn.functional.softplus(target - bound)
        tightness = torch.relu(bound - target - float(hparams["margin"]))
        return (validity + float(hparams["lambda_tight"]) * tightness).mean()
    raise ValueError(f"loss: expected pinball, l2, or trapezoid, got {name!r}")


def _subtree_step(
    data: _SubtreeData, module: nn.Module, rng: np.random.Generator,
    options: FitOptions, loss_name: str, loss_hparams: Mapping[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    query_index, row_index, node_index = _subtree_batch(data, module, rng, options)
    query, node = data.queries[query_index], data.nodes[node_index]
    target = sampled_subtree_max_targets(data.nodes, query, data.members, row_index)
    if isinstance(module, RungModule):
        extra = None
        if module.n_extra:
            values = np.asarray(data.extra)[query_index.cpu().numpy(), node_index.cpu().numpy()]
            extra = torch.as_tensor(np.asarray(values, np.float32), device=data.nodes.device)
        location, scale, _ = module(query, node, extra)
        residual = target - location
        nll = 0.5 * (residual / scale) ** 2 + torch.log(scale)
        loss = ((scale.detach() ** float(loss_hparams["beta"])) * nll).mean()
        metrics = {
            "loss": float(loss.item()), "rmse": float(residual.pow(2).mean().sqrt().item()),
            "mean_sigma": float(scale.mean().item()), "std_sigma": float(scale.std().item()),
            "cover_k1": float((location + scale >= target).float().mean().item()),
            "cover_k0": float((location >= target).float().mean().item()),
        }
        return loss, metrics
    if isinstance(module, (SizeAwareBound, SizeZoomBound)):
        bound = module.sim_upper(
            query, node, data.subtree_size[row_index], data.zoom[row_index]
        )
    else:
        bound = module.sim_upper(query, node)
    loss = _regression_loss(loss_name, target, bound, loss_hparams)
    metrics = {"loss": float(loss.item()), "valid_pct": float((bound >= target).float().mean())}
    if isinstance(module, (SizeAwareBound, SizeZoomBound)):
        metrics["bound_mae"] = float((bound - target).abs().mean().item())
    else:
        metrics["mean_target_gap"] = float((target - (query * node).sum(-1)).mean().item())
    return loss, metrics


def _tdm_step(
    data: _TDMData, module: TDMHead, rng: np.random.Generator,
    options: FitOptions, loss_hparams: Mapping[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    size = min(options.batch_pairs, len(data.pos_query))
    selected = rng.integers(0, len(data.pos_query), size=size)
    query_pos, node_pos = data.pos_query[selected], data.pos_node[selected]
    n_neg = int(options.n_neg or 4)
    if loss_hparams.get("neg_mode", "level") == "level":
        depth = data.depth[node_pos]
        choice = (rng.random((len(selected), n_neg)) * data.by_depth_count[depth][:, None]).astype(np.int64)
        node_neg = data.by_depth[depth[:, None], choice]
    else:
        node_neg = data.train_nodes[
            rng.integers(0, len(data.train_nodes), size=(len(selected), n_neg))
        ]
    query_neg = np.repeat(query_pos[:, None], n_neg, axis=1)
    negative_label = np.isin(
        query_neg.ravel() * len(data.nodes) + node_neg.ravel(), data.pos_key
    ).astype(np.float32)
    query_index = np.concatenate([query_pos, query_neg.ravel()])
    node_index = np.concatenate([node_pos, node_neg.ravel()])
    target = torch.as_tensor(
        np.concatenate([np.ones(len(node_pos), np.float32), negative_label]),
        device=data.nodes.device,
    )
    index_device = data.nodes.device
    query_tensor = torch.as_tensor(query_index, device=index_device)
    node_tensor = torch.as_tensor(node_index, device=index_device)
    score = module.logit(data.queries[query_tensor], data.nodes[node_tensor])
    loss = nn.functional.binary_cross_entropy_with_logits(score, target)
    heap_value = 0.0
    if options.lambda_heap > 0 and len(data.internal_nodes):
        parent = data.internal_nodes[rng.integers(0, len(data.internal_nodes), size=options.n_heap)]
        heap_query = data.pos_query[rng.integers(0, len(data.pos_query), size=options.n_heap)]
        query = data.queries[torch.as_tensor(heap_query, device=index_device)]
        parent_score = module.logit(
            query, data.nodes[torch.as_tensor(parent, device=index_device)]
        )
        children = torch.as_tensor(data.child_pad[parent], device=data.nodes.device)
        child_query = query.unsqueeze(1).expand(-1, children.shape[1], -1).reshape(-1, query.shape[1])
        child_score = module.logit(child_query, data.nodes[children.reshape(-1)]).view(children.shape)
        violation = torch.relu(child_score.max(1).values - parent_score)
        loss = loss + options.lambda_heap * violation.mean()
        heap_value = float(violation.mean().item())
    accuracy = float(((score > 0).float() == target).float().mean().item())
    return loss, {"loss": float(loss.item()), "acc": accuracy, "heap_viol": heap_value}


def fit_head(
    spec: str | HeadSpec,
    node_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    rows: Mapping[str, np.ndarray],
    train_node_mask: np.ndarray,
    member_rows: Sequence[Sequence[int]],
    *,
    base_seed: int,
    fold: int,
    tree: PyramidTree | None = None,
    node_zoom: np.ndarray | None = None,
    extra: np.ndarray | None = None,
    options: FitOptions | None = None,
    device: str = "cpu",
    head_hparams: Mapping[str, Any] | None = None,
) -> tuple[nn.Module, dict[str, float]]:
    """Construct and fit one registered head under its stable seed stream."""
    selected = get_head_spec(spec) if isinstance(spec, str) else spec
    fit_options = options or FitOptions()
    _validate_options(fit_options)
    fit_seed_value, module, loss_name, loss_hparams = _seeded_head(
        selected, node_embeddings.shape[1], base_seed, fold,
        head_hparams or {}, fit_options,
    )
    target_device = torch.device(device)
    rng = np.random.default_rng(fit_seed_value)
    if isinstance(module, TDMHead):
        if tree is None:
            raise ValueError("tree: expected PyramidTree for tdm, got None")
        data = _prepare_tdm_data(
            node_embeddings, query_embeddings, rows, train_node_mask, tree, target_device
        )
    else:
        data = _prepare_subtree_data(
            node_embeddings, query_embeddings, rows, train_node_mask, member_rows,
            node_zoom, extra, fit_options, rng, target_device,
        )
    module = module.to(target_device)
    optimizer = torch.optim.Adam(module.parameters(), lr=fit_options.learning_rate)
    last: dict[str, float] = {}
    for _ in range(fit_options.epochs):
        optimizer.zero_grad()
        if isinstance(module, TDMHead):
            loss, last = _tdm_step(data, module, rng, fit_options, loss_hparams)
        else:
            loss, last = _subtree_step(
                data, module, rng, fit_options, loss_name, loss_hparams
            )
        loss.backward()
        optimizer.step()
    if isinstance(data, _TDMData):
        last["n_pos"] = int(len(data.pos_query))
    else:
        last["n_internal"] = int(len(data.internal))
        if isinstance(module, RungModule):
            last["n_pos_rows"] = int(data.pos_query.numel())
    return module, last


__all__ = ["FitOptions", "fit_head"]
