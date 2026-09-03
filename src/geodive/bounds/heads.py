"""Provide registered bound heads and one matrix-scoring contract."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn

SIGMA_FLOOR = 1e-2


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, outputs)
    )


class M1cModule(nn.Module):
    """Predict a positive query-conditional residual over node cosine."""

    def __init__(self, dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.hparams = {"dim": int(dim), "hidden": int(hidden)}
        self.head = _mlp(2 * dim, hidden, 1)
        self.sp = nn.Softplus()

    def sim_upper(self, query: torch.Tensor, node: torch.Tensor) -> torch.Tensor:
        """Return aligned query-node upper scores."""
        cosine = (query * node).sum(-1)
        return cosine + self.sp(self.head(torch.cat([query, node], -1))).squeeze(-1)

    def bound_all(
        self, query: torch.Tensor, nodes: torch.Tensor, precomputed: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return one query's upper score against all nodes."""
        del precomputed
        queries = query.unsqueeze(0).expand(nodes.shape[0], -1)
        return self.sim_upper(queries, nodes)


class SizeAwareBound(nn.Module):
    """Predict a positive residual using one structural node feature."""

    def __init__(self, dim: int, hidden: int = 256, *, feature: str = "logn") -> None:
        super().__init__()
        if feature not in {"logn", "zoom"}:
            raise ValueError(f"feature: expected logn or zoom, got {feature!r}")
        self.feature = feature
        self.hparams = {"dim": int(dim), "hidden": int(hidden), "feature": feature}
        self.head = _mlp(2 * dim + 1, hidden, 1)
        self.sp = nn.Softplus()

    def _extra(self, subtree_size: torch.Tensor, zoom: torch.Tensor) -> torch.Tensor:
        log_size = torch.log(subtree_size.clamp(min=1.0)).unsqueeze(-1)
        scaled_zoom = (zoom.float() / 10.0).unsqueeze(-1)
        if self.feature == "logn":
            return log_size
        if self.feature == "zoom":
            return scaled_zoom
        raise RuntimeError(f"feature: expected logn or zoom, got {self.feature!r}")

    def sim_upper(
        self,
        query: torch.Tensor,
        node: torch.Tensor,
        subtree_size: torch.Tensor,
        zoom: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return aligned query-node upper scores."""
        if zoom is None:
            zoom = torch.zeros_like(subtree_size)
        features = torch.cat([query, node, self._extra(subtree_size, zoom)], -1)
        return (query * node).sum(-1) + self.sp(self.head(features)).squeeze(-1)

    def bound_all(
        self,
        query: torch.Tensor,
        nodes: torch.Tensor,
        subtree_size: torch.Tensor,
        zoom: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one query's upper score against all nodes."""
        queries = query.unsqueeze(0).expand(nodes.shape[0], -1)
        return self.sim_upper(queries, nodes, subtree_size, zoom)


class SizeZoomBound(nn.Module):
    """Predict a positive residual using size and zoom together."""

    def __init__(self, dim: int, hidden: int = 256, *, feature: str = "both") -> None:
        super().__init__()
        if feature != "both":
            raise ValueError(f"feature: expected both, got {feature!r}")
        self.feature = feature
        self.hparams = {"dim": int(dim), "hidden": int(hidden), "feature": feature}
        self.head = _mlp(2 * dim + 2, hidden, 1)
        self.sp = nn.Softplus()

    def _extra(self, subtree_size: torch.Tensor, zoom: torch.Tensor) -> torch.Tensor:
        log_size = torch.log(subtree_size.clamp(min=1.0)).unsqueeze(-1)
        scaled_zoom = (zoom.float() / 10.0).unsqueeze(-1)
        return torch.cat([log_size, scaled_zoom], dim=-1)

    def sim_upper(
        self, query: torch.Tensor, node: torch.Tensor,
        subtree_size: torch.Tensor, zoom: torch.Tensor,
    ) -> torch.Tensor:
        """Return aligned query-node upper scores."""
        features = torch.cat([query, node, self._extra(subtree_size, zoom)], -1)
        return (query * node).sum(-1) + self.sp(self.head(features)).squeeze(-1)

    def bound_all(
        self, query: torch.Tensor, nodes: torch.Tensor,
        subtree_size: torch.Tensor, zoom: torch.Tensor,
    ) -> torch.Tensor:
        """Return one query's upper score against all nodes."""
        queries = query.unsqueeze(0).expand(nodes.shape[0], -1)
        return self.sim_upper(queries, nodes, subtree_size, zoom)


class RungModule(nn.Module):
    """Predict anchored location, positive scale, and containment logit."""

    def __init__(self, dim: int, hidden: int = 256, n_extra: int = 0) -> None:
        super().__init__()
        self.hparams = {
            "dim": int(dim), "hidden": int(hidden), "n_extra": int(n_extra),
        }
        self.dim, self.hidden, self.n_extra = int(dim), int(hidden), int(n_extra)
        self.fc = nn.Linear(2 * self.dim + self.n_extra, self.hidden)
        self.mu_head = nn.Linear(self.hidden, 1)
        self.sig_head = nn.Linear(self.hidden, 1)
        self.cont_head = nn.Linear(self.hidden, 1)
        self.sp = nn.Softplus()

    def features(
        self, query: torch.Tensor, node: torch.Tensor, extra: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return shared rectified features for aligned pairs."""
        parts = [query, node] if extra is None else [query, node, extra]
        return torch.relu(self.fc(torch.cat(parts, -1)))

    def forward(
        self, query: torch.Tensor, node: torch.Tensor, extra: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return location, scale, and containment logit for aligned pairs."""
        hidden = self.features(query, node, extra)
        location = (query * node).sum(-1) + self.sp(self.mu_head(hidden)).squeeze(-1)
        scale = self.sp(self.sig_head(hidden)).squeeze(-1) + SIGMA_FLOOR
        return location, scale, self.cont_head(hidden).squeeze(-1)


class TDMHead(M1cModule):
    """Score query-node containment as an unconstrained binary logit."""

    def logit(self, query: torch.Tensor, node: torch.Tensor) -> torch.Tensor:
        """Return logits for aligned query-node pairs."""
        return self.head(torch.cat([query, node], -1)).squeeze(-1)

    def logit_all(self, query: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """Return one query's logits against all nodes."""
        queries = query.unsqueeze(0).expand(nodes.shape[0], -1)
        return self.logit(queries, nodes)


def _as_float_tensor(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(values, dtype=np.float32), device=device)


def _structural_extra(
    module: SizeAwareBound | SizeZoomBound,
    subtree_size: torch.Tensor,
    zoom: torch.Tensor,
) -> torch.Tensor:
    return module._extra(subtree_size, zoom)


@torch.no_grad()
def _linear_hidden_rows(
    layer: nn.Linear,
    queries: torch.Tensor,
    nodes: torch.Tensor,
    extra: torch.Tensor | None = None,
):
    dim = nodes.shape[1]
    query_weight = layer.weight[:, :dim]
    node_weight = layer.weight[:, dim : 2 * dim]
    extra_weight = layer.weight[:, 2 * dim :]
    node_term = nodes @ node_weight.T + layer.bias
    for index, query in enumerate(queries):
        hidden = node_term + query_weight @ query
        if extra is not None:
            values = extra[index] if extra.ndim == 3 else extra
            hidden = hidden + values @ extra_weight.T
        yield index, query, torch.relu(hidden)


@torch.no_grad()
def _optimized_scalar_priority(
    module: M1cModule | SizeAwareBound | SizeZoomBound,
    queries: torch.Tensor,
    nodes: torch.Tensor,
    cosine: torch.Tensor,
    extra: torch.Tensor | None,
) -> torch.Tensor:
    output = torch.empty_like(cosine)
    for index, _, hidden in _linear_hidden_rows(module.head[0], queries, nodes, extra):
        value = module.head[2](hidden).squeeze(-1)
        output[index] = value if isinstance(module, TDMHead) else cosine[index] + module.sp(value)
    return output


@torch.no_grad()
def _optimized_rung_outputs(
    module: RungModule,
    queries: torch.Tensor,
    nodes: torch.Tensor,
    cosine: torch.Tensor,
    extra: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    location, scale, logit = (torch.empty_like(cosine) for _ in range(3))
    for index, _, hidden in _linear_hidden_rows(module.fc, queries, nodes, extra):
        location[index] = cosine[index] + module.sp(module.mu_head(hidden)).squeeze(-1)
        scale[index] = module.sp(module.sig_head(hidden)).squeeze(-1) + SIGMA_FLOOR
        logit[index] = module.cont_head(hidden).squeeze(-1)
    return location, scale, logit


class HeadScorer:
    """Produce priority and cosine matrices for every registered head."""

    def __init__(
        self,
        module: nn.Module,
        node_embeddings: np.ndarray,
        *,
        subtree_size: np.ndarray | None = None,
        node_zoom: np.ndarray | None = None,
        device: str = "cpu",
        optimized: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.module = module.eval().to(self.device)
        self.nodes = _as_float_tensor(node_embeddings, self.device)
        count = len(self.nodes)
        sizes = np.ones(count, dtype=np.float32) if subtree_size is None else subtree_size
        zoom = np.zeros(count, dtype=np.float32) if node_zoom is None else node_zoom
        self.subtree_size = _as_float_tensor(sizes, self.device)
        self.node_zoom = _as_float_tensor(zoom, self.device)
        self.optimized = bool(optimized)

    @torch.no_grad()
    def matrices(
        self,
        query_embeddings: np.ndarray,
        *,
        variance_scale: float = 1.0,
        extra: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return float32 priority and cosine matrices."""
        queries = _as_float_tensor(query_embeddings, self.device)
        cosine = queries @ self.nodes.T
        extra_tensor = None if extra is None else _as_float_tensor(extra, self.device)
        if self.optimized:
            priority = self._optimized(queries, cosine, extra_tensor, variance_scale)
        else:
            priority = self._plain(queries, cosine, extra_tensor, variance_scale)
        return priority.cpu().numpy(), cosine.cpu().numpy()

    def _optimized(
        self, queries: torch.Tensor, cosine: torch.Tensor,
        extra: torch.Tensor | None, variance_scale: float,
    ) -> torch.Tensor:
        if isinstance(self.module, RungModule):
            location, scale, _ = _optimized_rung_outputs(
                self.module, queries, self.nodes, cosine, extra
            )
            return location + float(variance_scale) * scale
        structural = extra
        if isinstance(self.module, (SizeAwareBound, SizeZoomBound)):
            structural = _structural_extra(
                self.module, self.subtree_size, self.node_zoom
            )
        if isinstance(self.module, (M1cModule, SizeAwareBound, SizeZoomBound)):
            return _optimized_scalar_priority(
                self.module, queries, self.nodes, cosine, structural
            )
        raise TypeError(f"module: expected registered head, got {type(self.module).__name__}")

    def _plain(
        self, queries: torch.Tensor, cosine: torch.Tensor,
        extra: torch.Tensor | None, variance_scale: float,
    ) -> torch.Tensor:
        output = torch.empty_like(cosine)
        for index, query in enumerate(queries):
            aligned = query.unsqueeze(0).expand(len(self.nodes), -1)
            if isinstance(self.module, RungModule):
                row_extra = None if extra is None else extra[index]
                location, scale, _ = self.module(aligned, self.nodes, row_extra)
                output[index] = location + float(variance_scale) * scale
            elif isinstance(self.module, (SizeAwareBound, SizeZoomBound)):
                output[index] = self.module.bound_all(
                    query, self.nodes, self.subtree_size, self.node_zoom
                )
            elif isinstance(self.module, TDMHead):
                output[index] = self.module.logit_all(query, self.nodes)
            elif isinstance(self.module, M1cModule):
                output[index] = self.module.bound_all(query, self.nodes)
            else:
                raise TypeError(
                    f"module: expected registered head, got {type(self.module).__name__}"
                )
        return output


@torch.no_grad()
def rung_matrices(
    module: RungModule,
    node_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    query_indices: Sequence[int],
    extra: np.ndarray | None = None,
    *,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return optimized location, scale, and logit matrices."""
    target = torch.device(device)
    head = module.eval().to(target)
    nodes = _as_float_tensor(node_embeddings, target)
    queries = _as_float_tensor(np.asarray(query_embeddings)[list(query_indices)], target)
    cosine = queries @ nodes.T
    values = None if extra is None else _as_float_tensor(np.asarray(extra)[list(query_indices)], target)
    outputs = _optimized_rung_outputs(head, queries, nodes, cosine, values)
    return tuple(value.cpu().numpy() for value in outputs)


@torch.no_grad()
def logit_matrix(
    head: TDMHead,
    query_embeddings: np.ndarray,
    query_indices: Sequence[int],
    node_embeddings: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """Return TDM logits for selected queries against all nodes."""
    scorer = HeadScorer(head, node_embeddings, device=device)
    priority, _ = scorer.matrices(np.asarray(query_embeddings)[list(query_indices)])
    return priority


__all__ = [
    "HeadScorer",
    "M1cModule",
    "RungModule",
    "SIGMA_FLOOR",
    "SizeAwareBound",
    "SizeZoomBound",
    "TDMHead",
    "logit_matrix",
    "rung_matrices",
]
