"""Define pointer and matched pointwise policy networks."""

from __future__ import annotations

import torch
import torch.nn as nn

from geodive.comparisons.rl_pointer.features import NODE_FEATURE_DIM, STATE_FEATURE_DIM

POINTWISE_FEATURE_DIM = 7


class PointerPolicy(nn.Module):
    """Score a ragged frontier with node, state, and frontier context."""

    def __init__(
        self, node_dim: int = NODE_FEATURE_DIM, state_dim: int = STATE_FEATURE_DIM,
        hidden: int = 128, dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_dim, self.state_dim, self.hidden = int(node_dim), int(state_dim), int(hidden)
        self.dropout_p = float(dropout)
        self.node_mlp = nn.Sequential(nn.Linear(node_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout))
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                       nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout))
        self.frontier_mlp = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU())
        self.node_pointer, self.state_pointer = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.frontier_pointer, self.pointer_out = nn.Linear(hidden, hidden), nn.Linear(hidden, 1, bias=False)
        self.value_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Apply deterministic Xavier-compatible initialization hooks."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None: nn.init.zeros_(module.bias)

    def forward(self, node_features, state_features, mask):
        """Return logits and the legacy state value on the camera-ready surface."""
        try:
            from geodive.comparisons.rl_pointer.critic import forward_with_value
        except ModuleNotFoundError as exc:
            if exc.name != "geodive.comparisons.rl_pointer.critic":
                raise
            raise RuntimeError(
                "forward: expected camera_ready critic support, got stripped module; use forward_logits"
            ) from exc
        return forward_with_value(self, node_features, state_features, mask)

    def forward_logits(self, node_features, state_features, mask):
        """Return masked frontier logits without evaluating the compatibility critic."""
        return self._forward_features(node_features, state_features, mask)[0]

    def _forward_features(self, node_features, state_features, mask):
        if node_features.ndim != 3 or state_features.ndim != 2 or mask.ndim != 2:
            raise ValueError("inputs: expected node[B,F,D], state[B,G], mask[B,F], got invalid")
        if not bool(mask.any(1).all()):
            raise ValueError("mask: expected one valid frontier entry per row, got empty row")
        node = self.node_mlp(node_features); state = self.state_mlp(state_features)
        valid = mask.unsqueeze(-1); count = valid.sum(1).clamp_min(1)
        mean = (node * valid).sum(1) / count
        maximum = node.masked_fill(~valid, -torch.inf).max(1).values
        frontier = self.frontier_mlp(torch.cat((mean, maximum), -1))
        additive = self.node_pointer(node) + self.state_pointer(state).unsqueeze(1)
        additive = additive + self.frontier_pointer(frontier).unsqueeze(1)
        logits = self.pointer_out(torch.tanh(additive)).squeeze(-1).masked_fill(~mask, -torch.inf)
        return logits, state, frontier


class PointwiseControl(nn.Module):
    """Score the same labels from seven state-free node features."""

    def __init__(self, hidden: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden, self.dropout_p = int(hidden), float(dropout)
        self.network = nn.Sequential(nn.Linear(POINTWISE_FEATURE_DIM, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, 1))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None: nn.init.zeros_(module.bias)

    def forward(self, node_features, mask=None):
        """Return optional-mask pointwise logits."""
        if node_features.shape[-1] != POINTWISE_FEATURE_DIM:
            raise ValueError(f"node_features: expected width {POINTWISE_FEATURE_DIM}, got {node_features.shape[-1]}")
        logits = self.network(node_features).squeeze(-1)
        return logits if mask is None else logits.masked_fill(~mask, -torch.inf)


__all__ = ["POINTWISE_FEATURE_DIM", "PointwiseControl", "PointerPolicy"]
