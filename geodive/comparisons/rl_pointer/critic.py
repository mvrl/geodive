"""Evaluate the state-value head alongside pointer logits."""

import torch


def forward_with_value(policy, node_features, state_features, mask):
    """Return frontier logits and the state value."""
    logits, state, frontier = policy._forward_features(node_features, state_features, mask)
    value = policy.value_head(torch.cat((state, frontier), -1)).squeeze(-1)
    return logits, value
