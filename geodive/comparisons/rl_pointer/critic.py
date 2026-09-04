"""Evaluate the compatibility critic alongside pointer logits."""

import torch


def forward_with_value(policy, node_features, state_features, mask):
    """Return the legacy logits and state-value pair."""
    logits, state, frontier = policy._forward_features(node_features, state_features, mask)
    value = policy.value_head(torch.cat((state, frontier), -1)).squeeze(-1)
    return logits, value
