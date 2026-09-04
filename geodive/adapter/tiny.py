"""Provide the optional tiny backbone and its structural training profile."""

from types import SimpleNamespace

import torch
import torch.nn as nn

MODEL_NAME = "geodive/tiny-patch16"
BACKBONE_ALIASES = {"smoke": MODEL_NAME}
TRAIN_PROFILES = {"smoke": ("smoke", 16)}


class _TinyPatchEmbeddings(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, hidden, kernel_size=16, stride=16)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.projection(images).flatten(2).transpose(1, 2)


class TinyVisionBackbone(nn.Module):
    """Provide a small DINO-shaped backbone for structural CPU runs."""

    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=int(hidden_size), num_register_tokens=0)
        self.embeddings = nn.Module()
        self.embeddings.patch_embeddings = _TinyPatchEmbeddings(int(hidden_size))
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        self.up_proj = nn.Linear(hidden_size, 2 * hidden_size)
        self.down_proj = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, pixel_values: torch.Tensor):
        patches = self.embeddings.patch_embeddings(pixel_values)
        pooled = patches.mean(1)
        attention = (self.q_proj(pooled) + self.k_proj(pooled) + self.v_proj(pooled)) / 3.0
        pooled = self.down_proj(torch.relu(self.up_proj(self.o_proj(attention))))
        hidden = torch.cat([pooled.unsqueeze(1), patches], dim=1)
        return SimpleNamespace(pooler_output=pooled, last_hidden_state=hidden)


__all__ = ["TinyVisionBackbone"]
