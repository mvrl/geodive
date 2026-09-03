"""Train the image adapter with one-way retrieval and optional bound loss."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import lightning.pytorch as pl
import torch

from geodive.adapter.losses import (
    exact_descendant_s_star,
    one_way_infonce,
    pinball_loss,
    trapezoid_loss,
)
from geodive.adapter.model import AdapterModel
from geodive.train_config import TrainConfig


def validate_train_config(config: TrainConfig) -> None:
    """Validate image-training combinations before model or data loading."""
    checks = (
        (config.task == "image", "task", "image", config.task),
        (config.model.frozen_backbone, "model.frozen_backbone", "true", config.model.frozen_backbone),
        (config.model.query_encoder in {"shared", "separate"}, "model.query_encoder", "shared or separate", config.model.query_encoder),
        (config.loss.temperature_i2i > 0, "loss.temperature_i2i", "positive value", config.loss.temperature_i2i),
        (config.optimizer.name == "adamw", "optimizer.name", "adamw", config.optimizer.name),
        (config.optimizer.learning_rate > 0, "optimizer.learning_rate", "positive value", config.optimizer.learning_rate),
        (config.optimizer.weight_decay >= 0, "optimizer.weight_decay", "non-negative value", config.optimizer.weight_decay),
        (config.optimizer.warmup_steps >= 0, "optimizer.warmup_steps", "non-negative integer", config.optimizer.warmup_steps),
        (config.trainer.batch_size > 0, "trainer.batch_size", "positive integer", config.trainer.batch_size),
        (config.trainer.accumulate_grad_batches > 0, "trainer.accumulate_grad_batches", "positive integer", config.trainer.accumulate_grad_batches),
        (config.trainer.epochs > 0, "trainer.epochs", "positive integer", config.trainer.epochs),
        (config.model.lora.rank > 0, "model.lora.rank", "positive integer", config.model.lora.rank),
        (config.model.lora.alpha > 0, "model.lora.alpha", "positive number", config.model.lora.alpha),
        (0 <= config.model.lora.dropout < 1, "model.lora.dropout", "value in [0, 1)", config.model.lora.dropout),
        (config.data.padding >= 0, "data.padding", "non-negative value", config.data.padding),
        (config.data.min_pixels >= 0, "data.min_pixels", "non-negative integer", config.data.min_pixels),
        (config.data.fill == "normalization_mean", "data.fill", "normalization_mean", config.data.fill),
    )
    for valid, field, expected, actual in checks:
        if not valid:
            raise ValueError(f"{field}: expected {expected}, got {actual!r}")
    bound = config.loss.bound
    if bound.kind not in {"pinball", "trapezoid"}:
        raise ValueError(f"loss.bound.kind: expected pinball or trapezoid, got {bound.kind!r}")
    if not 0.0 < bound.quantile < 1.0:
        raise ValueError(f"loss.bound.quantile: expected value in (0, 1), got {bound.quantile}")
    if bound.weight < 0 or bound.hidden <= 0 or bound.max_descendants <= 0:
        values = (bound.weight, bound.hidden, bound.max_descendants)
        raise ValueError(f"loss.bound: expected non-negative weight and positive sizes, got {values!r}")


class AdapterModule(pl.LightningModule):
    """Optimize one frozen-backbone adapter under the released loss recipe."""

    def __init__(
        self, model: AdapterModel, checkpoint_hparams: Mapping[str, Any], *,
        temperature: float, duplicate_anchor_mask: bool, learning_rate: float,
        weight_decay: float, warmup_steps: int, bound_enabled: bool,
        bound_kind: str, bound_quantile: float, bound_weight: float,
    ) -> None:
        super().__init__()
        self.model = model
        self.checkpoint_hparams = dict(checkpoint_hparams)
        self.temperature = float(temperature)
        self.duplicate_anchor_mask = bool(duplicate_anchor_mask)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.warmup_steps = int(warmup_steps)
        self.bound_enabled = bool(bound_enabled)
        self.bound_kind = str(bound_kind)
        self.bound_quantile = float(bound_quantile)
        self.bound_weight = float(bound_weight)
        self.save_hyperparameters(ignore=["model", "checkpoint_hparams"])

    def forward(self, images: torch.Tensor, role: str = "query") -> torch.Tensor:
        return self.model(images, role=role)

    def compute_loss(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Compute the complete configured training objective."""
        tiles = self.model(batch["image"], role="gallery")
        queries = self.model(batch["query_image"], role="query")
        owner = torch.arange(len(queries), device=queries.device)
        retrieval = one_way_infonce(
            queries, tiles, owner, batch["location"], temperature=self.temperature,
            mask_duplicates=self.duplicate_anchor_mask,
        )
        output = {
            "loss": retrieval["loss"], "infonce": retrieval["loss"],
            "i2i_acc": retrieval["accuracy"], "positive_cosine": retrieval["positive_cosine"],
        }
        if self.bound_enabled:
            output.update(self._bound_terms(batch, queries, tiles))
            output["loss"] = output["loss"] + self.bound_weight * output["bound"]
        return output

    def _bound_terms(
        self, batch: Mapping[str, Any], queries: torch.Tensor, tiles: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        descendants = self.model(batch["bound_descendant_images"], role="gallery")
        descendant_owner = batch["bound_descendant_owner"].to(queries.device)
        with torch.no_grad():
            target = exact_descendant_s_star(queries.detach(), descendants.detach(), descendant_owner)
        prediction = self.model.bound(queries, tiles, batch["subtree_size"].to(queries.device))
        if self.bound_kind == "pinball":
            loss = pinball_loss(prediction, target, self.bound_quantile)
        else:
            loss = trapezoid_loss(prediction, target)
        return {
            "bound": loss, "bound_target": target.mean(),
            "bound_prediction": prediction.mean(),
        }

    def _shared_step(self, batch: Mapping[str, Any], stage: str) -> torch.Tensor:
        terms = self.compute_loss(batch)
        for name, value in terms.items():
            self.log(
                f"{stage}/{name}", value, prog_bar=name == "loss",
                on_step=stage == "train" and name == "loss", on_epoch=True,
                batch_size=len(batch["image"]),
            )
        return terms["loss"]

    def training_step(self, batch: Mapping[str, Any], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch: Mapping[str, Any], batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "val")

    def configure_optimizers(self):
        parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("parameters: expected at least one trainable tensor, got empty")
        optimizer = torch.optim.AdamW(
            parameters, lr=self.learning_rate, weight_decay=self.weight_decay,
        )

        def scale(step: int) -> float:
            current = step + 1
            if self.warmup_steps > 0 and current <= self.warmup_steps:
                return current / self.warmup_steps
            total = int(getattr(self.trainer, "estimated_stepping_batches", current + 1))
            progress = (current - self.warmup_steps) / max(1, total - self.warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


__all__ = ["AdapterModule", "validate_train_config"]
