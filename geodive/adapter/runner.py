"""Run image and text adapter training from validated configuration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import lightning.pytorch as pl

from geodive.adapter.checkpoint import export_model_state
from geodive.adapter.model import build_adapter_model, checkpoint_hparams
from geodive.adapter.text_train import train_text_adapter
from geodive.adapter.train import AdapterModule, validate_train_config
from geodive.config import config_to_dict
from geodive.data.instances import build_instance_datamodule, build_synthetic_datamodule
from geodive.io import atomic_write, load_torch_artifact
from geodive.rng import reset_rngs
from geodive.text_config import TextTrainConfig
from geodive.adapter.config import TrainConfig
from geodive.io import roots


def _build_module(config: TrainConfig) -> AdapterModule:
    backbone = "smoke" if config.profile == "smoke" else config.model.backbone
    dimension = 16 if config.profile == "smoke" else 1024
    lora = {
        "rank": config.model.lora.rank, "alpha": config.model.lora.alpha,
        "dropout": config.model.lora.dropout, "targets": config.model.lora.targets,
    }
    bound = None
    if config.loss.bound.enabled:
        bound = {"hidden": config.loss.bound.hidden, "feature": "logn"}
    hparams = checkpoint_hparams(
        backbone=backbone, embed_dim=dimension, lora=lora,
        query_encoder=config.model.query_encoder, bound=bound,
    )
    model = build_adapter_model(hparams)
    return AdapterModule(
        model, hparams, temperature=config.loss.temperature_i2i,
        duplicate_anchor_mask=config.loss.duplicate_anchor_mask,
        learning_rate=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
        warmup_steps=config.optimizer.warmup_steps,
        bound_enabled=config.loss.bound.enabled, bound_kind=config.loss.bound.kind,
        bound_quantile=config.loss.bound.quantile, bound_weight=config.loss.bound.weight,
    )


def _build_data(config: TrainConfig, module: AdapterModule):
    if config.profile == "smoke":
        return build_synthetic_datamodule(config.trainer.batch_size, config.run_seed)
    backbone = str(module.checkpoint_hparams["vision_config"]["model_name"])
    return build_instance_datamodule(
        config.instances, roots().data, backbone=backbone,
        crop_padding=config.data.padding, crop_min_pixels=config.data.min_pixels,
        batch_size=config.trainer.batch_size, workers=config.workers,
    )


def _trainer(config: TrainConfig, output: Path) -> pl.Trainer:
    callback = pl.callbacks.ModelCheckpoint(
        dirpath=output / "training", filename="epoch-{epoch:02d}",
        monitor="val/loss", mode="min", save_top_k=1, save_last=True,
        auto_insert_metric_name=False,
    )
    device = config.device
    accelerator = "gpu" if device == "cuda" else device
    return pl.Trainer(
        accelerator=accelerator, devices=1, max_epochs=config.trainer.epochs,
        accumulate_grad_batches=config.trainer.accumulate_grad_batches,
        deterministic=True, callbacks=[callback], logger=False,
        enable_progress_bar=False, enable_model_summary=False,
        num_sanity_val_steps=0, gradient_clip_val=1.0,
    )


def _restore_best_state(trainer: pl.Trainer, module: AdapterModule) -> None:
    callback = trainer.checkpoint_callback
    path = Path(callback.best_model_path) if callback is not None else Path()
    if callback is None or not callback.best_model_path or not path.is_file():
        raise ValueError(f"best_model_path: expected checkpoint file, got {path}")
    payload = load_torch_artifact(path)
    state = payload.get("state_dict") if isinstance(payload, Mapping) else None
    if not isinstance(state, Mapping):
        raise ValueError(
            f"best_checkpoint.state_dict: expected mapping, got {type(state).__name__}"
        )
    module.load_state_dict(dict(state), strict=True)


def execute(config: TrainConfig | TextTrainConfig, mode: str) -> None:
    if isinstance(config, TextTrainConfig):
        train_text_adapter(config, mode)
        return
    validate_train_config(config)
    output = Path(config.output)
    released = output / "released.ckpt"
    if mode == "error" and released.exists():
        raise FileExistsError(f"output: expected absent artifact, got {released}")
    resume = output / "training" / "last.ckpt" if mode == "resume" else None
    if resume is not None and not resume.is_file():
        raise ValueError(f"resume: expected checkpoint file, got {resume}")
    reset_rngs(config.run_seed)
    module = _build_module(config)
    data = _build_data(config, module)
    trainer = _trainer(config, output)
    trainer.fit(module, datamodule=data, ckpt_path=resume)
    _restore_best_state(trainer, module)
    write_mode = "replace" if mode in {"replace", "resume"} else "error"
    export_model_state(
        module.model.state_dict(), module.checkpoint_hparams, released, mode=write_mode,
    )
    atomic_write(output / "resolved.json", config_to_dict(config), kind="json", mode=write_mode)
