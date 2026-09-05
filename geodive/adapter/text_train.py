"""Train aligned OpenCLIP towers with packed-attention LoRA."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

from geodive.adapter.encoders import CLIP_MEAN, CLIP_STD, OpenClipEncoder, build_encoder
from geodive.adapter.openclip_lora import (
    TARGETS,
    apply_lora,
    merge_lora,
    repack_attention,
    split_attention,
)
from geodive.io import ArtifactInfo, atomic_write, validate_artifact
from geodive.text_config import TextTrainConfig


def symmetric_contrastive_loss(scores: torch.Tensor, anchor_keys: Sequence[Any]) -> torch.Tensor:
    """Return symmetric InfoNCE while masking duplicate-anchor false negatives."""
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError(f"scores: expected square matrix, got {tuple(scores.shape)}")
    if len(anchor_keys) != len(scores):
        raise ValueError(f"anchor_keys: expected {len(scores)} values, got {len(anchor_keys)}")
    codes = pd.factorize(np.asarray(anchor_keys, dtype=object))[0]
    same = torch.as_tensor(codes[:, None] == codes[None, :], device=scores.device)
    diagonal = torch.eye(len(scores), dtype=torch.bool, device=scores.device)
    masked = scores.masked_fill(same & ~diagonal, -1e4)
    labels = torch.arange(len(scores), device=scores.device)
    return 0.5 * (functional.cross_entropy(masked, labels) + functional.cross_entropy(masked.T, labels))


def _caption_frame(config: TextTrainConfig) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = pd.read_parquet(config.data.captions).copy()
    frame["caption"] = frame["caption"].astype(str).str.strip().str.strip('"')
    words = frame["caption"].str.split().str.len()
    frame = frame[(frame["caption"] != "<unparseable>") & (words >= config.data.min_words)]
    tiles = pd.read_parquet(config.data.tiles, columns=["tile_id", "hf_indices"])
    row_of = {}
    for tile, rows in zip(tiles["tile_id"], tiles["hf_indices"], strict=True):
        values = [] if rows is None else list(rows)
        if len(values) > 1:
            raise ValueError(f"tiles.{tile}.hf_indices: expected at most one row, got {values!r}")
        row_of[str(tile)] = int(values[0]) if values else -1
    frame["dataset_row"] = frame["anchor_tile_id"].map(lambda tile: row_of.get(str(tile), -1))
    frame = frame[frame["dataset_row"] >= 0].reset_index(drop=True)
    if len(frame) > config.data.max_captions:
        frame = frame.sample(config.data.max_captions, random_state=config.run_seed).reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"captions: expected usable training rows, got {config.data.captions}")
    return frame, row_of


def _split_regions(config: TextTrainConfig, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    regions = sorted(frame["region_id"].unique().tolist())
    if config.data.validation_regions <= 0:
        raise ValueError(f"validation_regions: expected positive integer, got {config.data.validation_regions}")
    if config.data.validation_regions >= len(regions):
        raise ValueError(f"validation_regions: expected less than {len(regions)}, got {config.data.validation_regions}")
    np.random.default_rng(config.run_seed).shuffle(regions)
    validation = set(regions[: config.data.validation_regions])
    return frame[~frame["region_id"].isin(validation)].copy(), frame[frame["region_id"].isin(validation)].copy()


def _load_pixels(
    config: TextTrainConfig, frame: pd.DataFrame, row_of: dict[str, int]
) -> tuple[np.ndarray, dict[str, int]]:
    from datasets import load_from_disk

    dataset = load_from_disk(config.data.dataset)
    dataset = dataset["train"] if hasattr(dataset, "keys") and "train" in dataset else dataset
    tile_ids = sorted(frame["anchor_tile_id"].unique().tolist(), key=lambda tile: row_of[str(tile)])
    selected_rows = [row_of[str(tile)] for tile in tile_ids]
    pixels = np.zeros((len(tile_ids), config.data.image_size, config.data.image_size, 3), dtype=np.uint8)
    index = 0
    for batch in dataset.select(selected_rows).select_columns(["image"]).iter(batch_size=256):
        for image in batch["image"]:
            pixels[index] = np.asarray(image.convert("RGB").resize((config.data.image_size,) * 2))
            index += 1
    return pixels, {str(tile): index for index, tile in enumerate(tile_ids)}


def _image_batch(pixels: np.ndarray, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    values = torch.from_numpy(pixels[indices]).float().permute(0, 3, 1, 2).to(device) / 255.0
    mean = torch.as_tensor(CLIP_MEAN, device=device)[None, :, None, None]
    std = torch.as_tensor(CLIP_STD, device=device)[None, :, None, None]
    return (values - mean) / std


def _adapt_model(encoder: OpenClipEncoder, config: TextTrainConfig) -> list[torch.nn.Parameter]:
    model = encoder.model
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    towers = (model.visual.transformer.resblocks, model.transformer.resblocks)
    for tower in towers:
        blocks = tuple(tower)
        split_count = split_attention(blocks)
        if split_count != len(blocks):
            raise ValueError(f"split attention coverage: expected {len(blocks)}, got {split_count}")
        lora_count = apply_lora(blocks, config.lora.rank, config.lora.alpha, config.lora.targets)
        expected = len(blocks) * len(config.lora.targets)
        if lora_count != expected:
            raise ValueError(f"LoRA coverage: expected {expected}, got {lora_count}")
    model.logit_scale.requires_grad_(True)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _train_epoch(
    encoder: OpenClipEncoder,
    frame: pd.DataFrame,
    pixels: np.ndarray,
    optimizer: torch.optim.Optimizer,
    config: TextTrainConfig,
    rng: np.random.Generator,
    scaler: torch.amp.GradScaler,
) -> float:
    batch_size = config.trainer.batch_size
    if len(frame) < batch_size:
        raise ValueError(f"training rows: expected at least one batch of {batch_size}, got {len(frame)}")
    model, tokenizer, device = encoder.model, encoder._tokenizer, encoder.device
    model.train()
    order = rng.permutation(len(frame))
    total, batches = 0.0, 0
    for start in range(0, len(order) - batch_size + 1, batch_size):
        batch = frame.iloc[order[start : start + batch_size]]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            images = functional.normalize(
                model.encode_image(_image_batch(pixels, batch["tile_index"].to_numpy(), device)).float(), dim=-1
            )
            texts = functional.normalize(
                model.encode_text(tokenizer(batch["caption"].tolist()).to(device)).float(), dim=-1
            )
            scores = texts @ images.T * model.logit_scale.exp().clamp(max=100)
            loss = symmetric_contrastive_loss(scores, batch["anchor_tile_id"].tolist())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach())
        batches += 1
    return total / max(batches, 1)


@torch.inference_mode()
def _validation_r10(
    encoder: OpenClipEncoder,
    frame: pd.DataFrame,
    pixels: np.ndarray,
    sample_size: int,
) -> float:
    model, tokenizer, device = encoder.model, encoder._tokenizer, encoder.device
    model.eval()
    sample = frame.sample(n=min(sample_size, len(frame)), random_state=0)
    pool = sorted(sample["tile_index"].unique().tolist())
    pool_index = {tile: index for index, tile in enumerate(pool)}
    image_batches = [
        functional.normalize(
            model.encode_image(_image_batch(pixels, np.asarray(pool[start : start + 64]), device)).float(), dim=-1
        )
        for start in range(0, len(pool), 64)
    ]
    text_batches = [
        functional.normalize(
            model.encode_text(tokenizer(sample["caption"].tolist()[start : start + 128]).to(device)).float(), dim=-1
        )
        for start in range(0, len(sample), 128)
    ]
    scores = torch.cat(text_batches) @ torch.cat(image_batches).T
    targets = torch.as_tensor([pool_index[value] for value in sample["tile_index"]], device=device)
    ranks = (scores > scores.gather(1, targets[:, None])).sum(1)
    return float((ranks < 10).float().mean())


def _merged_snapshot(model: torch.nn.Module, targets: Sequence[str] = TARGETS) -> dict[str, torch.Tensor]:
    snapshot = copy.deepcopy(model).to("cpu")
    for tower in (snapshot.visual.transformer.resblocks, snapshot.transformer.resblocks):
        blocks = tuple(tower)
        expected_lora = len(blocks) * len(targets)
        merged = merge_lora(blocks)
        if merged != expected_lora:
            raise ValueError(f"merged LoRA coverage: expected {expected_lora}, got {merged}")
        repacked = repack_attention(blocks)
        if repacked != len(blocks):
            raise ValueError(f"repacked attention coverage: expected {len(blocks)}, got {repacked}")
    return snapshot.state_dict()


def train_text_adapter(config: TextTrainConfig, mode: str) -> ArtifactInfo:
    """Fit and save the best region-held-out aligned text adapter."""
    output = Path(config.output)
    if output.exists() and mode == "resume":
        return validate_artifact(output, "torch")
    if output.exists() and mode == "error":
        raise FileExistsError(f"path: expected absent for mode error, got {output}")
    torch.manual_seed(config.run_seed)
    rng = np.random.default_rng(config.run_seed)
    built = build_encoder(config.encoder.as_mapping(), device=config.device)
    if not isinstance(built, OpenClipEncoder):
        raise ValueError(f"encoder: expected OpenClipEncoder, got {type(built).__name__}")
    frame, row_of = _caption_frame(config)
    train, validation = _split_regions(config, frame)
    pixels, tile_index = _load_pixels(config, frame, row_of)
    for split in (train, validation):
        split["tile_index"] = split["anchor_tile_id"].map(lambda value: tile_index[str(value)])
    parameters = _adapt_model(built, config)
    optimizer = torch.optim.AdamW(
        parameters, lr=config.optimizer.learning_rate, weight_decay=config.optimizer.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=built.device.type == "cuda")
    best_score, best_state = -1.0, None
    for _ in range(config.trainer.epochs):
        _train_epoch(built, train, pixels, optimizer, config, rng, scaler)
        score = _validation_r10(built, validation, pixels, config.data.validation_queries)
        if score > best_score:
            best_score, best_state = score, _merged_snapshot(built.model, config.lora.targets)
    payload = {
        "schema_version": 1,
        "state_dict": best_state,
        "val_r10": best_score,
        "model_name": config.encoder.model_name,
        "lora": {"rank": config.lora.rank, "alpha": config.lora.alpha, "targets": list(config.lora.targets)},
    }
    return atomic_write(output, payload, kind="torch", mode="replace" if output.exists() else "error")


__all__ = ["symmetric_contrastive_loss", "train_text_adapter"]
