"""Test checkpoint-schema fixtures and dense adapter export."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import pytest
import yaml

from geodive.adapter.checkpoint import (
    CheckpointSpec,
    export_checkpoint,
    export_model_state,
    load_checkpoint_payload,
    map_state_dict,
    map_state_key,
    merge_lora_state_dict,
)
from geodive.adapter.encoders import CheckpointModel
from geodive.adapter.lora import activate_adapter, inject, validate_lora_config
from train.export import main

FIXTURES = Path(__file__).parents[1] / "fixtures"


class FixtureBackbone(nn.Module):
    """Provide the fixture hidden width without loading model weights."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1024, num_register_tokens=0)


class FixtureAdapterBackbone(nn.Module):
    """Provide one DINO-style linear name for state-layout checks."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=3, num_register_tokens=0)
        self.q_proj = nn.Linear(3, 3)


class TinyModule(nn.Module):
    """Provide a small exportable LoRA target."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(3, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.q_proj(inputs)


def test_fixture_hparams_pass_the_slim_constructor() -> None:
    hparams = json.loads((FIXTURES / "cropmid_final_hparams.json").read_text())
    spec = CheckpointSpec.from_hparams(hparams)
    model = CheckpointModel(hparams, backbone=FixtureBackbone())
    assert spec.model_name == "facebook/dinov3-vitl16-pretrain-sat493m"
    assert spec.embed_dim == 1024
    assert spec.query_encoder == "shared"
    assert model.projection is None


def test_fixture_state_key_prefixes_have_an_explicit_slim_mapping() -> None:
    fixture = json.loads((FIXTURES / "cropmid_final_state_keys.json").read_text())
    mapped = [map_state_key(key) for key in fixture["first_20"]]
    assert fixture["count"] == 415
    assert mapped[0] == "backbone.embeddings.cls_token"
    assert all(key.startswith("backbone.") for key in mapped)


def test_single_adapter_lora_keys_load_strictly_after_mapping() -> None:
    hparams = {
        "vision_config": {
            "model_name": "facebook/dinov3-vitl16-pretrain-sat493m",
            "model_type": "dinov3",
            "input_channels": 3,
            "lora": {
                "enabled": True,
                "r": 1,
                "alpha": 1.0,
                "target_modules": ["q_proj"],
            },
        },
        "embed_dim": 3,
    }
    source = CheckpointModel(hparams, backbone=FixtureAdapterBackbone())
    source = {
        "model.vision_encoder.vision_encoder." + key.removeprefix("backbone."): value
        for key, value in source.state_dict().items()
    }
    target = CheckpointModel(hparams, backbone=FixtureAdapterBackbone())
    target.load_state_dict(map_state_dict(source), strict=True)
    assert "backbone.q_proj.lora_A" in target.state_dict()


def test_exported_dense_forward_matches_unmerged_lora(tmp_path: Path) -> None:
    torch.manual_seed(7)
    module = TinyModule().eval()
    inject(module, ["q_proj"], rank=2, alpha=4.0, adapter="shared")
    with torch.no_grad():
        module.q_proj.lora_A.copy_(torch.tensor([[0.2, -0.1, 0.4], [0.3, 0.5, -0.2]]))
        module.q_proj.lora_B.copy_(torch.tensor([[0.7, -0.3], [0.1, 0.6]]))
    inputs = torch.tensor([[0.4, -0.2, 0.8], [-0.5, 0.3, 0.1]])
    expected = module(inputs)
    source = tmp_path / "training.ckpt"
    output = tmp_path / "released.ckpt"
    torch.save(
        {
            "state_dict": module.state_dict(),
            "hyper_parameters": {
                "vision_config": {
                    "model_name": "facebook/dinov3-vitl16-pretrain-sat493m",
                    "model_type": "dinov3",
                    "input_channels": 3,
                    "lora": {
                        "enabled": True,
                        "r": 2,
                        "alpha": 4.0,
                        "dropout": 0.0,
                        "target_modules": ["q_proj"],
                    },
                },
                "embed_dim": 2,
                "temperature_i2i": 0.03,
            },
        },
        source,
    )
    export_checkpoint(source, output, adapter_names=["gallery"])
    released = torch.load(output, map_location="cpu", weights_only=True)
    dense = TinyModule().eval()
    dense.load_state_dict(released["state_dict"], strict=True)
    torch.testing.assert_close(dense(inputs), expected, rtol=0.0, atol=1e-6)
    assert set(released["hyper_parameters"]) == {
        "schema_version",
        "vision_config",
        "embed_dim",
        "query_encoder",
        "adapter_names",
    }


def test_export_checkpoint_cli_invokes_stage_wrapper(tmp_path: Path) -> None:
    source = tmp_path / "source.ckpt"
    output = tmp_path / "results/checkpoints/released.ckpt"
    torch.save(
        {
            "state_dict": {"model.vision_encoder.vision_encoder.weight": torch.ones(1)},
            "hyper_parameters": {
                "vision_config": {"model_name": "smoke", "model_type": "dinov3", "input_channels": 3},
                "embed_dim": 1,
            },
        },
        source,
    )
    raw = {
        "run_id": "probe",
        "output": str(output),
        "input": str(source),
        "source_key_mapping": {},
        "adapter_names": ["gallery"],
    }
    config = tmp_path / "export.yaml"
    config.write_text(yaml.safe_dump(raw, sort_keys=False))
    assert main(["--config", str(config)]) == 0
    assert output.is_file()


def test_lightning_export_ignores_nonconstructor_hparams(tmp_path: Path) -> None:
    import lightning.pytorch as pl
    from geodive.adapter.config import load_train_config
    from geodive.adapter.runner import _build_module

    module = _build_module(load_train_config(FIXTURES.parents[1] / "train/config_smoke.yaml"))
    module.hparams.update(module.checkpoint_hparams)
    module.hparams.update(
        {
            "bound_enabled": False,
            "bound_kind": "pinball",
            "bound_quantile": 0.99,
            "bound_weight": 1.0,
        }
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.strategy.connect(module)
    source, output = tmp_path / "training.ckpt", tmp_path / "released.ckpt"
    trainer.save_checkpoint(source)
    config = tmp_path / "export.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "run_id": "export-test",
                "input": str(source),
                "output": str(output),
                "source_key_mapping": {"model.": ""},
                "adapter_names": ["shared"],
            }
        )
    )
    assert main(["--config", str(config)]) == 0
    expected = tmp_path / "dense.ckpt"
    export_model_state(module.model.state_dict(), module.checkpoint_hparams, expected)
    actual, wanted = load_checkpoint_payload(output), load_checkpoint_payload(expected)
    assert actual["hyper_parameters"] == wanted["hyper_parameters"]
    assert actual["state_dict"].keys() == wanted["state_dict"].keys()
    assert all(torch.equal(value, wanted["state_dict"][key]) for key, value in actual["state_dict"].items())
    loaded = CheckpointModel(actual["hyper_parameters"])
    loaded.load_state_dict(actual["state_dict"], strict=True)


def test_declared_lora_requires_adapter_tensors() -> None:
    hparams = {
        "vision_config": {
            "model_name": "fixture",
            "lora": {
                "enabled": True,
                "r": 1,
                "alpha": 1.0,
                "target_modules": ["q_proj"],
            },
        },
        "embed_dim": 2,
    }
    with pytest.raises(ValueError, match="expected tensors for 'shared', got none"):
        merge_lora_state_dict({"q_proj.weight": torch.eye(2)}, hparams, adapter="shared")


def test_missing_role_metadata_defaults_to_shared_adapter() -> None:
    hparams = json.loads((FIXTURES / "cropmid_final_hparams.json").read_text())
    assert "query_encoder" not in hparams and "adapter_names" not in hparams
    module = TinyModule()
    inject(module, ["q_proj"], rank=1, alpha=1.0, adapter="shared")
    assert activate_adapter(module, "query") == 1
    assert module.q_proj.active_adapter == "shared"


def test_lora_dropout_defaults_to_zero() -> None:
    hparams = json.loads((FIXTURES / "cropmid_final_hparams.json").read_text())
    assert "lora" not in hparams["vision_config"]
    config = validate_lora_config(
        {
            "enabled": True,
            "r": 1,
            "alpha": 1.0,
            "target_modules": ["q_proj"],
        }
    )
    assert config is not None and config["dropout"] == 0.0


def test_bound_head_width_defaults_to_256() -> None:
    hparams = json.loads((FIXTURES / "cropmid_final_hparams.json").read_text())
    assert "bound_head" not in hparams
    hparams["bound_head"] = {"feature": "logn"}
    model = CheckpointModel(hparams, backbone=FixtureBackbone())
    assert model.bound_head is not None
    assert model.bound_head.hparams["hidden"] == 256


@pytest.mark.parametrize("bound", [{"feature": "logn"}, {"feature": "logn", "hidden": 4}])
def test_optional_bound_head_roundtrip_preserves_metadata_state_and_predictions(
    tmp_path: Path,
    bound: dict,
) -> None:
    hparams = json.loads((FIXTURES / "cropmid_final_hparams.json").read_text())
    hparams["bound_head"] = bound
    model = CheckpointModel(hparams, backbone=FixtureBackbone()).eval()
    query, tile = torch.randn(2, 1024), torch.randn(2, 1024)
    size = torch.tensor([1.0, 3.0])
    expected = model.bound(query, tile, size)
    path = tmp_path / "released.ckpt"
    export_model_state(model.state_dict(), hparams, path)
    payload = load_checkpoint_payload(path)
    assert payload["hyper_parameters"]["bound_head"] == bound
    restored = CheckpointModel(payload["hyper_parameters"], backbone=FixtureBackbone()).eval()
    restored.load_state_dict(map_state_dict(payload["state_dict"]), strict=True)
    assert model.state_dict().keys() == restored.state_dict().keys()
    assert any(key.startswith("bound_head.") for key in restored.state_dict())
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])
    assert torch.equal(restored.bound(query, tile, size), expected)
