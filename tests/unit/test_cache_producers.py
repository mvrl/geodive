"""Test image encoder recipes and aligned cascade cache inputs without weights."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from geodive.adapter.encoders import ENCODER_REGISTRY, EncoderRegistryEntry
from geodive.cache.config import load_cache_config
from geodive.cache.runner import execute
from geodive.cache.schema import validate_bound_cache
from geodive.comparisons import cascade
from geodive.comparisons.config import load_compare_config
from geodive.io import roots


class TinyGalleryEncoder:
    name = "fixture:image-tower"
    calls = []

    def __init__(self, *, device, **options):
        self.calls.append((device, options))

    @staticmethod
    def preprocess(image):
        return torch.tensor(np.asarray(image).mean(axis=(0, 1)), dtype=torch.float32)

    @staticmethod
    def encode(batch, role="query"):
        return torch.nn.functional.normalize(batch, dim=-1)


@pytest.mark.parametrize("prefix", ["results", "checkpoint"])
def test_image_mapping_resolves_weights_and_encodes(tmp_path, monkeypatch, prefix):
    monkeypatch.setitem(ENCODER_REGISTRY, "fixture", EncoderRegistryEntry(TinyGalleryEncoder, {}))
    raw = yaml.safe_load(Path("run/configs/cache_smoke.yaml").read_text())
    raw.update(encoder={"type": "fixture", "checkpoint": f"{prefix}:weights.pt", "pretrained": ""})
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(raw))
    config = load_cache_config(recipe)
    execute(config, "error")
    root = roots().results if prefix == "results" else roots().checkpoints
    assert TinyGalleryEncoder.calls[-1] == ("cpu", {"checkpoint": str(root / "weights.pt")})
    info = validate_bound_cache(config.output)
    assert info.metadata["encoder"] == TinyGalleryEncoder.name
    assert len(info.metadata["query_ids"]) == config.num_queries


def test_patch_rejects_other_encoder_before_loading(monkeypatch):
    config = load_cache_config("run/configs/cache_patches_smoke.yaml")
    monkeypatch.setattr("geodive.cache.runner.build_encoder", lambda *args, **kwargs: pytest.fail("encoder loaded"))
    with pytest.raises(ValueError, match="encoder: expected a checkpoint encoder for patch, got open_clip"):
        execute(replace(config, encoder={"type": "open_clip"}), "error")


def test_image_gallery_recipes_align_with_image_sample_and_text_towers():
    base = yaml.safe_load(Path("run/configs/cache_image.yaml").read_text())
    for name in ("adapted", "clip", "georsclip", "openclip", "remoteclip", "siglip2", "lores96"):
        raw = yaml.safe_load(Path(f"run/configs/cache_image_{name}.yaml").read_text())
        assert raw.pop("output") == f"caches/image_{name}"
        encoder = raw.pop("encoder")
        assert raw == {key: value for key, value in base.items() if key not in {"output", "encoder"}}
        if name == "lores96":
            assert encoder == {
                "type": "checkpoint",
                "checkpoint": "checkpoint:" + base["encoder"],
                "image_size": 96,
            }
        else:
            assert encoder == yaml.safe_load(Path(f"run/configs/text_cache_{name}.yaml").read_text())["encoder"]


def test_checkpoint_mapping_passes_image_size(monkeypatch):
    config = load_cache_config("run/configs/cache_image_lores96.yaml")
    monkeypatch.setitem(ENCODER_REGISTRY, "checkpoint", EncoderRegistryEntry(TinyGalleryEncoder, {}))
    monkeypatch.setattr("geodive.cache.runner._evalset", lambda config: None)
    monkeypatch.setattr("geodive.cache.runner.build_image_cache", lambda *args, **kwargs: None)
    execute(config, "error")
    assert TinyGalleryEncoder.calls[-1] == (
        "cuda",
        {"checkpoint": str(roots().checkpoints / "released/cropmid_final.sanitized.ckpt"), "image_size": 96},
    )


@pytest.fixture
def paired_caches(tmp_path, monkeypatch):
    monkeypatch.setitem(ENCODER_REGISTRY, "fixture", EncoderRegistryEntry(TinyGalleryEncoder, {}))
    base = load_cache_config("run/configs/cache_smoke.yaml")
    config = replace(base, encoder={"type": "fixture"})
    execute(config, "error")
    cheap = replace(config, output=str(tmp_path / "cheap"))
    execute(cheap, "error")
    comparison = load_compare_config("run/configs/compare_cascade.yaml")
    return replace(
        comparison,
        parameters={**comparison.parameters, "cache": config.output, "cheap_cache": cheap.output},
    )


def test_cascade_loads_aligned_caches_and_preserves_costs(paired_caches):
    request = cascade.prepare(paired_caches)
    np.testing.assert_array_equal(request.cheap_gallery, request.data.arrays["node_emb"])
    np.testing.assert_array_equal(request.cheap_queries, request.data.arrays["query_emb"])
    output = cascade.evaluate(request)
    assert output.records.arms == ("cascade_k100",)
    assert output.summary["details"]["cheap"] == "lores96"
    assert output.summary["details"]["flops_ratio"] == 5.68 / 125.68
    assert output.summary["details"]["latency_ratio"] == 0.184
    assert output.summary["arms"]["lores96"]["rows"][0]["K"] == 100
    assert "R@10" in output.summary["arms"]["lores96"]["rows"][0]


@pytest.mark.parametrize("encoder", [False, 1, [], {"type": "checkpoint", "image_size": 0}])
def test_image_encoder_invalid_values_name_the_field(tmp_path, encoder):
    raw = yaml.safe_load(Path("run/configs/cache_image.yaml").read_text())
    raw["encoder"] = encoder
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="encoder.*: expected"):
        load_cache_config(recipe)


@pytest.mark.parametrize("field", ["node_ids", "query_ids", "categories", "gt", "size_fracs"])
def test_cascade_rejects_misaligned_cache(paired_caches, monkeypatch, field):
    data = cascade.load_descent_data(paired_caches.parameters["cache"])
    cheap = cascade.load_descent_data(paired_caches.parameters["cheap_cache"])
    if field == "node_ids":
        from geodive.tree import PyramidTree

        cheap = replace(cheap, tree=PyramidTree(list(reversed(cheap.tree.nodes))))
    elif field in {"query_ids", "categories"}:
        values = list(cheap.metadata[field])
        values[0] = "different"
        cheap = replace(cheap, metadata={**cheap.metadata, field: values})
    else:
        values = cheap.arrays[field].copy()
        values[0] += 1
        cheap = replace(cheap, arrays={**cheap.arrays, field: values})
    monkeypatch.setattr(
        cascade, "load_descent_data", lambda stem: data if stem == paired_caches.parameters["cache"] else cheap
    )
    with pytest.raises(ValueError, match=rf"cheap_cache\.{field}: expected"):
        cascade.prepare(paired_caches)
