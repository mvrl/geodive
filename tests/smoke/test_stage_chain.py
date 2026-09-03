"""Run the data, train, cache, patch, subset, and fit stages on CPU."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from geodive.bounds.bundle import read_head_bundle
from geodive.cache.image import load_bound_cache
from geodive.cache.schema import validate_patch_cache
from geodive.cache.subset import build_cache_subset
from geodive.cli import main
from geodive.config import PathsConfig, RunConfig
from geodive.text_config import TextSubsetConfig

ROOT = Path(__file__).parents[2]


def test_cpu_stage_chain_builds_reloadable_artifacts() -> None:
    data_root = Path(os.environ["GEODIVE_DATA_ROOT"])
    metadata = data_root / "smoke/instances.npz"
    metadata.parent.mkdir(parents=True)
    np.savez(metadata, anchor_zoom=np.asarray([10]))
    assert main(["data", "--config", str(ROOT / "configs/data_smoke.yaml")]) == 0
    assert main(["train", "--config", str(ROOT / "configs/train_smoke.yaml")]) == 0
    assert main(["train", "--config", str(ROOT / "configs/train_bound_smoke.yaml")]) == 0
    assert main(["cache", "--config", str(ROOT / "configs/cache_smoke.yaml")]) == 0
    assert main(["cache", "--config", str(ROOT / "configs/cache_patches_smoke.yaml")]) == 0
    assert main(["fit", "--config", str(ROOT / "configs/fit_smoke.yaml")]) == 0
    assert main(["fit", "--config", str(ROOT / "configs/fit_all_smoke.yaml")]) == 0
    result_root = data_root / "results"
    arrays, metadata_json, tree, bound = load_bound_cache(result_root / "caches/smoke")
    assert arrays["node_emb"].shape == (30, 16)
    assert arrays["query_emb"].shape == (24, 16)
    assert metadata_json["query_ids"] == list(range(24))
    patches = validate_patch_cache(
        result_root / "caches/smoke.patches", bound, expected_patches=196,
    )
    assert patches.gallery_shape == (30, 196, 16)
    bundle = read_head_bundle(
        result_root / "heads/sizeaware-smoke.pt",
        expected_nodes=30, expected_queries=24,
    )
    assert len(bundle.heads) == 9
    all_heads = read_head_bundle(result_root / "heads/image-all-smoke.pt")
    assert len(all_heads.heads) == 72
    assert len({record.arm for record in all_heads.heads}) == 8
    assert (result_root / "train/image-bound-smoke/released.ckpt").is_file()
    subset = data_root / "caches/subset"
    subset_config = TextSubsetConfig(
        schema_version=1, stage="cache", run=RunConfig("smoke", 0, "cpu", 0),
        paths=PathsConfig(data_root, data_root, data_root), output=str(subset),
        preset="smoke", mode="subset", source_cache=str(result_root / "caches/smoke"),
        n_sites=1, subset_seed=0,
    )
    build_cache_subset(subset_config, "error")
    subset_arrays, _, _, _ = load_bound_cache(subset)
    assert subset_arrays["node_emb"].shape == (5, 16)
    assert subset_arrays["query_emb"].shape == (4, 16)


def test_launcher_is_stage_generic_and_has_environment_template() -> None:
    launcher = (ROOT / "launch/geodive.sbatch").read_text()
    template = (ROOT / "envs/geodive.env.example").read_text()
    assert 'geodive "$STAGE" --config "$CONFIG"' in launcher
    assert "GEODIVE_DATA_ROOT=" in template
    assert '"${STAGE:?STAGE is required}"' in launcher
    assert '"${CONFIG:?CONFIG is required}"' in launcher
