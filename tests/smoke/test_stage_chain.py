"""Run the data, train, cache, patch, subset, fit, descent, and rerank stages on CPU."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from geodive.bounds.bundle import read_head_bundle
from geodive.cache.image import load_bound_cache
from geodive.cache.schema import validate_patch_cache
from geodive.cache.subset import build_cache_subset
from geodive.records import read_visited_records
from geodive.text_config import TextSubsetConfig
from eval.cache import main as cache_main
from eval.descent import main as descent_main
from eval.fit import main as fit_main
from eval.rerank import main as rerank_main
from train.train import main as train_main

ROOT = Path(__file__).parents[2]


def test_cpu_stage_chain_builds_reloadable_artifacts() -> None:
    data_root = Path(os.environ["GEODIVE_DATA_ROOT"])
    metadata = data_root / "smoke/instances.npz"
    metadata.parent.mkdir(parents=True)
    np.savez(
        metadata,
        pixel_area_at_anchor=np.asarray([400]),
        anchor_zoom=np.asarray([10]),
        anchor_x=np.asarray([1]),
        anchor_y=np.asarray([1]),
        bbox_px=np.asarray([[32, 48, 160, 192]], dtype=np.float32),
    )
    assert cache_main(["--config", str(ROOT / "eval/configs/data_smoke.yaml")]) == 0
    assert train_main(["--config", str(ROOT / "train/config_smoke.yaml")]) == 0
    assert cache_main(["--config", str(ROOT / "eval/configs/cache_smoke.yaml")]) == 0
    assert cache_main(["--config", str(ROOT / "eval/configs/cache_patches_smoke.yaml")]) == 0
    assert fit_main(["--config", str(ROOT / "eval/configs/fit_smoke.yaml")]) == 0
    assert fit_main(["--config", str(ROOT / "eval/configs/fit_all_smoke.yaml")]) == 0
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
    subset = data_root / "caches/subset"
    subset_config = TextSubsetConfig(
        run_id="smoke", run_seed=0, device="cpu", output=str(subset),
        mode="subset", source_cache=str(result_root / "caches/smoke"),
        n_sites=1, subset_seed=0,
    )
    build_cache_subset(subset_config, "error")
    subset_arrays, _, _, _ = load_bound_cache(subset)
    assert subset_arrays["node_emb"].shape == (5, 16)
    assert subset_arrays["query_emb"].shape == (4, 16)
    assert descent_main(["--config", str(ROOT / "eval/configs/descent_smoke.yaml")]) == 0
    assert rerank_main(["--config", str(ROOT / "eval/configs/rerank_smoke.yaml")]) == 0
    descended = read_visited_records(result_root / "descent/smoke.records.npz")
    assert len(descended) == 144
    assert descended.arms == ("cosine", "sizeaware", "oracle")
    reranked = json.loads((result_root / "rerank/smoke.json").read_text())
    assert reranked["status"] == "ok"
    universes = reranked["metrics"]["universes"]
    assert universes["cosine_shortlist"]["n"] == 24
    assert universes["paired"]["cosine_shortlist"]["R@1"]["n_boot"] == 32
    replay = reranked["metrics"]["fixed"]["sizeaware"]["50.0"]
    assert replay["identical_visited_cohort"] is True
    assert replay["maxsim"]["n"] == 24


def test_bound_training_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT / "train/config_smoke.yaml").read_text(encoding="utf-8"))
    raw["loss"]["bound"]["enabled"] = True
    path = tmp_path / "bound-enabled.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="loss.bound.enabled: expected false"):
        train_main(["--config", str(path)])


def test_launcher_uses_plain_scripts_and_has_environment_template() -> None:
    launcher = (ROOT / "launch/geodive.sbatch").read_text()
    submit = (ROOT / "launch/submit.sh").read_text()
    template = (ROOT / "envs/geodive.env.example").read_text()
    assert 'python "$SCRIPT" --config "$CONFIG"' in launcher
    assert "GEODIVE_DATA_ROOT=" in template
    assert '"${SCRIPT:?SCRIPT is required}"' in launcher
    assert '"${CONFIG:?CONFIG is required}"' in launcher
    assert 'mkdir -p "$repo/logs"' in submit
