"""Test strict environment roots and script-specific typed configurations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from geodive.cache.config import CacheConfig, load_cache_config
from geodive.comparisons.config import load_compare_config
from geodive.config import ConfigError, config_to_dict, override_config
from geodive.descent.config import DescentConfig, load_descent_config
from geodive.bounds.config import load_fit_config
from geodive.io import resolve_portable_path, roots
from geodive.rerank.config import RerankConfig, load_rerank_config

ROOT = Path(__file__).parents[2]
CONFIGS = ROOT / "run/configs"


def test_image_cache_uses_released_batch_shape() -> None:
    config = load_cache_config(CONFIGS / "cache_image.yaml")
    assert isinstance(config, CacheConfig)
    assert config.batch.size == 128
    assert (config.num_queries, config.seed, config.min_pixel_area) == (5000, 42, 300)
    assert (config.gallery_size, config.tile_px, config.tag_vocab) == (
        None, 256, "instances/tag_vocab.pt",
    )


def test_typed_config_derives_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "root"))
    monkeypatch.delenv("GEODIVE_CKPT_ROOT", raising=False)
    monkeypatch.delenv("GEODIVE_RESULTS_ROOT", raising=False)
    config = load_descent_config(CONFIGS / "descent_router.yaml")
    assert isinstance(config, DescentConfig)
    assert roots().checkpoints == tmp_path / "root/checkpoints"
    assert config.output == str(tmp_path / "root/results/descent/router_all_arms.json")


def test_tdm_paper_uses_base_seed_mode() -> None:
    config = load_descent_config(CONFIGS / "descent_tdm_paper.yaml")
    assert config.policies == ("tdm",)
    assert config.fit.seed_mode == "base"


def test_descent_query_limit_defaults_to_none() -> None:
    config = load_descent_config(CONFIGS / "descent_router.yaml")
    assert config.query_limit is None


@pytest.mark.parametrize(("value", "expected"), [(None, None), (7, 7)])
def test_descent_query_limit_accepts_null_and_positive(
    tmp_path: Path, value: int | None, expected: int | None,
) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "descent_router.yaml",
        lambda raw: raw.update({"query_limit": value}),
    )
    assert load_descent_config(path).query_limit == expected


@pytest.mark.parametrize("value", [0, -1, 1.5, "one"])
def test_descent_query_limit_rejects_non_positive_or_non_integer(
    tmp_path: Path, value: object,
) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "descent_router.yaml",
        lambda raw: raw.update({"query_limit": value}),
    )
    with pytest.raises(ConfigError) as exc_info:
        load_descent_config(path)
    assert str(exc_info.value) == (
        f"query_limit: expected positive integer or null, got {value}"
    )


def test_optional_roots_override_derived_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEODIVE_CKPT_ROOT", str(tmp_path / "ckpt"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "out"))
    config = load_cache_config(CONFIGS / "data_validate.yaml")
    assert roots().checkpoints == tmp_path / "ckpt"
    assert config.output == str(tmp_path / "out/manifests/data.json")


def test_unresolved_data_root_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEODIVE_DATA_ROOT")
    with pytest.raises(ValueError, match="GEODIVE_DATA_ROOT"):
        load_cache_config(CONFIGS / "data_validate.yaml")


def _write_variant(tmp_path: Path, source: Path, update) -> Path:
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    update(raw)
    path = tmp_path / source.name
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_unknown_top_level_key_is_rejected(tmp_path: Path) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "data_validate.yaml",
        lambda raw: raw.update({"mystery": 1}),
    )
    with pytest.raises(ConfigError, match="known keys"):
        load_cache_config(path)


def test_unknown_nested_key_is_rejected(tmp_path: Path) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "cache_image.yaml",
        lambda raw: raw.update({"batch": {"queue": "gpu"}}),
    )
    with pytest.raises(ConfigError, match="config.batch"):
        load_cache_config(path)


def test_head_owned_fit_key_is_rejected(tmp_path: Path) -> None:
    def update(raw) -> None:
        raw["fit"] = {"n_neg": 2}

    path = _write_variant(tmp_path, CONFIGS / "descent_router.yaml", update)
    with pytest.raises(ConfigError, match="config.fit: expected known keys"):
        load_descent_config(path)


def test_base_seed_mode_is_restricted_to_tdm_only(tmp_path: Path) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "descent_router.yaml",
        lambda raw: raw["fit"].update({"seed_mode": "base"}),
    )
    with pytest.raises(ConfigError, match="tdm-only base seed mode"):
        load_descent_config(path)


def test_duplicate_yaml_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.yaml"
    path.write_text("run_id: one\nrun_id: two\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unique key"):
        load_cache_config(path)


def test_wrong_script_loader_and_unknown_experiment_fail(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="known keys"):
        load_cache_config(CONFIGS / "descent_router.yaml")
    path = _write_variant(
        tmp_path, CONFIGS / "compare_vas.yaml",
        lambda raw: raw.update({"preset": "retired"}),
    )
    with pytest.raises(ConfigError, match="registered preset"):
        load_compare_config(path)


def test_common_overrides_only_change_direct_header() -> None:
    config = load_descent_config(CONFIGS / "descent_router.yaml")
    updated = override_config(
        config, {"output": "/tmp/out.npz", "run_seed": 9, "device": "cpu"},
    )
    assert updated.run_seed == 9
    assert updated.device == "cpu"
    assert updated.output == "/tmp/out.npz"
    assert updated.policies == config.policies


def test_cache_seed_override_reseeds_evalset_sampling() -> None:
    config = load_cache_config(CONFIGS / "cache_image.yaml")
    updated = override_config(config, {"run_seed": 7})
    assert updated.run_seed == 7
    assert updated.seed == 7


def test_int_field_rejects_a_yaml_boolean(tmp_path: Path) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "descent_router.yaml",
        lambda raw: raw.update({"stop_k": True}),
    )
    with pytest.raises(ConfigError) as exc_info:
        load_descent_config(path)
    assert str(exc_info.value) == "config.stop_k: expected int, got bool"


def test_empty_output_override_is_rejected() -> None:
    config = load_descent_config(CONFIGS / "descent_router.yaml")
    with pytest.raises(ConfigError) as exc_info:
        override_config(config, {"output": ""})
    assert str(exc_info.value) == "output: expected non-empty path, got ''"


def test_relative_output_override_resolves_under_results_root() -> None:
    config = load_descent_config(CONFIGS / "descent_router.yaml")
    updated = override_config(config, {"output": "custom/run.json"})
    assert updated.output == str(roots().results / "custom/run.json")


def test_rooted_paths_reject_parent_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected location under results root"):
        resolve_portable_path("results:../escaped.json", {"results": tmp_path / "results"})


def test_relative_outputs_reject_parent_escape(tmp_path: Path) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "descent_router.yaml",
        lambda raw: raw.update({"output": "../escaped.json"}),
    )
    with pytest.raises(ValueError, match="expected location under results root"):
        load_descent_config(path)
    config = load_descent_config(CONFIGS / "descent_router.yaml")
    with pytest.raises(ValueError, match="expected location under results root"):
        override_config(config, {"output": "../escaped.json"})


def test_stage_chain_uses_one_results_root() -> None:
    cache = load_cache_config(CONFIGS / "cache_image.yaml")
    descent = load_descent_config(CONFIGS / "descent_router.yaml")
    rerank = load_rerank_config(CONFIGS / "rerank_canonical.yaml")
    assert cache.output == str(roots().results / "caches/image")
    assert descent.cache == cache.output
    assert rerank.cache == cache.output


@pytest.mark.parametrize(
    ("name", "loader"),
    [("fit_image.yaml", load_fit_config), ("descent_router.yaml", load_descent_config)],
)
def test_cache_path_is_required_in_fit_and_descent_recipes(
    tmp_path: Path, name: str, loader,
) -> None:
    path = _write_variant(tmp_path, CONFIGS / name, lambda raw: raw.pop("cache"))
    with pytest.raises(ConfigError, match=r"config: expected keys \['cache'\], got missing"):
        loader(path)


def test_each_comparison_file_resolves_one_complete_experiment() -> None:
    vas = load_compare_config(CONFIGS / "compare_vas.yaml")
    text_otm = load_compare_config(CONFIGS / "text_compare_otm_s74.yaml")
    text_rl = load_compare_config(CONFIGS / "text_compare_rl_s74.yaml")
    assert (vas.preset, vas.timed, vas.parameters["epochs"]) == (
        "vas.paper_fullgrid", True, 30,
    )
    assert text_otm.parameters["quantile"] == 0.9
    assert text_rl.parameters["k_values"] == [1, 5, 10, 25, 50, 100]


@pytest.mark.parametrize(
    "name", ("compare_otm.yaml", "compare_otm_control.yaml", "compare_vas.yaml"),
)
def test_published_timing_configs_explicitly_target_cuda(name: str) -> None:
    path = CONFIGS / name
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["device"] == "cuda"
    assert load_compare_config(path).device == "cuda"


def test_every_descent_file_matches_frozen_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", "/data")
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", "/results")
    expected = json.loads((ROOT / "tests/fixtures/descent_presets.json").read_text())
    names = {
        "image.router_all_arms": "descent_router.yaml",
        "image.budget_sweep": "descent_budget_sweep.yaml",
        "image.adaptive_fine": "descent_adaptive.yaml",
        "image.adaptive_maxsim": "descent_adaptive_maxsim.yaml",
        "image.mechanism_arms": "descent_mechanisms.yaml",
        "image.direct_l2_control": "descent_controls.yaml",
        "image.tdm_paper": "descent_tdm_paper.yaml",
    }
    fields = tuple(next(iter(expected.values())))
    actual = {}
    for preset, name in names.items():
        resolved = config_to_dict(load_descent_config(CONFIGS / name))
        actual[preset] = {field: resolved[field] for field in fields}
    assert actual == expected


@pytest.mark.parametrize("name", ("canonical", "visited", "adaptive", "exhaustive"))
def test_every_rerank_file_resolves(name: str) -> None:
    config = load_rerank_config(CONFIGS / f"rerank_{name}.yaml")
    assert isinstance(config, RerankConfig)
    assert config.preset == f"paper.{name}"
    assert config.shortlist == 200
    assert config.visited_batch == 32
    assert config.gallery_residency == "device"
    assert config.allow_tf32 is False


def test_cpu_and_patchless_reranks_declare_streaming_residency() -> None:
    smoke = load_rerank_config(CONFIGS / "rerank_smoke.yaml")
    text = load_rerank_config(CONFIGS / "text_rerank_gallery_s74.yaml")
    assert smoke.gallery_residency == "streaming"
    assert text.gallery_residency == "streaming"


def test_rerank_gallery_residency_is_required_and_validated(tmp_path: Path) -> None:
    missing = _write_variant(
        tmp_path, CONFIGS / "rerank_canonical.yaml",
        lambda raw: raw.pop("gallery_residency"),
    )
    with pytest.raises(ConfigError, match="expected keys .*gallery_residency"):
        load_rerank_config(missing)
    invalid = _write_variant(
        tmp_path, CONFIGS / "rerank_canonical.yaml",
        lambda raw: raw.update({"gallery_residency": "automatic"}),
    )
    with pytest.raises(ConfigError, match="gallery_residency: expected one of"):
        load_rerank_config(invalid)


def test_unknown_rerank_universe_fails_before_loading_data(tmp_path: Path) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "rerank_canonical.yaml",
        lambda raw: raw.update({"candidate_universes": ["mixed"]}),
    )
    with pytest.raises(ConfigError, match="candidate_universes: expected registered names"):
        load_rerank_config(path)


def test_adaptive_rerank_requires_arms(tmp_path: Path) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "rerank_adaptive.yaml",
        lambda raw: raw.update({"arms": []}),
    )
    with pytest.raises(ConfigError, match="arms: expected names for visited replay"):
        load_rerank_config(path)


def test_rerank_record_sources_replace_the_visited_universe_token(tmp_path: Path) -> None:
    config = load_rerank_config(CONFIGS / "rerank_adaptive.yaml")
    assert config.candidate_universes == ()
    assert config.adaptive_records
    path = _write_variant(
        tmp_path, CONFIGS / "rerank_adaptive.yaml",
        lambda raw: raw.update({"adaptive_records": "", "candidate_universes": []}),
    )
    with pytest.raises(ConfigError, match="expected registered names or record sources"):
        load_rerank_config(path)


@pytest.mark.parametrize("value", ["../secrets", "/etc", "a/b", "..", ".", ""])
def test_a_dataset_may_not_escape_the_data_root(tmp_path: Path, value: str) -> None:
    """The dataset names one directory below the data root and nothing else."""
    from geodive.cache.config import load_cache_config

    recipe = tmp_path / "cache.yaml"
    recipe.write_text(
        "run_id: cache-image\noutput: caches/image\nmode: image\ndevice: cpu\n"
        "batch:\n  size: 8\n  workers: 0\n"
        "num_queries: 5000\nseed: 42\nmin_pixel_area: 300\n"
        "gallery_size: null\ntile_px: 256\ntag_vocab: null\n"
        f"dataset: {value!r}\nencoder: released/example.ckpt\n",
        encoding="ascii",
    )
    with pytest.raises(ConfigError, match="dataset"):
        load_cache_config(recipe)


def test_a_dataset_directory_other_than_dense20k_is_accepted(tmp_path: Path) -> None:
    """A caller may cache their own tiles from a sibling dataset directory."""
    from geodive.cache.config import load_cache_config

    recipe = tmp_path / "cache.yaml"
    recipe.write_text(
        "run_id: cache-image\noutput: caches/image\nmode: image\ndevice: cpu\n"
        "batch:\n  size: 8\n  workers: 0\n"
        "num_queries: 5000\nseed: 42\nmin_pixel_area: 300\n"
        "gallery_size: null\ntile_px: 256\ntag_vocab: null\n"
        "dataset: my_tiles\nencoder: released/example.ckpt\n",
        encoding="ascii",
    )
    assert load_cache_config(recipe).dataset == "my_tiles"


@pytest.mark.parametrize(
    "field",
    ("num_queries", "seed", "min_pixel_area", "gallery_size", "tile_px", "tag_vocab"),
)
def test_evalset_fields_must_be_declared_in_cache_yaml(
    tmp_path: Path, field: str,
) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "cache_image.yaml", lambda raw: raw.pop(field),
    )
    with pytest.raises(ConfigError, match=rf"config: expected keys .*'{field}'.*got missing"):
        load_cache_config(path)
