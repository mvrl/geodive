"""Test early bound-head name and group validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from geodive.bounds.config import load_fit_config
from geodive.bounds.registry import expand_head_spec
from geodive.config import ConfigError

ROOT = Path(__file__).parents[2]
CONFIGS = ROOT / "run/configs"
IMAGE_HEADS = (
    "tdm",
    "variance_fixedk",
    "zoomaware",
    "direct_pinball",
    "sizeaware",
    "sizezoom",
    "direct_l2",
    "direct_trapezoid",
)


def _write_variant(tmp_path: Path, source: Path, update) -> Path:
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    update(raw)
    path = tmp_path / source.name
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_head_spec_expansion_preserves_registered_order() -> None:
    assert expand_head_spec("image.all") == IMAGE_HEADS
    assert expand_head_spec("sizeaware") == ("sizeaware",)


def test_fit_config_rejects_unknown_head_before_runtime(tmp_path: Path) -> None:
    path = _write_variant(
        tmp_path,
        CONFIGS / "fit_smoke.yaml",
        lambda raw: raw.update({"head_spec": "sizeawar"}),
    )
    with pytest.raises(ConfigError) as error:
        load_fit_config(path)
    assert "image.all" in str(error.value)
    assert "sizeaware" in str(error.value)


@pytest.mark.parametrize(
    "name", ["fit_image.yaml", "fit_all_smoke.yaml", "fit_smoke.yaml"]
)
def test_shipped_fit_head_specs_load(name: str) -> None:
    assert load_fit_config(CONFIGS / name).head_spec in {"image.all", "sizeaware"}
