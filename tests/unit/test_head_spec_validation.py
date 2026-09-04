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


def test_head_spec_expansion_preserves_registered_order() -> None:
    assert expand_head_spec("image.all") == IMAGE_HEADS
    assert expand_head_spec("sizeaware") == ("sizeaware",)


def test_fit_config_rejects_unknown_head_before_runtime(tmp_path: Path) -> None:
    raw = yaml.safe_load((CONFIGS / "fit_smoke.yaml").read_text(encoding="utf-8"))
    raw["head_spec"] = "sizeawar"
    path = tmp_path / "fit_smoke.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError) as error:
        load_fit_config(path)
    assert "image.all" in str(error.value)
    assert "sizeaware" in str(error.value)
