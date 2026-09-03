"""Smoke-test imports provided by the locked environment."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "geodive",
        "geodive.script",
        "geodive.adapter.runner",
        "geodive.adapter.checkpoint",
        "geodive.adapter.encoders",
        "geodive.adapter.lora",
        "geodive.adapter.losses",
        "geodive.adapter.model",
        "geodive.adapter.openclip_lora",
        "geodive.adapter.text_train",
        "geodive.adapter.train",
        "geodive.cache.image",
        "geodive.cache.patches",
        "geodive.cache.schema",
        "geodive.cache.subset",
        "geodive.cache.text",
        "geodive.bounds.bundle",
        "geodive.bounds.calibration",
        "geodive.bounds.fit",
        "geodive.bounds.heads",
        "geodive.bounds.registry",
        "geodive.bounds.targets",
        "geodive.config",
        "geodive.costs",
        "geodive.io",
        "geodive.protocol",
        "geodive.records",
        "geodive.rng",
        "geodive.metrics",
        "geodive.search",
        "geodive.tree",
        "geodive.data.crops",
        "geodive.data.caption_prompt",
        "geodive.data.captions",
        "geodive.data.evalset",
        "geodive.data.instances",
        "geodive.data.text_context",
        "geodive.reports.text",
        "geodive.text_config",
        "numpy",
        "yaml",
        "torch",
    ],
)
def test_locked_imports(module: str) -> None:
    assert importlib.import_module(module) is not None


@pytest.mark.parametrize("module", ["aiohttp", "matplotlib", "faiss", "open_clip"])
def test_optional_imports_when_installed(module: str) -> None:
    pytest.importorskip(module)


def test_eval_script_import_does_not_require_figure_extra() -> None:
    code = """
import importlib.abc
import sys

class BlockFigures(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "matplotlib" or fullname.startswith("matplotlib."):
            raise ImportError("blocked optional figure dependency")
        return None

sys.meta_path.insert(0, BlockFigures())
import eval.cache
"""
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
