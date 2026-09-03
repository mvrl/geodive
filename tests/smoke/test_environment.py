"""Smoke-test imports provided by the locked environment."""

from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "geodive",
        "geodive.cli",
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
        "geodive.logging",
        "geodive.protocol",
        "geodive.records",
        "geodive.rng",
        "geodive.metrics",
        "geodive.search",
        "geodive.timing",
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
        "aiohttp",
        "matplotlib",
        "faiss",
    ],
)
def test_locked_imports(module: str) -> None:
    assert importlib.import_module(module) is not None
