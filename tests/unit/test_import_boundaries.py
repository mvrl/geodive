"""Test lightweight package facades in fresh Python interpreters."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "geodive",
        "geodive.data",
        "geodive.data.evalset",
        "geodive.data.crops",
        "geodive.cache.image",
        "geodive.cache.schema",
        "geodive.bounds.runner",
    ],
)
def test_import_does_not_load_lightning(module: str) -> None:
    code = f"import sys; import {module}; print('lightning' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "False"


def test_bound_config_import_loads_neither_lightning_nor_torch() -> None:
    code = (
        "import sys; import geodive.bounds.config; "
        "print('lightning' in sys.modules, 'torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "False False"


def test_compatibility_helpers_are_identical() -> None:
    import geodive
    import geodive.records
    from geodive.data import crops, instances

    assert geodive.CanonicalRecords is geodive.records.CanonicalRecords
    assert instances.image_to_rgb is crops.image_to_rgb
    assert instances._read_metadata is instances.read_instance_metadata
