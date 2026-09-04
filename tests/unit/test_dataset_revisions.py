"""Test immutable or explicitly unavailable dataset revisions."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from geodive.adapter.config import DatasetRefs
from geodive.cache.config import DataConfig, load_cache_config
from geodive.data.runner import execute

ROOT = Path(__file__).parents[2]
COMMIT = "48546236010aadd582471478cc48e60a0c7164e7"


def _config(tmp_path: Path, revision: str | None) -> DataConfig:
    data_root = Path(os.environ["GEODIVE_DATA_ROOT"])
    metadata = data_root / "instances.npz"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        metadata,
        pixel_area_at_anchor=np.asarray([1]),
        anchor_zoom=np.asarray([1]),
        anchor_x=np.asarray([0]),
        anchor_y=np.asarray([0]),
        bbox_px=np.asarray([[0, 0, 1, 1]], dtype=np.float32),
    )
    return DataConfig(
        run_id="test",
        run_seed=0,
        device="cpu",
        output=str(tmp_path / "data.json"),
        mode="validate",
        datasets=DatasetRefs(
            git10m_id="dcher95/git10m",
            git10m_revision=revision,
            dense20k_id="dcher95/global-dense-satellite",
            dense20k_revision=COMMIT,
            instance_metadata=str(metadata),
        ),
    )


def test_shipped_dataset_revisions_are_resolved_or_null() -> None:
    config = load_cache_config(ROOT / "run/configs/data_validate.yaml")
    assert isinstance(config, DataConfig)
    assert config.datasets.dense20k_revision == COMMIT
    assert config.datasets.git10m_revision is None


def test_pinned_revision_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError,
        match="datasets.git10m_revision: expected a 40-character lowercase hexadecimal commit or null",
    ):
        execute(_config(tmp_path, "pinned"), "error")


@pytest.mark.parametrize("revision", [COMMIT, None])
def test_commit_or_null_revision_is_accepted(tmp_path: Path, revision: str | None) -> None:
    execute(_config(tmp_path, revision), "error")
    assert (tmp_path / "data.json").is_file()
