"""Test safe artifact loading and normalized validation failures."""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from geodive.io import (
    TORCH_NUMPY_DTYPES,
    atomic_write,
    load_torch_artifact,
    validate_artifact,
)


def test_torch_numpy_dtype_payload_round_trip(tmp_path: Path) -> None:
    arrays = {
        name: np.asarray([0, 1], dtype=np.dtype(name))
        for name in TORCH_NUMPY_DTYPES
    }
    payload = {"arrays": arrays, "nested": {"items": [arrays["float32"], {"ok": True}]}}
    path = tmp_path / "numpy-dtypes.pt"
    info = atomic_write(path, payload, kind="torch")
    loaded = load_torch_artifact(path)
    assert info.written and info.kind == "torch"
    assert list(loaded["nested"]["items"][0]) == [0.0, 1.0]
    assert loaded["nested"]["items"][1] == {"ok": True}
    for name, expected in arrays.items():
        assert loaded["arrays"][name].dtype == expected.dtype
        np.testing.assert_array_equal(loaded["arrays"][name], expected)


def test_corrupt_torch_artifact_uses_house_error(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.pt"
    torch.save({"value": torch.tensor([1])}, path)
    with zipfile.ZipFile(path) as source:
        members = {name: source.read(name) for name in source.namelist()}
    pickle_name = next(name for name in members if name.endswith("/data.pkl"))
    members[pickle_name] = b"\xff" + members[pickle_name][1:]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as target:
        for name, contents in members.items():
            target.writestr(name, contents)
    with pytest.raises(ValueError, match=f"path: expected valid torch artifact, got {path}") as error:
        validate_artifact(path, "torch")
    assert isinstance(error.value.__cause__, pickle.UnpicklingError)


@pytest.mark.parametrize(
    ("kind", "contents"),
    [("npz", b"PK\x03\x04broken zip payload"), ("parquet", b"broken parquet payload")],
)
def test_corrupt_archive_artifacts_use_house_error(
    tmp_path: Path, kind: str, contents: bytes
) -> None:
    path = tmp_path / f"corrupt.{kind}"
    path.write_bytes(contents)
    with pytest.raises(ValueError, match=f"path: expected valid {kind} artifact, got {path}"):
        validate_artifact(path, kind)
