"""Read and atomically write validated per-fold head bundles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from geodive.bounds.registry import HEAD_SPECS, get_head_spec
from geodive.io import ArtifactInfo, atomic_write, load_torch_artifact

BUNDLE_SCHEMA_VERSION = 2
_RECORD_FIELDS = {
    "arm", "seed", "fold", "hparams", "state_dict", "train_q", "val_q", "test_q",
}


@dataclass(frozen=True)
class HeadRecord:
    """Store one fitted head and its exact fold ownership."""

    arm: str
    seed: int
    fold: int
    hparams: Mapping[str, Any]
    state_dict: Mapping[str, torch.Tensor]
    train_q: np.ndarray
    val_q: np.ndarray
    test_q: np.ndarray
    fit_metrics: Mapping[str, Any] | None = None

    def as_payload(self) -> dict[str, Any]:
        """Return a torch-serializable record with detached CPU state."""
        payload = {
            "arm": self.arm,
            "seed": int(self.seed),
            "fold": int(self.fold),
            "hparams": dict(self.hparams),
            "state_dict": {
                key: value.detach().cpu().clone() for key, value in self.state_dict.items()
            },
            "train_q": np.asarray(self.train_q, dtype=np.int64),
            "val_q": np.asarray(self.val_q, dtype=np.int64),
            "test_q": np.asarray(self.test_q, dtype=np.int64),
        }
        if self.fit_metrics is not None:
            payload["fit_metrics"] = dict(self.fit_metrics)
        return payload


@dataclass(frozen=True)
class HeadBundle:
    """Expose normalized bundle identities and per-fold records."""

    schema_version: int
    cache_identity: Mapping[str, Any]
    config_identity: Mapping[str, Any]
    head_specs: Mapping[str, Mapping[str, Any]]
    heads: tuple[HeadRecord, ...]

    def select(self, arm: str, seed: int, fold: int) -> HeadRecord:
        """Return the unique record for an arm, seed, and fold key."""
        matches = [
            record for record in self.heads
            if record.arm == arm and record.seed == int(seed) and record.fold == int(fold)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"head: expected one {arm}/{seed}/{fold} record, got {len(matches)}"
            )
        return matches[0]


def make_head_record(
    arm: str,
    seed: int,
    fold: int,
    module: nn.Module,
    *,
    train_q: np.ndarray,
    val_q: np.ndarray,
    test_q: np.ndarray,
    fit_metrics: Mapping[str, Any] | None = None,
) -> HeadRecord:
    """Build one detached record from a fitted module and split arrays."""
    if not hasattr(module, "hparams"):
        raise ValueError(f"module: expected hparams attribute, got {type(module).__name__}")
    return HeadRecord(
        arm=str(arm),
        seed=int(seed),
        fold=int(fold),
        hparams=MappingProxyType(dict(module.hparams)),
        state_dict=MappingProxyType({
            key: value.detach().cpu().clone() for key, value in module.state_dict().items()
        }),
        train_q=np.asarray(train_q, dtype=np.int64),
        val_q=np.asarray(val_q, dtype=np.int64),
        test_q=np.asarray(test_q, dtype=np.int64),
        fit_metrics=None if fit_metrics is None else MappingProxyType(dict(fit_metrics)),
    )


def _record_from_payload(payload: Mapping[str, Any], index: int) -> HeadRecord:
    missing = sorted(_RECORD_FIELDS - set(payload))
    if missing:
        raise ValueError(f"heads[{index}]: expected fields {_RECORD_FIELDS}, got missing {missing}")
    state = payload["state_dict"]
    if not isinstance(state, Mapping) or not all(torch.is_tensor(value) for value in state.values()):
        raise ValueError(f"heads[{index}].state_dict: expected tensor mapping, got invalid")
    arrays = {
        name: np.asarray(payload[name], dtype=np.int64) for name in ("train_q", "val_q", "test_q")
    }
    if any(values.ndim != 1 for values in arrays.values()):
        shapes = {name: values.shape for name, values in arrays.items()}
        raise ValueError(f"heads[{index}].splits: expected one-dimensional arrays, got {shapes}")
    return HeadRecord(
        arm=str(payload["arm"]), seed=int(payload["seed"]), fold=int(payload["fold"]),
        hparams=MappingProxyType(dict(payload["hparams"])),
        state_dict=MappingProxyType(dict(state)),
        train_q=arrays["train_q"], val_q=arrays["val_q"], test_q=arrays["test_q"],
        fit_metrics=(None if "fit_metrics" not in payload
                     else MappingProxyType(dict(payload["fit_metrics"]))),
    )


def _schema_one_identities(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cache_keys = ("cache_stem", "patch_cache", "dataset", "n_nodes", "n_queries")
    config_keys = ("k", "seeds", "val_frac", "epochs", "pin_quantile")
    cache = {key: payload[key] for key in cache_keys if key in payload}
    config = {key: payload[key] for key in config_keys if key in payload}
    return cache, config


def _infer_specs(records: Sequence[HeadRecord]) -> dict[str, Mapping[str, Any]]:
    identities: dict[str, Mapping[str, Any]] = {}
    for record in records:
        if record.arm in HEAD_SPECS:
            identities[record.arm] = MappingProxyType(get_head_spec(record.arm).as_dict())
    return identities


def read_head_bundle(
    path: str | Path,
    *,
    expected_nodes: int | None = None,
    expected_queries: int | None = None,
) -> HeadBundle:
    """Read schema-one or schema-two bundles into a common record view."""
    payload = load_torch_artifact(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"bundle: expected mapping, got {type(payload).__name__}")
    schema = int(payload.get("schema_version", -1))
    if schema not in {1, BUNDLE_SCHEMA_VERSION}:
        raise ValueError(f"schema_version: expected 1 or {BUNDLE_SCHEMA_VERSION}, got {schema}")
    heads_value = payload.get("heads")
    if not isinstance(heads_value, Sequence):
        raise ValueError(f"heads: expected sequence, got {type(heads_value).__name__}")
    records = tuple(_record_from_payload(value, index) for index, value in enumerate(heads_value))
    keys = [(record.arm, record.seed, record.fold) for record in records]
    if len(keys) != len(set(keys)):
        duplicates = sorted(key for key in set(keys) if keys.count(key) > 1)
        raise ValueError(f"heads: expected unique arm-seed-fold records, got {duplicates}")
    if schema == 1:
        cache, config = _schema_one_identities(payload)
        specs = _infer_specs(records)
    else:
        specs_value = payload.get("head_specs")
        if not isinstance(specs_value, Mapping) or not specs_value:
            raise ValueError(
                f"head_specs: expected non-empty mapping, got {specs_value!r}"
            )
        cache = dict(payload.get("cache_identity", {}))
        config = dict(payload.get("config_identity", {}))
        specs = dict(specs_value)
    _validate_expected_identity(cache, expected_nodes, expected_queries)
    return HeadBundle(
        schema_version=schema,
        cache_identity=MappingProxyType(cache),
        config_identity=MappingProxyType(config),
        head_specs=MappingProxyType(specs),
        heads=records,
    )


def _validate_expected_identity(
    cache: Mapping[str, Any], expected_nodes: int | None, expected_queries: int | None
) -> None:
    for key, expected in (("n_nodes", expected_nodes), ("n_queries", expected_queries)):
        if expected is not None and int(cache.get(key, -1)) != int(expected):
            raise ValueError(f"cache_identity.{key}: expected {expected}, got {cache.get(key)}")


def write_head_bundle(
    path: str | Path,
    records: Sequence[HeadRecord],
    *,
    cache_identity: Mapping[str, Any],
    config_identity: Mapping[str, Any],
    mode: str = "error",
) -> ArtifactInfo:
    """Atomically write a schema-two bundle with registry and input identities."""
    if not records:
        raise ValueError("records: expected at least one head, got empty")
    keys = [(record.arm, record.seed, record.fold) for record in records]
    if len(keys) != len(set(keys)):
        duplicates = sorted(key for key in set(keys) if keys.count(key) > 1)
        raise ValueError(f"records: expected unique arm-seed-fold keys, got {duplicates}")
    unknown = sorted({record.arm for record in records} - set(HEAD_SPECS))
    if unknown:
        raise ValueError(f"records.arm: expected registered names, got {unknown}")
    specs = {
        arm: get_head_spec(arm).as_dict() for arm in sorted({record.arm for record in records})
    }
    payload = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "cache_identity": dict(cache_identity),
        "config_identity": dict(config_identity),
        "head_specs": specs,
        "heads": [record.as_payload() for record in records],
    }
    return atomic_write(path, payload, kind="torch", mode=mode)


def restore_head(record: HeadRecord, *, device: str = "cpu") -> nn.Module:
    """Rebuild a registered head and strictly restore one fold state."""
    spec = get_head_spec(record.arm)
    hparams = dict(record.hparams)
    if "dim" not in hparams:
        raise ValueError(f"hparams.dim: expected integer, got missing for {record.arm}")
    if record.arm == "sizezoom":
        feature = hparams.pop("feature", "both")
        if feature != "both":
            raise ValueError(f"hparams.feature: expected both, got {feature!r}")
    module = spec.create(int(hparams.pop("dim")), **hparams)
    module.load_state_dict(dict(record.state_dict), strict=True)
    return module.eval().to(device)


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "HeadBundle",
    "HeadRecord",
    "make_head_record",
    "read_head_bundle",
    "restore_head",
    "write_head_bundle",
]
