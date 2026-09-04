"""Read fixed and CSR visited-record artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from geodive.io import ArtifactInfo, atomic_write

# "arm" is the record column and remains part of the stable NPZ schema.
CANONICAL_COLUMNS = (
    "seed", "fold", "query", "site", "arm", "budget_pct", "requested_cap",
    "realized_cap", "reached", "rank",
)


def empty_rows() -> dict[str, list[Any]]:
    """Return mutable builders for every required canonical column."""
    return {
        "seed": [], "fold": [], "query": [], "site": [], "arm": [],
        "budget_pct": [], "requested_cap": [], "realized_cap": [],
        "reached": [], "rank": [],
    }


def append_visit(
    rows: dict[str, list[Any]], *, seed: int, fold: int, query: int, site: int,
    arm: int, budget_pct: float, requested_cap: int, visited: Sequence[int],
    retrieval: np.ndarray, target: int,
) -> None:
    """Append one traversal outcome to canonical column builders."""
    from geodive.descent.search import plain_rank

    reached, rank = plain_rank(retrieval, int(target), visited)
    rows["seed"].append(int(seed))
    rows["fold"].append(int(fold))
    rows["query"].append(int(query))
    rows["site"].append(int(site))
    rows["arm"].append(int(arm))
    rows["budget_pct"].append(float(budget_pct))
    rows["requested_cap"].append(int(requested_cap))
    rows["realized_cap"].append(len(visited))
    rows["reached"].append(reached)
    rows["rank"].append(rank)


def canonical_records(
    arms: Sequence[str], rows: Mapping[str, Sequence[Any]],
    visits: Sequence[Sequence[int]] | None = None,
) -> CanonicalRecords:
    """Freeze comparison row builders into the shared record schema."""
    return make_canonical_records(arms, rows, visits)


@dataclass(frozen=True)
class CapValue:
    """Represent a cap by count, percentage, or both."""

    count: int | None = None
    percent: float | None = None

    def __post_init__(self) -> None:
        if self.count is None and self.percent is None:
            raise ValueError("cap: expected count or percent, got neither")
        if self.count is not None and self.count < 0:
            raise ValueError(f"cap.count: expected non-negative integer, got {self.count}")


@dataclass(frozen=True)
class CanonicalRecord:
    """Expose the row-wise compatibility view used for external record formats."""

    query_id: int
    site_id: int
    seed: int
    fold: int | None
    method: str
    requested_cap: CapValue | None
    realized_cap: CapValue | None
    visits: tuple[int, ...] = ()
    targets: Mapping[str, Any] = field(default_factory=dict)
    metrics: Mapping[str, Any] = field(default_factory=dict)
    timing: Mapping[str, float] = field(default_factory=dict)
    status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        """Return the at-most-twelve-key serialized view."""
        def cap(value: CapValue | None) -> dict[str, int | float | None] | None:
            return None if value is None else {"count": value.count, "percent": value.percent}

        return {
            "query_id": self.query_id,
            "site_id": self.site_id,
            "seed": self.seed,
            "fold": self.fold,
            "method": self.method,
            "requested_cap": cap(self.requested_cap),
            "realized_cap": cap(self.realized_cap),
            "visits": list(self.visits),
            "targets": dict(self.targets),
            "metrics": dict(self.metrics),
            "timing": dict(self.timing),
            "status": self.status,
        }


@dataclass(frozen=True)
class ExternalRecordView:
    """Pair an imported row with diagnostic source-format names and aliases."""

    record: CanonicalRecord
    source_schema: str
    aliases: Mapping[str, Any]


@dataclass(frozen=True)
class CSRVisits:
    """Store variable-length visit sequences in CSR form."""

    nodes: np.ndarray
    offsets: np.ndarray

    def __post_init__(self) -> None:
        nodes = np.asarray(self.nodes)
        offsets = np.asarray(self.offsets)
        if nodes.ndim != 1:
            raise ValueError(f"nodes: expected one-dimensional array, got {nodes.ndim} dimensions")
        if offsets.ndim != 1 or len(offsets) == 0:
            raise ValueError(f"offsets: expected non-empty one-dimensional array, got shape {offsets.shape}")
        if offsets[0] != 0 or offsets[-1] != len(nodes):
            raise ValueError(f"offsets: expected endpoints 0 and {len(nodes)}, got {offsets[[0, -1]].tolist()}")
        if np.any(np.diff(offsets) < 0):
            raise ValueError("offsets: expected non-decreasing values, got descending step")

    def unpack(self) -> tuple[tuple[int, ...], ...]:
        """Expand CSR storage into immutable visit sequences."""
        return tuple(
            tuple(int(value) for value in self.nodes[self.offsets[i] : self.offsets[i + 1]])
            for i in range(len(self.offsets) - 1)
        )

    def row(self, index: int, limit: int | None = None) -> np.ndarray:
        """Return one read-only visit row or an exact prefix."""
        if not 0 <= int(index) < len(self.offsets) - 1:
            raise ValueError(f"visit index: expected value in [0, {len(self.offsets) - 1}), got {index}")
        start, stop = int(self.offsets[index]), int(self.offsets[index + 1])
        if limit is not None:
            if not 0 < int(limit) <= stop - start:
                raise ValueError(f"visit limit: expected value in [1, {stop - start}], got {limit}")
            stop = start + int(limit)
        view = np.asarray(self.nodes[start:stop], dtype=np.int64)
        view.flags.writeable = False
        return view


@dataclass(frozen=True)
class CanonicalRecords:
    """Store the columnar NPZ records used by descent, comparisons, and reranking."""

    arms: tuple[str, ...]
    columns: Mapping[str, np.ndarray]
    visits: CSRVisits | None = None

    def __post_init__(self) -> None:
        missing = sorted(set(CANONICAL_COLUMNS).difference(self.columns))
        if missing:
            raise ValueError(f"columns: expected {list(CANONICAL_COLUMNS)}, got missing {missing}")
        lengths = {key: len(np.asarray(value)) for key, value in self.columns.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"columns: expected equal lengths, got {lengths}")
        count = next(iter(lengths.values()))
        for key in self.columns:
            if np.asarray(self.columns[key]).ndim != 1:
                raise ValueError(f"columns.{key}: expected one-dimensional array, got {np.asarray(self.columns[key]).shape}")
        arm = np.asarray(self.columns["arm"])
        if np.any((arm < 0) | (arm >= len(self.arms))):
            raise ValueError(f"columns.arm: expected indices in [0, {len(self.arms)}), got invalid values")
        if self.visits is not None:
            if len(self.visits.offsets) != count + 1:
                raise ValueError(f"visits: expected {count} sequences, got {len(self.visits.offsets) - 1}")
            realized = np.asarray(self.columns["realized_cap"], dtype=np.int64)
            visit_lengths = np.diff(self.visits.offsets)
            mismatches = np.flatnonzero(realized != visit_lengths)
            if len(mismatches):
                raise ValueError(
                    f"columns.realized_cap: expected CSR row lengths, got mismatches at rows {mismatches[:5].tolist()}"
                )
        adaptive = ~np.isfinite(np.asarray(self.columns["budget_pct"], dtype=np.float64))
        if np.any(adaptive):
            if "tau" not in self.columns:
                raise ValueError("columns.tau: expected finite values for adaptive rows, got missing")
            tau = np.asarray(self.columns["tau"], dtype=np.float64)
            if np.any(~np.isfinite(tau[adaptive])):
                raise ValueError("columns.tau: expected finite values for adaptive rows, got non-finite values")

    def __len__(self) -> int:
        return len(np.asarray(self.columns["query"]))

    def method(self, index: int) -> str:
        """Return the decoded arm name for one record."""
        return self.arms[int(np.asarray(self.columns["arm"])[index])]

    def payload(self) -> dict[str, np.ndarray]:
        """Return the stable NPZ payload."""
        payload = {
            "record_schema": np.asarray(["geodive_records_v1"]),
            "arms": np.asarray(self.arms),
            **{key: np.asarray(value) for key, value in self.columns.items()},
        }
        if self.visits is not None:
            payload["visited_nodes"] = self.visits.nodes
            payload["visited_offsets"] = self.visits.offsets
        return payload


def make_canonical_records(
    arms: Sequence[str],
    columns: Mapping[str, Sequence[Any] | np.ndarray],
    visits: Sequence[Sequence[int]] | None = None,
) -> CanonicalRecords:
    """Normalize record columns to compact stable dtypes."""
    dtypes = {
        "seed": np.int16, "fold": np.int8, "query": np.int32, "site": np.int32,
        "arm": np.int16, "budget_pct": np.float64, "requested_cap": np.int32,
        "realized_cap": np.int32, "reached": np.int8, "rank": np.int32,
        "tau": np.float64,
    }
    normalized = {
        key: np.asarray(value, dtype=dtypes.get(key)) for key, value in columns.items()
    }
    packed = None if visits is None else pack_visits(visits)
    return CanonicalRecords(tuple(str(value) for value in arms), normalized, packed)


def read_canonical_records(path: str | Path) -> CanonicalRecords:
    """Read and validate the current canonical records schema."""
    with np.load(Path(path), allow_pickle=False) as archive:
        if "record_schema" not in archive.files:
            raise ValueError(f"record_schema: expected geodive_records_v1, got missing in {path}")
        schema = _decode_scalar(np.asarray(archive["record_schema"])[0])
        if schema != "geodive_records_v1":
            raise ValueError(f"record_schema: expected geodive_records_v1, got {schema}")
        arms = tuple(_decode_scalar(value) for value in np.asarray(archive["arms"]))
        columns = {
            key: np.asarray(archive[key])
            for key in archive.files
            if key not in {"record_schema", "arms", "visited_nodes", "visited_offsets"}
        }
        visits = None
        if "visited_nodes" in archive.files or "visited_offsets" in archive.files:
            visits = CSRVisits(np.asarray(archive["visited_nodes"]), np.asarray(archive["visited_offsets"]))
    return CanonicalRecords(arms, columns, visits)


def _external_visited_records(path: Path) -> CanonicalRecords:
    required = {"arms", "seed", "query", "site", "arm", "reached", "rank"}
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"records: expected visited scalar fields, got missing {missing}")
        budget_key = "pct" if "pct" in archive.files else "budget_pct"
        if budget_key not in archive.files:
            raise ValueError("budget_pct: expected pct or budget_pct column, got neither")
        if "visited_nodes" not in archive.files or "visited_offsets" not in archive.files:
            raise ValueError("visits: expected visited_nodes and visited_offsets, got missing CSR")
        arms = tuple(_decode_scalar(value) for value in np.asarray(archive["arms"]))
        query = np.asarray(archive["query"])
        count = len(query)
        visits = CSRVisits(np.asarray(archive["visited_nodes"]), np.asarray(archive["visited_offsets"]))
        if len(visits.offsets) != count + 1:
            raise ValueError(f"visits: expected {count} CSR rows, got {len(visits.offsets) - 1}")
        caps = np.diff(visits.offsets)
        requested = (
            np.asarray(archive["requested_cap"])
            if "requested_cap" in archive.files else np.full(count, -1)
        )
        columns = {
            "seed": np.asarray(archive["seed"]),
            "fold": np.asarray(archive["fold"]) if "fold" in archive.files else np.full(count, -1),
            "query": query,
            "site": np.asarray(archive["site"]),
            "arm": np.asarray(archive["arm"]),
            "budget_pct": np.asarray(archive[budget_key]),
            "requested_cap": requested,
            "realized_cap": caps,
            "reached": np.asarray(archive["reached"]),
            "rank": np.asarray(archive["rank"]),
            "tau": np.asarray(archive["tau"]) if "tau" in archive.files else np.full(count, np.nan),
        }
    normalized = make_canonical_records(arms, columns)
    return CanonicalRecords(normalized.arms, normalized.columns, visits)


def read_visited_records(path: str | Path) -> CanonicalRecords:
    """Read canonical or external columnar records and require CSR visits."""
    source = Path(path)
    with np.load(source, allow_pickle=False) as archive:
        current = "record_schema" in archive.files
    records = read_canonical_records(source) if current else _external_visited_records(source)
    if records.visits is None:
        raise ValueError(f"visits: expected CSR records, got none in {source}")
    return records


def write_canonical_records(
    path: str | Path, records: CanonicalRecords, *, mode: str = "error"
) -> ArtifactInfo:
    """Atomically write canonical scalar records and optional CSR visits."""
    return atomic_write(path, records.payload(), kind="npz", mode=mode)


def pack_visits(visits: Sequence[Sequence[int]]) -> CSRVisits:
    """Pack visit sequences into int32 nodes and int64 offsets."""
    arrays: list[np.ndarray] = []
    lengths = np.empty(len(visits), dtype=np.int64)
    for index, values in enumerate(visits):
        array = np.asarray(values)
        if array.ndim != 1:
            raise ValueError(f"visits[{index}]: expected one-dimensional values, got {array.ndim} dimensions")
        arrays.append(array.astype(np.int32, copy=False))
        lengths[index] = len(array)
    offsets = np.empty(len(visits) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    nodes = np.concatenate(arrays) if arrays else np.empty(0, dtype=np.int32)
    return CSRVisits(nodes=nodes, offsets=offsets)


def _decode_scalar(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _method(arrays: Mapping[str, np.ndarray], index: int) -> str:
    value = arrays["arm"][index]
    if np.issubdtype(np.asarray(value).dtype, np.integer):
        arm_index = int(value)
        arms = arrays.get("arms")
        if arms is None or not 0 <= arm_index < len(arms):
            raise ValueError(f"arm: expected index into arms, got {arm_index}")
        return _decode_scalar(arms[arm_index])
    return _decode_scalar(value)


def _detect_schema(keys: set[str]) -> str:
    if {"stop_k", "tau_index", "encode_pct", "plain_rank", "maxsim_rank"} <= keys:
        return "adaptive_maxsim"
    if {"budget_index", "actual_pct", "encoded_tile_count", "maxsim_rank"} <= keys:
        return "budget_sweep"
    if {"enc", "margin", "rank"} <= keys and "pct" not in keys:
        return "cv_adaptive"
    if {"pct", "arm", "rank"} <= keys:
        return "distributional_descent"
    raise ValueError(f"records: expected supported external schema, got keys {sorted(keys)}")


def _record_count(arrays: Mapping[str, np.ndarray]) -> int:
    ignored = {"arms", "stop_ks", "visited_nodes", "visited_offsets"}
    lengths = {key: len(value) for key, value in arrays.items() if key not in ignored}
    if not lengths:
        raise ValueError("records: expected record columns, got none")
    if len(set(lengths.values())) != 1:
        raise ValueError(f"records: expected equal column lengths, got {lengths}")
    return next(iter(lengths.values()))


def _visits(arrays: Mapping[str, np.ndarray], count: int) -> tuple[tuple[int, ...], ...]:
    if "visited_nodes" not in arrays and "visited_offsets" not in arrays:
        return tuple(() for _ in range(count))
    if "visited_nodes" not in arrays or "visited_offsets" not in arrays:
        raise ValueError("visits: expected nodes and offsets together, got incomplete CSR")
    unpacked = CSRVisits(arrays["visited_nodes"], arrays["visited_offsets"]).unpack()
    if len(unpacked) != count:
        raise ValueError(f"visits: expected {count} sequences, got {len(unpacked)}")
    return unpacked


def _common(arrays: Mapping[str, np.ndarray], index: int) -> dict[str, Any]:
    return {
        "query_id": int(arrays["query"][index]),
        "site_id": int(arrays["site"][index]),
        "seed": int(arrays["seed"][index]),
        "fold": int(arrays["fold"][index]) if "fold" in arrays else None,
        "method": _method(arrays, index),
    }


def _distributional(arrays: Mapping[str, np.ndarray], index: int, visits: tuple[int, ...]) -> ExternalRecordView:
    pct = float(arrays["pct"][index])
    realized_count = len(visits) if visits else None
    record = CanonicalRecord(
        **_common(arrays, index),
        requested_cap=CapValue(percent=pct),
        realized_cap=CapValue(count=realized_count, percent=pct),
        visits=visits,
        metrics={"reached": bool(arrays["reached"][index]), "rank": int(arrays["rank"][index])},
    )
    return ExternalRecordView(record, "distributional_descent", {"pct": pct, "arm": int(arrays["arm"][index])})


def _budget(arrays: Mapping[str, np.ndarray], index: int, visits: tuple[int, ...]) -> ExternalRecordView:
    pct = float(arrays["pct"][index])
    actual = float(arrays["actual_pct"][index])
    count = int(arrays["encoded_tile_count"][index])
    metrics = {
        "reached": bool(arrays["reached"][index]),
        "rank": int(arrays["rank"][index]),
        "maxsim_rank": int(arrays["maxsim_rank"][index]),
        "exhaustive_cosine_rank": int(arrays["exhaustive_cosine_rank"][index]),
    }
    aliases = {key: arrays[key][index].item() for key in ("budget_index", "pct", "actual_pct")}
    record = CanonicalRecord(
        **_common(arrays, index),
        requested_cap=CapValue(count=count, percent=pct),
        realized_cap=CapValue(count=count, percent=actual),
        visits=visits,
        metrics=metrics,
    )
    return ExternalRecordView(record, "budget_sweep", aliases)


def _cv_adaptive(arrays: Mapping[str, np.ndarray], index: int, visits: tuple[int, ...]) -> ExternalRecordView:
    count = int(arrays["enc"][index])
    margin = float(arrays["margin"][index])
    metrics = {
        "reached": bool(arrays["reached"][index]),
        "rank": int(arrays["rank"][index]),
        "margin": margin,
    }
    record = CanonicalRecord(
        **_common(arrays, index),
        requested_cap=None,
        realized_cap=CapValue(count=count),
        visits=visits,
        metrics=metrics,
    )
    return ExternalRecordView(record, "cv_adaptive", {"enc": count, "margin": margin})


def _adaptive_maxsim(arrays: Mapping[str, np.ndarray], index: int, visits: tuple[int, ...]) -> ExternalRecordView:
    count = int(arrays["enc"][index])
    pct = float(arrays["encode_pct"][index])
    aliases = {
        key: arrays[key][index].item()
        for key in ("enc", "encode_pct", "margin", "tau_index", "stop_k", "plain_rank", "maxsim_rank")
    }
    metrics = {
        "reached": bool(arrays["reached"][index]),
        "plain_rank": int(arrays["plain_rank"][index]),
        "maxsim_rank": int(arrays["maxsim_rank"][index]),
        "exhaustive_cosine_rank": int(arrays["exhaustive_cosine_rank"][index]),
        "margin": float(arrays["margin"][index]),
        "stop_k": int(arrays["stop_k"][index]),
    }
    record = CanonicalRecord(
        **_common(arrays, index),
        requested_cap=None,
        realized_cap=CapValue(count=count, percent=pct),
        visits=visits,
        metrics=metrics,
    )
    return ExternalRecordView(record, "adaptive_maxsim", aliases)


_READERS = {
    "distributional_descent": _distributional,
    "budget_sweep": _budget,
    "cv_adaptive": _cv_adaptive,
    "adaptive_maxsim": _adaptive_maxsim,
}


def read_external_npz(path: str | Path) -> tuple[ExternalRecordView, ...]:
    """Read one supported external NPZ schema into canonical record views."""
    with np.load(Path(path), allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    schema = _detect_schema(set(arrays))
    count = _record_count(arrays)
    visits = _visits(arrays, count)
    reader = _READERS[schema]
    return tuple(reader(arrays, index, visits[index]) for index in range(count))
