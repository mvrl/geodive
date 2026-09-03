"""Load and validate deterministic ZoomEye manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    """Serialize one value for stable artifact hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_json(value: Any) -> str:
    """Hash a canonical JSON value."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"jsonl.line: expected JSON at {line_number}, got invalid"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"jsonl.line: expected mapping at {line_number}, "
                    f"got {type(row).__name__}"
                )
            rows.append(row)
    return rows


def load_manifest(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a manifest and verify its ordered query digest."""
    records = _jsonl(path)
    if not records or records[0].get("record_type") != "manifest_header":
        raise ValueError("manifest.header: expected first header record, got missing")
    header, queries = records[0], records[1:]
    if any(row.get("record_type") != "query" for row in queries):
        raise ValueError("manifest.records: expected query records, got other record type")
    hashed = [
        {key: value for key, value in row.items() if key != "record_type"}
        for row in queries
    ]
    expected, actual = header.get("ordered_queries_sha256"), sha256_json(hashed)
    if expected != actual:
        raise ValueError(
            f"manifest.ordered_queries_sha256: expected {expected}, got {actual}"
        )
    if int(header.get("subset_size", -1)) != len(queries):
        raise ValueError(
            f"manifest.subset_size: expected {len(queries)}, "
            f"got {header.get('subset_size')}"
        )
    return header, queries


__all__ = ["canonical_json", "load_manifest", "sha256_json"]
