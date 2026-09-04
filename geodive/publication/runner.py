"""Build aggregate tables and publication manifests."""

from __future__ import annotations

from geodive.publication.config import ReportConfig
from geodive.text_config import TextReportConfig


def execute(config, mode: str) -> None:
    if isinstance(config, TextReportConfig):
        from geodive.publication.text import aggregate_rlp_text
        aggregate_rlp_text(config, mode)
        return
    if not isinstance(config, ReportConfig):
        raise NotImplementedError(f"report config: expected report schema, got {type(config).__name__}")
    from geodive.publication.aggregates import build_inputs
    from geodive.publication.aggregates import required_source_paths
    from geodive.publication.provenance import build_provenance
    from geodive.publication.publish import build_ledgers, build_manifest
    from geodive.publication.tables import emit_tables
    missing = sorted(str(path) for path in required_source_paths(config).values() if not path.exists())
    if missing:
        raise ValueError(
            "paper source bundle: expected every configured path under "
            f"GEODIVE_DATA_ROOT, got {len(missing)} missing; first {missing[0]}"
        )
    build_inputs(config, mode)
    emit_tables(config, mode)
    build_ledgers(config, mode)
    build_provenance(config, mode)
    build_manifest(config, mode)
