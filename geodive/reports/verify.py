"""Verify the complete publication bundle."""

from __future__ import annotations

from geodive.reports.config import ReportConfig, VerifyConfig, load_report_config


def execute(config, mode: str) -> None:
    if not isinstance(config, VerifyConfig):
        raise NotImplementedError(f"verify config: expected verify schema, got {type(config).__name__}")
    report = load_report_config(config.report_config)
    if not isinstance(report, ReportConfig):
        raise ValueError(f"report config: expected report schema, got {type(report).__name__}")
    from geodive.reports.verification import run_verification
    run_verification(config, report, mode)
