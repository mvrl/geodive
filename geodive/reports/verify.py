"""Verify the complete publication bundle."""

from __future__ import annotations

from geodive.config import ReportConfig, VerifyConfig, load_stage_config


def execute(config, mode: str) -> None:
    if not isinstance(config, VerifyConfig):
        raise NotImplementedError(f"verify config: expected verify schema, got {type(config).__name__}")
    report = load_stage_config(config.report_config, "report")
    if not isinstance(report, ReportConfig):
        raise ValueError(f"report config: expected report schema, got {type(report).__name__}")
    if report.profile != config.profile:
        raise ValueError(f"profile: expected report profile {report.profile}, got {config.profile}")
    from geodive.reports.verification import run_verification
    run_verification(config, report, "replace" if mode == "error" else mode)
