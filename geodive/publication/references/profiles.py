"""Define executable report and reference source profiles."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from geodive.publication.references.cells import cells, display_equal, table


@dataclass(frozen=True)
class RouterSource:
    """Route one set of router cells and records to reference artifacts."""

    arm: str
    budget: str
    cell_key: str
    record_key: str
    cell_reference: str
    record_reference: str
    basis: str


@dataclass(frozen=True)
class MechanismSource:
    """Route one S-T9 row to a configured artifact and fields."""

    row: str
    source_key: str
    filename: str
    method_path: str
    reference_path: str
    encode_path: str
    basis: str
    budget: str | None = None

    @property
    def source(self) -> str:
        """Return the stable source identifier used by mapping consumers."""
        return f"{self.source_key}/{self.filename}" if self.filename else self.source_key


_ROUTER = RouterSource(
    "*",
    "*",
    "router_summary",
    "router_records",
    "results_pull/unified/router_all_arms.json",
    "results_pull/unified/router_all_arms.records.npz",
    "submitted_router",
)


def _tdm(budget: str) -> RouterSource:
    return RouterSource(
        "tdm",
        budget,
        "tdm_verification",
        "tdm_records",
        "results_pull/tdm_fix_verify/verification.json",
        "results_pull/tdm_fix_verify/run_ambient111.records.npz",
        "image.tdm_paper",
    )


ROUTER_PROFILE_SOURCES = MappingProxyType(
    {
        "submitted": (_ROUTER, _tdm("5.0"), _tdm("10.0"), _tdm("25.0")),
        "camera_ready": (
            RouterSource(
                "*",
                "*",
                "router_summary",
                "router_records",
                "actual_summary",
                "actual_records",
                "current_cache",
            ),
        ),
    }
)

OTM_PROFILE_SOURCES = MappingProxyType(
    {
        "submitted": (
            (
                "otm_r0",
                "results_pull/policy_fullgrid/otm_fullgrid.records.npz",
                "cpu_seed0_fold0",
                239,
                15_248,
                0.7345225603357832,
            ),
            (
                "otm_r1",
                "results_pull/policy_fullgrid/otm_fullgrid.records.npz",
                "cpu_seed0_fold0",
                522,
                15_248,
                3.252885624344181,
            ),
            (
                "otm_r2",
                "results_pull/policy_fullgrid/otm_fullgrid.records.npz",
                "cpu_seed0_fold0",
                524,
                15_248,
                3.1479538300105006,
            ),
            (
                "otm_r3",
                "results_pull/policy_fullgrid/otm_fullgrid.records.npz",
                "cpu_seed0_fold0",
                571,
                15_248,
                2.8331584470094526,
            ),
        ),
        "camera_ready": (),
    }
)


def check_otm_profile(
    profile: str,
    observations: Mapping[str, Mapping[str, int | float]],
) -> dict[str, Any]:
    """Apply the bounded OTM CPU-reference policy for one numeric profile."""
    if profile not in OTM_PROFILE_SOURCES:
        raise ValueError(f"profile: expected submitted or camera_ready, got {profile!r}")
    limits = OTM_PROFILE_SOURCES[profile]
    if profile == "camera_ready":
        arms = tuple(observations)
        if not arms:
            raise ValueError("observations: expected non-empty OTM rows, got empty")
        limits = tuple((arm, "lean_records", "current_exact", 0, -1, 0.0) for arm in arms)
    rows = []
    for arm, source, basis, allowed_differing, expected_total, allowed_delta in limits:
        values = observations.get(arm)
        required = ("total", "differing", "max_cell_delta")
        missing = [] if values is None else sorted(set(required).difference(values))
        if values is None or missing:
            raise ValueError(f"observations.{arm}: expected {list(required)}, got missing {missing or 'row'}")
        total, differing = int(values["total"]), int(values["differing"])
        delta = float(values["max_cell_delta"])
        total_ok = total > 0 and (expected_total < 0 or total == expected_total)
        passed = total_ok and 0 <= differing <= allowed_differing and 0.0 <= delta <= allowed_delta
        rows.append(
            {
                "arm": arm,
                "source": source,
                "basis": basis,
                "total": total,
                "differing": differing,
                "max_cell_delta": delta,
                "allowed_differing": allowed_differing,
                "expected_total": expected_total,
                "allowed_cell_delta": allowed_delta,
                "status": "pass" if passed else "fail",
            }
        )
    return {
        "profile": profile,
        "status": "pass" if all(row["status"] == "pass" for row in rows) else "fail",
        "source_map": rows,
    }


COMPARISON_SOURCE_MAP = MappingProxyType(
    {
        "otm.image_fullgrid": ("sizeaware", "descent/budget_sweep.json"),
        "otm.image_sizeaware_control": ("sizeaware", "descent/router_all_arms.json"),
        "vas.paper_fullgrid": ("sizeaware", "descent/budget_sweep.json"),
        "rl_pointer.image_ninecell": ("sizeaware", "descent/router_all_arms.json"),
        "mechanisms.paper": ("sizeaware", "descent/router_all_arms.json"),
        "otm.text_s74": ("sizeaware", "descent/gallery_s74_ext.json"),
        "rl_pointer.text_s74": ("sizeaware", "descent/gallery_s74_ext.json"),
    }
)


BEAM_WIDTHS = (16, 64, 128, 512)


def _beam_sources(basis: str) -> tuple[MechanismSource, ...]:
    return tuple(
        MechanismSource(
            f"beam_{width}",
            "mechanism_beam",
            "",
            f"table.tdm.{width}.beam",
            f"table.tdm.{width}.bestfirst",
            "",
            basis,
        )
        for width in BEAM_WIDTHS
    )


def _mechanism_sources(profile: str) -> tuple[MechanismSource, ...]:
    beam = _beam_sources("missing_head_sidecar")
    submitted = (
        MechanismSource(
            "greedy",
            "mechanisms_submitted",
            "greedy_path.json",
            "table.greedy_path",
            "table.sizeaware",
            "cost_accounting.avg_encode_pct.greedy_path",
            "legacy_cache",
        ),
        MechanismSource(
            "attention",
            "mechanisms_submitted",
            "attention_sampling.json",
            "table.attention_sampling",
            "table.sizeaware",
            "cost_accounting.avg_encode_pct.attention_sampling",
            "legacy_cache",
        ),
        MechanismSource(
            "levelsync",
            "mechanisms_levelsync",
            "levelsync_fixed_w512.json",
            "table.levelsync_topk",
            "table.sizeaware",
            "cost_accounting.avg_encode_pct.levelsync_topk",
            "missing_bound_sidecar",
        ),
        MechanismSource(
            "zoomsearch",
            "mechanisms_submitted",
            "zoomsearch_transplant.json",
            "table.zoomsearch_transplant",
            "table.sizeaware",
            "cost_accounting.avg_encode_pct.zoomsearch_transplant",
            "legacy_cache",
        ),
    )
    if profile == "submitted":
        return beam + submitted
    current_rows = (
        ("greedy", "greedy", "5.0"),
        ("attention", "attention", "10.0"),
        ("levelsync", "levelsync_5", "5.0"),
        ("levelsync", "levelsync_10", "10.0"),
        ("levelsync", "levelsync_25", "25.0"),
        ("zoomsearch", "zoomsearch", "10.0"),
    )
    current = tuple(
        MechanismSource(
            row,
            "mechanism_exact_cap",
            "",
            f"rows.{artifact_row}.method",
            f"rows.{artifact_row}.reference",
            f"rows.{artifact_row}.enc_pct",
            "current_cache",
            budget,
        )
        for row, artifact_row, budget in current_rows
    )
    return _beam_sources("submitted_beam") + current


MECHANISM_PROFILE_SOURCES = MappingProxyType(
    {profile: _mechanism_sources(profile) for profile in ("submitted", "camera_ready")}
)


def comparison_source_map(preset: str) -> list[dict[str, str]]:
    """Return the canonical baseline source for a comparison table."""
    if preset not in COMPARISON_SOURCE_MAP:
        return []
    arm, source = COMPARISON_SOURCE_MAP[preset]
    return [{"arm": arm, "source": source}]


def router_source_rows(profile: str) -> list[dict[str, str]]:
    """Serialize one router source profile for reports and source records."""
    if profile not in ROUTER_PROFILE_SOURCES:
        raise ValueError(f"profile: expected submitted or camera_ready, got {profile!r}")
    return [asdict(source) for source in ROUTER_PROFILE_SOURCES[profile]]


def router_record_key(profile: str, arm: str, budget: float | None) -> str:
    """Select the record source for one router row."""
    selected = ROUTER_PROFILE_SOURCES[profile][0]
    budget_key = "*" if budget is None else str(float(budget))
    for source in ROUTER_PROFILE_SOURCES[profile][1:]:
        if source.arm == arm and source.budget == budget_key:
            selected = source
    return selected.record_key


def router_reference_record_key(profile: str, arm: str, budget: float | None) -> str:
    """Select the loaded reference for one router row."""
    if profile == "camera_ready":
        return "actual_records"
    return router_record_key(profile, arm, budget)


def _tdm_cells(verification: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    try:
        fixed = verification["full_precision_cells"]["fixed"]
    except (KeyError, TypeError) as exc:
        raise ValueError("tdm_verification: expected full_precision_cells.fixed, got missing") from exc
    expected_metrics = ("reach", "R@1", "R@5", "R@10")
    output = {}
    for budget, cell in fixed.items():
        missing = sorted(set(expected_metrics).difference(cell))
        if missing:
            raise ValueError(
                f"tdm_verification.fixed.{budget}: expected {list(expected_metrics)}, got missing {missing}"
            )
        output[str(budget)] = {metric: float(cell[metric]["percent_float64"]) for metric in expected_metrics}
    return output


def _submitted_table(
    router_summary: Mapping[str, Any],
    tdm_verification: Mapping[str, Any],
) -> dict[str, Any]:
    output = deepcopy(dict(table(router_summary)))
    if "tdm" not in output:
        raise ValueError("router_summary.table.tdm: expected mapping, got missing")
    fixed = _tdm_cells(tdm_verification)
    for source in ROUTER_PROFILE_SOURCES["submitted"]:
        if source.cell_key == "tdm_verification":
            output[source.arm][source.budget] = dict(fixed[source.budget])
    return output


def _cell_movements(
    current: Mapping[str, Any],
    submitted: Mapping[str, Any],
    decimals: int,
) -> list[dict[str, Any]]:
    output = []
    current_cells, submitted_cells = cells(current), cells(submitted)
    for key in sorted(set(current_cells).union(submitted_cells)):
        cell = current_cells.get(key, {})
        expected = submitted_cells.get(key, {})
        for metric in ("reach", "R@1", "R@5", "R@10"):
            if metric not in cell and metric not in expected:
                continue
            if metric not in cell or metric not in expected:
                output.append(
                    {
                        "arm": key[0],
                        "budget": key[1],
                        "metric": metric,
                        "submitted": expected.get(metric),
                        "camera_ready": cell.get(metric),
                        "difference": None,
                        "status": "missing",
                    }
                )
                continue
            if not display_equal(cell[metric], expected[metric], decimals):
                output.append(
                    {
                        "arm": key[0],
                        "budget": key[1],
                        "metric": metric,
                        "submitted": expected[metric],
                        "camera_ready": cell[metric],
                        "difference": float(cell[metric]) - float(expected[metric]),
                    }
                )
    return output


def router_profile_reference(
    profile: str,
    actual_summary: Mapping[str, Any],
    router_summary: Mapping[str, Any],
    tdm_verification: Mapping[str, Any],
    *,
    display_decimals: int = 2,
) -> dict[str, Any]:
    """Resolve router cells and compare the publication profile values."""
    submitted = _submitted_table(router_summary, tdm_verification)
    selected = submitted if profile == "submitted" else deepcopy(dict(table(actual_summary)))
    return {
        "profile": profile,
        "table": selected,
        "source_map": router_source_rows(profile),
        "differences_from_submitted": _cell_movements(
            table(actual_summary),
            submitted,
            display_decimals,
        ),
    }


def _mapping_path(value: Mapping[str, Any], path: str) -> Any:
    current: Any = value
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ValueError(f"reference.{path}: expected mapped value, got missing")
        current = current[part]
    return current


def mechanism_source_path(source: MechanismSource, paths: Mapping[str, Path]) -> Path:
    """Resolve a mechanism source through its unambiguous config key."""
    root = paths[source.source_key]
    return root / source.filename if source.filename else root


def mechanism_source_rows(profile: str) -> list[dict[str, str]]:
    """Serialize one mechanism source profile for reports and source records."""
    if profile not in MECHANISM_PROFILE_SOURCES:
        raise ValueError(f"profile: expected submitted or camera_ready, got {profile!r}")
    rows = []
    for source in MECHANISM_PROFILE_SOURCES[profile]:
        row = asdict(source) | {"source": source.source}
        if row["budget"] is None:
            del row["budget"]
        rows.append(row)
    return rows


def mechanism_profile_reference(
    profile: str,
    references: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Resolve S-T9 rows from the selected numeric profile."""
    if profile not in MECHANISM_PROFILE_SOURCES:
        raise ValueError(f"profile: expected submitted or camera_ready, got {profile!r}")
    rows = {}
    for source in MECHANISM_PROFILE_SOURCES[profile]:
        if source.source not in references:
            raise ValueError(f"references: expected {source.source}, got missing")
        artifact = references[source.source]
        method = deepcopy(_mapping_path(artifact, source.method_path))
        reference = deepcopy(_mapping_path(artifact, source.reference_path))
        if source.row.startswith("beam_"):
            rows[source.row] = {"beam": method, "bestfirst": reference}
        elif source.budget is not None:
            if not isinstance(method, Mapping) or not isinstance(reference, Mapping):
                raise ValueError(f"reference.{source.method_path}: expected flat metric mappings, got invalid")
            row = rows.setdefault(source.row, {"method": {}, "reference": {}, "enc_pct": {}})
            if source.budget in row["method"]:
                raise ValueError(f"mechanism source: expected one {source.row}.{source.budget} row, got duplicate")
            row["method"][source.budget] = method
            row["reference"][source.budget] = reference
            row["enc_pct"][source.budget] = deepcopy(_mapping_path(artifact, source.encode_path))
        else:
            rows[source.row] = {
                "method": method,
                "reference": reference,
                "enc_pct": deepcopy(_mapping_path(artifact, source.encode_path)),
            }
    return {"profile": profile, "rows": rows, "source_map": mechanism_source_rows(profile)}


__all__ = [
    "COMPARISON_SOURCE_MAP",
    "MECHANISM_PROFILE_SOURCES",
    "ROUTER_PROFILE_SOURCES",
    "MechanismSource",
    "RouterSource",
    "comparison_source_map",
    "mechanism_profile_reference",
    "mechanism_source_path",
    "mechanism_source_rows",
    "router_reference_record_key",
    "router_profile_reference",
    "router_record_key",
    "router_source_rows",
]
