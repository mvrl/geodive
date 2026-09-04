"""Render the six standalone manuscript tables from normalized report inputs."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from geodive.publication.config import ReportConfig
from geodive.io import ArtifactInfo, atomic_write
from geodive.publication.inputs import load_json
from geodive.publication.assets import TABLE_EMITTER_INPUTS

_PLACEHOLDER = re.compile(r"@@(?:ROW|CELL):[a-z0-9_.]+@@")
_TEMPLATE_ROOT = Path(__file__).with_name("table_templates")


def non_comment_text(text: str) -> str:
    """Remove full-line source comments without changing live TeX lines."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("%")]
    return "\n".join(lines) + "\n"


def _template(name: str) -> str:
    path = _TEMPLATE_ROOT / f"{name}.tex"
    if not path.is_file():
        raise ValueError(f"table skeleton: expected readable file, got {path}")
    return path.read_text(encoding="utf-8")


def _row(key: str, values: Sequence[str]) -> dict[str, str]:
    rendered = {f"@@ROW:{key}@@": ""}
    rendered.update({f"@@CELL:{key}.{index}@@": value for index, value in enumerate(values)})
    return rendered


def _render_skeleton(name: str, replacements: Mapping[str, str]) -> str:
    template = _template(name)
    placeholders = _PLACEHOLDER.findall(template)
    duplicates = sorted({token for token in placeholders if placeholders.count(token) > 1})
    if duplicates:
        raise ValueError(f"table placeholders: expected unique tokens, got {duplicates}")
    unexpected = sorted(set(replacements) - set(placeholders))
    if unexpected:
        raise ValueError(f"table replacements: expected skeleton tokens, got {unexpected}")
    rendered = template
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)
    surviving = sorted(set(_PLACEHOLDER.findall(rendered)))
    if surviving:
        raise ValueError(f"table placeholders: expected none, got {surviving}")
    return rendered


def _ablation(data: Mapping[str, Any], profile: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    for item in data["rows"]:
        arm, obj, text = item["arm"], item["object"], item["text"]
        values = (obj["R@5"], obj["R@10"], 100 * obj["MRR"], text["R@50"], text["R@100"], text["MRR"])
        selected = item["submitted_display"] if profile == "submitted" else values
        rendered = [f"{float(value):.1f}" for value in selected]
        if arm == "sizeaware":
            rendered = [f"\\textbf{{{value}}}" for value in rendered]
        elif arm == "oracle":
            rendered = [f"\\emph{{{value}}}" for value in rendered]
        rows.update(_row(arm, rendered))
    return rows


def _metrics(cell: Mapping[str, Any], bold: bool = False) -> list[str]:
    values = [f"{float(cell[name]):.1f}" for name in ("R@1", "R@5", "R@10")]
    return [f"\\textbf{{{value}}}" for value in values] if bold else values


def _rerank(data: Mapping[str, Any], profile: str) -> dict[str, str]:
    fixed = data["fixed"]["table"]
    adaptive = data["adaptive"]["table"]["sizeaware"]
    exhaustive = data["exhaustive"]
    label = "$+$ MaxSim" if profile == "submitted" else "$+$ MaxSim (cosine top 200)"
    rows = _row("fixed_plain", ["10\\%", *_metrics(fixed["plain"]["10.0"])])
    rows.update(_row("fixed_maxsim", _metrics(fixed["maxsim"]["10.0"], bold=True)))
    rows.update(_row("adaptive_plain", ["6.1\\%", *_metrics(adaptive["plain"])]))
    rows.update(_row("adaptive_maxsim", _metrics(adaptive["maxsim"], bold=True)))
    rows.update(
        _row(
            "exhaustive_plain",
            [
                "100\\%",
                *_metrics(exhaustive["exhaustive_cosine_warm_index"]),
            ],
        )
    )
    rows.update(
        _row(
            "exhaustive_maxsim",
            [
                label,
                *_metrics(exhaustive["warm_cosine_top200_then_maxsim"], bold=True),
            ],
        )
    )
    return rows


def _text_encoders(data: Mapping[str, Any], _profile: str) -> dict[str, str]:
    rows: dict[str, str] = {}
    for key in ("clip", "openclip", "remoteclip", "georsclip", "siglip2", "adapted"):
        cell = data["rows"][key]
        delta = f"{cell['sizeaware_delta']:+.2f}"
        values = [f"{cell[name]:.2f}" for name in ("exhaustive_r50", "cosine_r50", "direct_r50", "sizeaware_r50")]
        if key == "adapted":
            values = [f"\\textbf{{{value}}}" for value in values]
        rows.update(_row(key, values + [delta]))
    return rows


def _image_encoders(data: Mapping[str, Any], _profile: str) -> dict[str, str]:
    keys = ("adapted", "frozen_dinov3", "georsclip_vitl14", "remoteclip_vitl14", "dinov2_vitl14", "clip_vitb32")
    rows: dict[str, str] = {}
    for key in keys:
        cell = data["rows"][key]
        values = [f"{cell[name]:.1f}" for name in ("cosine", "direct_pinball", "sizeaware", "oracle")]
        values += [f"{cell['gain']:+.1f}" if key == "adapted" else f"{cell['gain']:+.2f}", f"{cell['closed']:.0f}\\%"]
        if key == "adapted":
            values = [f"\\textbf{{{value}}}" for value in values]
        rows.update(_row(key, values))
    return rows


def _delta(value: float, interval: Sequence[float]) -> str:
    return f"{value:+.1f} {{\\scriptsize [{interval[0]:.1f}, {interval[1]:.1f}]}}"


def _strata_source(data: Mapping[str, Any], profile: str) -> Mapping[str, Any]:
    return data[profile]


def _size_cell(source: Mapping[str, Any], budget: str, bucket: str, metric: str) -> tuple[int, Mapping[str, Any]]:
    cell = source["by_size"][budget][bucket]
    paired = cell["paired"].get("sizeaware", cell["paired"])
    return int(cell["n"]), paired[metric]


def _depth_cell(source: Mapping[str, Any], budget: str, depth: str) -> tuple[int, Mapping[str, Any]]:
    cell = source["leaf"][budget] if depth == "leaf" else source["by_depth"][budget][depth]
    paired = cell.get("paired", {}).get("R@10")
    return int(cell["n"]), paired or {"delta": cell["delta"], "ci": cell["ci"]}


def _strata_rows(source: Mapping[str, Any]) -> dict[str, str]:
    rows: dict[str, str] = {}
    buckets = ("300-600", "600-1200", "1200-2400", "2400-inf")
    for budget in ("5.0", "10.0", "25.0"):
        for key in buckets:
            cells = [_size_cell(source, budget, key, metric) for metric in ("reach", "R@1", "R@10")]
            row_id = f"size_{int(float(budget))}_{key.replace('-', '_')}"
            values = [f"{cells[0][0]:,}"]
            values.extend(_delta(cell[1]["delta"], cell[1]["ci"]) for cell in cells)
            rows.update(_row(row_id, values))
    for budget in ("5.0", "10.0", "25.0"):
        for depth in ("0", "1", "2", "3", "4", "leaf"):
            count, cell = _depth_cell(source, budget, depth)
            row_id = f"depth_{int(float(budget))}_{depth}"
            rows.update(_row(row_id, [f"{count:,}", _delta(cell["delta"], cell["ci"])]))
    return rows


def _strata(data: Mapping[str, Any], profile: str) -> dict[str, str]:
    return _strata_rows(_strata_source(data, profile))


def _round_tflops(value: float) -> int:
    return int(math.floor(value + 0.5))


def _mrr(value: float) -> str:
    return f"{value:.3f}".lstrip("0")


def _quality_cells(encode: str, seconds: str, tflops: str, cell: Mapping[str, Any]) -> list[str]:
    if "MRR" not in cell:
        raise ValueError(f"cell.MRR: expected numeric value, got missing from {sorted(cell)}")
    mrr = float(cell["MRR"])
    if not math.isfinite(mrr):
        raise ValueError(f"cell.MRR: expected finite value, got {mrr}")
    return [encode, seconds, tflops, f"{cell['R@1']:.1f}", f"{cell['R@5']:.1f}", f"{cell['R@10']:.1f}", _mrr(mrr)]


def _bold_cells(encode: str, seconds: str, tflops: str, cell: Mapping[str, Any], mrr: float) -> list[str]:
    values = [encode, seconds, tflops, f"{cell['R@1']:.2f}", f"{cell['R@5']:.2f}", f"{cell['R@10']:.2f}", _mrr(mrr)]
    return [value if value == "---" else f"\\textbf{{{value}}}" for value in values]


def _late_cells(cell: Mapping[str, Any], mrr: float) -> list[str]:
    values = [f"\\textbf{{{cell[name]:.2f}}}" for name in ("R@1", "R@5", "R@10")]
    return values + [f"\\textbf{{{_mrr(mrr)}}}"]


def _main_full(data: Mapping[str, Any], _profile: str) -> dict[str, str]:
    records, rerank = data["record_metrics"], data["rerank"]
    cascade_costs = data["costs"]
    cascade_shortlist = int(cascade_costs["cascade_shortlist"])
    uniform = next(
        row for row in data["controls"]["uniform"]["rows"] if row["mode"] == "uniform" and row["encode_pct"] == 10.0
    )
    coarse = next(
        row
        for row in data["controls"]["coarse"]["rows"]
        if row["kind"] == "depth" and row["level"] == 1 and not row["cumulative"]
    )
    cascade = next(
        row for row in data["controls"]["cascade"]["arms"]["lores96"]["rows"] if row["K"] == cascade_shortlist
    )
    tdm = {name: float(cell["percent_float64"]) for name, cell in data["tdm"]["10.0"].items()}
    adaptive, oracle = data["adaptive"]["sizeaware"], data["adaptive_oracle"]
    rows = _row("uniform", _quality_cells("10.0\\%", "4.5", "259", uniform))
    rows.update(_row("coarse", _quality_cells("5.0\\%", "2.2", "129", coarse)))
    rows.update(
        _row(
            "tdm",
            _quality_cells(
                "10.0\\%",
                "4.5",
                "259",
                {**tdm, "MRR": data["tdm_mrr"]},
            ),
        )
    )
    rows.update(
        _row(
            "cosine",
            _quality_cells(
                "10.0\\%",
                "4.5",
                "259",
                records["cosine"]["10.0"],
            ),
        )
    )
    rows.update(
        _row(
            "cascade",
            _quality_cells(
                f"{cascade_costs['cascade_encode_pct']:.1f}\\%",
                f"{cascade_costs['cascade_seconds']:.1f}",
                str(_round_tflops(cascade_costs["cascade_tflops"])),
                cascade,
            )
            + [str(cascade_shortlist)],
        )
    )
    rows.update(
        _row(
            "zoomeye",
            _quality_cells(
                "10.0\\%",
                "4.5",
                "259",
                records["zoomeye_b00"]["10.0"],
            ),
        )
    )
    for budget, seconds, tflops in (("5.0", "2.2", "130"), ("10.0", "4.5", "259"), ("25.0", "11.2", "648")):
        suffix = str(int(float(budget)))
        rows.update(
            _row(
                f"budget_{suffix}",
                _bold_cells(
                    f"{budget}\\%",
                    seconds,
                    tflops,
                    records["sizeaware"][budget],
                    records["sizeaware"][budget]["MRR"],
                ),
            )
        )
        rows.update(
            _row(
                f"late_{suffix}",
                _late_cells(
                    rerank["maxsim"][budget],
                    data["late_mrr"][budget],
                ),
            )
        )
    rows.update(
        _row(
            "adaptive",
            _bold_cells(
                "6.14\\%",
                "2.76",
                "---",
                adaptive,
                data["adaptive_mrr"],
            ),
        )
    )
    oracle_values = [
        "1.47\\%",
        "0.66",
        *[f"{oracle[name]:.2f}" for name in ("R@1", "R@5", "R@10")],
        _mrr(data["adaptive_oracle_mrr"]),
    ]
    rows.update(
        _row(
            "adaptive_oracle",
            [f"\\emph{{{value}}}" for value in oracle_values[:2]]
            + ["---"]
            + [f"\\emph{{{value}}}" for value in oracle_values[2:]],
        )
    )
    exhaustive = (
        ["100\\%", "44.9", "2590"]
        + [f"{records['oracle']['10.0'][name]:.1f}" for name in ("R@1", "R@5", "R@10")]
        + [_mrr(records["oracle"]["10.0"]["MRR"])]
    )
    rows.update(_row("exhaustive", [f"\\emph{{{value}}}" for value in exhaustive]))
    return rows


def render_table(name: str, data: Mapping[str, Any], profile: str) -> str:
    """Render one configured table from its structure-only skeleton."""
    renderers = {
        "tab_ablation_joint": _ablation,
        "tab_rerank": _rerank,
        "supp_tab_text_encoders": _text_encoders,
        "supp_tab_encoders": _image_encoders,
        "supp_tab_strata": _strata,
        "supp_tab_main_full": _main_full,
    }
    if name not in renderers:
        raise ValueError(f"emitter: expected one of {sorted(renderers)}, got {name}")
    return _render_skeleton(name, renderers[name](data, profile))


def emit_tables(config: ReportConfig, mode: str) -> dict[str, ArtifactInfo]:
    """Render every configured table into the report bundle."""
    root, inputs = Path(config.output), Path(config.output) / "inputs"
    output = {}
    for name in config.emitters:
        input_name = TABLE_EMITTER_INPUTS.get(name)
        if input_name is None:
            raise ValueError(f"emitter: expected one of {sorted(TABLE_EMITTER_INPUTS)}, got {name}")
        data = load_json(inputs / f"{input_name}.json")
        text = render_table(name, data, config.profile)
        output[name] = atomic_write(root / "tables" / f"{name}.tex", text, kind="text", mode=mode)
    return output


__all__ = ["emit_tables", "non_comment_text", "render_table"]
