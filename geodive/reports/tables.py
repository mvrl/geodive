"""Render the six standalone manuscript tables from normalized report inputs."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from geodive.report_config import ReportConfig
from geodive.io import ArtifactInfo, atomic_write
from geodive.reports.aggregates import load_json

TABLE_INPUTS = {
    "tab_ablation_joint": "m_t1_ablation",
    "tab_rerank": "m_t2_rerank",
    "supp_tab_text_encoders": "s_t2_text_encoders",
    "supp_tab_encoders": "s_t3_image_encoders",
    "supp_tab_strata": "s_t4_strata",
    "supp_tab_main_full": "s_t5_main_full",
}


def non_comment_text(text: str) -> str:
    """Remove full-line provenance comments without changing live TeX lines."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("%")]
    return "\n".join(lines) + "\n"


def _template(root: Path, name: str) -> list[str]:
    path = root / f"{name}.tex"
    if not path.is_file():
        raise ValueError(f"reference table: expected readable file, got {path}")
    return non_comment_text(path.read_text(encoding="utf-8")).splitlines()


def _replace_prefix(lines: list[str], rows: Mapping[str, str]) -> list[str]:
    pending = dict(rows)
    output = []
    for line in lines:
        found = next((prefix for prefix in pending if line.startswith(prefix)), None)
        output.append(pending.pop(found) if found is not None else line)
    if pending:
        raise ValueError(f"table rows: expected template prefixes, got missing {sorted(pending)}")
    return output


def _replace_sequence(
    lines: list[str], rows: Sequence[str], predicate: Callable[[str], bool],
) -> list[str]:
    output, index = [], 0
    for line in lines:
        if predicate(line):
            if index >= len(rows):
                raise ValueError(f"table rows: expected at most {len(rows)}, got extra")
            output.append(rows[index])
            index += 1
        else:
            output.append(line)
    if index != len(rows):
        raise ValueError(f"table rows: expected {len(rows)}, got {index}")
    return output


def _finish(lines: Sequence[str]) -> str:
    return "\n".join(lines) + "\n"


def _ablation(lines: list[str], data: Mapping[str, Any], profile: str) -> str:
    labels = {
        "cosine": "Cosine", "variance_fixedk": "Variance", "zoomaware": "Node zoom",
        "direct_pinball": "Scalar bound", "zoomeye_b00": "$+$ ZoomEye sched.~\\cite{shen2025zoomeye}",
        "sizeaware": "$\\mathbf{+}$ \\textbf{subtree size} $\\mathbf{n}$ \\textbf{(ours)}",
        "oracle": "\\emph{Oracle} (exact subtree)",
    }
    rows = {}
    for item in data["rows"]:
        arm, obj, text = item["arm"], item["object"], item["text"]
        values = (obj["R@5"], obj["R@10"], 100 * obj["MRR"],
                  text["R@50"], text["R@100"], text["MRR"])
        selected = item["submitted_display"] if profile == "submitted" else values
        rendered = [f"{float(value):.1f}" for value in selected]
        if arm == "sizeaware":
            rendered = [f"\\textbf{{{value}}}" for value in rendered]
        elif arm == "oracle":
            rendered = [f"\\emph{{{value}}}" for value in rendered]
        rows[labels[arm]] = f"{labels[arm]} & " + " & ".join(rendered) + " \\\\"
    return _finish(_replace_prefix(lines, rows))


def _rerank(lines: list[str], data: Mapping[str, Any], profile: str) -> str:
    fixed = data["fixed"]["table"]
    adaptive = data["adaptive"]["table"]["sizeaware"]
    exhaustive = data["exhaustive"]
    values = {
        "\\name{} &": ("\\name{}", "10\\%", fixed["plain"]["10.0"]),
        "$+$ MaxSim &": ("$+$ MaxSim", "", fixed["maxsim"]["10.0"]),
        "\\name{} + Adaptive Stop": ("\\name{} + Adaptive Stop", "6.1\\%", adaptive["plain"]),
        "Exhaustive cosine": ("Exhaustive cosine", "100\\%", exhaustive["exhaustive_cosine_warm_index"]),
    }
    output = _replace_prefix(lines, {
        prefix: f"{label} & {encode} & {float(cell['R@1']):.1f} & {float(cell['R@5']):.1f} & {float(cell['R@10']):.1f} \\\\"
        for prefix, (label, encode, cell) in values.items()
    })
    maxsim_rows = [index for index, line in enumerate(output) if line.startswith("$+$ MaxSim &")]
    cells = (adaptive["maxsim"], exhaustive["warm_cosine_top200_then_maxsim"])
    labels = ("$+$ MaxSim", "$+$ MaxSim" if profile == "submitted" else "$+$ MaxSim (cosine top 200)")
    for index, cell, label in zip(maxsim_rows[1:], cells, labels):
        output[index] = f"{label} & & \\textbf{{{float(cell['R@1']):.1f}}} & \\textbf{{{float(cell['R@5']):.1f}}} & \\textbf{{{float(cell['R@10']):.1f}}} \\\\"
    first = maxsim_rows[0]
    cell = fixed["maxsim"]["10.0"]
    output[first] = f"$+$ MaxSim & & \\textbf{{{cell['R@1']:.1f}}} & \\textbf{{{cell['R@5']:.1f}}} & \\textbf{{{cell['R@10']:.1f}}} \\\\"
    return _finish(output)


def _text_encoders(lines: list[str], data: Mapping[str, Any]) -> str:
    names = {"clip": "CLIP ViT-L/14", "openclip": "OpenCLIP ViT-L/14",
             "remoteclip": "RemoteCLIP ViT-L/14", "georsclip": "GeoRSCLIP ViT-L/14",
             "siglip2": "SigLIP2 so400m", "adapted": "\\textbf{GeoRSCLIP $+$ LoRA}"}
    rows = {}
    for key, label in names.items():
        cell = data["rows"][key]
        delta = f"{cell['sizeaware_delta']:+.2f}"
        values = [f"{cell[name]:.2f}" for name in
                  ("exhaustive_r50", "cosine_r50", "direct_r50", "sizeaware_r50")]
        if key == "adapted":
            values = [f"\\textbf{{{value}}}" for value in values]
        rows[label] = f"{label} & " + " & ".join(values + [delta]) + " \\\\"
    return _finish(_replace_prefix(lines, rows))


def _image_encoders(lines: list[str], data: Mapping[str, Any]) -> str:
    names = {
        "adapted": "\\textbf{DINOv3-SAT $+$ our LoRA}",
        "frozen_dinov3": "DINOv3-SAT, frozen", "georsclip_vitl14": "GeoRSCLIP ViT-L/14~\\cite{zhang2023rs5m}",
        "remoteclip_vitl14": "RemoteCLIP ViT-L/14~\\cite{liu2024remoteclip}",
        "dinov2_vitl14": "DINOv2 ViT-L/14", "clip_vitb32": "CLIP ViT-B/32",
    }
    rows = {}
    for key, label in names.items():
        cell = data["rows"][key]
        values = [f"{cell[name]:.1f}" for name in ("cosine", "direct_pinball", "sizeaware", "oracle")]
        values += [f"{cell['gain']:+.1f}" if key == "adapted" else f"{cell['gain']:+.2f}",
                   f"{cell['closed']:.0f}\\%"]
        if key == "adapted":
            values = [f"\\textbf{{{value}}}" for value in values]
        rows[label] = f"{label} & " + " & ".join(values) + " \\\\"
    return _finish(_replace_prefix(lines, rows))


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


def _strata_rows(source: Mapping[str, Any]) -> list[str]:
    rows = []
    buckets = (("300-600", "[300, 600)"), ("600-1200", "[600, 1200)"),
               ("1200-2400", "[1200, 2400)"), ("2400-inf", "[2400, inf)"))
    for budget in ("5.0", "10.0", "25.0"):
        for index, (key, label) in enumerate(buckets):
            cells = [_size_cell(source, budget, key, metric) for metric in ("reach", "R@1", "R@10")]
            prefix = f"{int(float(budget))}\\%" if index == 0 else ""
            rows.append(f"{prefix} & {label} & {cells[0][0]:,} & " +
                        " & ".join(_delta(cell[1]["delta"], cell[1]["ci"]) for cell in cells) + " \\\\ ")
    for budget in ("5.0", "10.0", "25.0"):
        for index, depth in enumerate(("0", "1", "2", "3", "4", "leaf")):
            count, cell = _depth_cell(source, budget, depth)
            prefix = f"{int(float(budget))}\\%" if index == 0 else ""
            label = "Leaf targets" if depth == "leaf" else f"Depth {depth}"
            rows.append(f"{prefix} & {label} & {count:,} & {_delta(cell['delta'], cell['ci'])} \\\\ ")
    return rows


def _strata(lines: list[str], data: Mapping[str, Any], profile: str) -> str:
    predicate = lambda line: ((line[:1].isdigit() or line.startswith(" &")) and
                              "{\\scriptsize [" in line and line.endswith("\\\\"))
    rows = [row.rstrip() for row in _strata_rows(_strata_source(data, profile))]
    return _finish(_replace_sequence(lines, rows, predicate))


def _round_tflops(value: float) -> int:
    return int(math.floor(value + 0.5))


def _mrr(value: float) -> str:
    return f"{value:.3f}".lstrip("0")


def _main_full(lines: list[str], data: Mapping[str, Any]) -> str:
    records, rerank = data["record_metrics"], data["rerank"]
    uniform = next(row for row in data["controls"]["uniform"]["rows"]
                   if row["mode"] == "uniform" and row["encode_pct"] == 10.0)
    coarse = next(row for row in data["controls"]["coarse"]["rows"]
                  if row["kind"] == "depth" and row["level"] == 1 and not row["cumulative"])
    cascade = next(row for row in data["controls"]["cascade"]["arms"]["lores96"]["rows"] if row["K"] == 100)
    tdm = {name: float(cell["percent_float64"]) for name, cell in data["tdm"]["10.0"].items()}
    adaptive, oracle = data["adaptive"]["sizeaware"], data["adaptive_oracle"]
    rows = {
        "Uniform subsample": _quality_row("Uniform subsample", "10.0\\%", "4.5", "259", uniform),
        "Single coarse level": _quality_row("Single coarse level", "5.0\\%", "2.2", "129", coarse),
        "TDM tile classifier": _quality_row(
            "TDM tile classifier~\\cite{zhu2018tdm}", "10.0\\%", "4.5", "259",
            {**tdm, "MRR": data["tdm_mrr"]},
        ),
        "Raw cosine descent": _quality_row("Raw cosine descent", "10.0\\%", "4.5", "259", records["cosine"]["10.0"]),
        "Cascade": _quality_row("Cascade ($K{=}100$)", "21.3\\%", "9.6", str(_round_tflops(data["costs"]["cascade_tflops"])), cascade),
        "ZoomEye schedule": _quality_row("ZoomEye schedule~\\cite{shen2025zoomeye}", "10.0\\%", "4.5", "259", records["zoomeye_b00"]["10.0"]),
    }
    rows.update(_main_method_rows(data, records, adaptive, oracle))
    output = _replace_prefix(lines, {key: value.rstrip() for key, value in rows.items()})
    late = [_late_row(rerank["maxsim"][budget], data["late_mrr"][budget]).rstrip()
            for budget in ("5.0", "10.0", "25.0")]
    return _finish(_replace_sequence(output, late, lambda line: line.startswith("\\quad $+$ late interaction")))


def _quality_row(label: str, encode: str, seconds: str, tflops: str, cell: Mapping[str, Any]) -> str:
    return (f"{label} & {encode} & {seconds} & {tflops} & {cell['R@1']:.1f} & {cell['R@5']:.1f} & "
            f"{cell['R@10']:.1f} & {_mrr(float(cell.get('MRR', 0.0)))} \\\\ ")


def _bold_row(label: str, encode: str, seconds: str, tflops: str,
              cell: Mapping[str, Any], mrr: float) -> str:
    values = (encode, seconds, tflops, f"{cell['R@1']:.2f}", f"{cell['R@5']:.2f}",
              f"{cell['R@10']:.2f}", _mrr(mrr))
    rendered = [value if value == "---" else f"\\textbf{{{value}}}" for value in values]
    return f"{label} & " + " & ".join(rendered) + " \\\\ "


def _late_row(cell: Mapping[str, Any], mrr: float) -> str:
    values = (cell["R@1"], cell["R@5"], cell["R@10"])
    return "\\quad $+$ late interaction & & & & " + " & ".join(
        f"\\textbf{{{value:.2f}}}" for value in values
    ) + f" & \\textbf{{{_mrr(mrr)}}} \\\\ "


def _main_method_rows(data: Mapping[str, Any], records: Mapping[str, Any],
                      adaptive: Mapping[str, Any], oracle: Mapping[str, Any]) -> dict[str, str]:
    rows = {}
    for budget, seconds, tflops in (("5.0", "2.2", "130"), ("10.0", "4.5", "259"), ("25.0", "11.2", "648")):
        label = f"\\textbf{{\\name}} ({int(float(budget))}\\% budget)"
        rows[label] = _bold_row(
            label, f"{budget}\\%", seconds, tflops, records["sizeaware"][budget],
            records["sizeaware"][budget]["MRR"],
        )
    rows["\\textbf{\\name} $+$ adaptive stop"] = _bold_row(
        "\\textbf{\\name} $+$ adaptive stop", "6.14\\%", "2.76", "---",
        adaptive, data["adaptive_mrr"],
    )
    values = (oracle["R@1"], oracle["R@5"], oracle["R@10"])
    rows["\\emph{Oracle} $+$ adaptive stop"] = "\\emph{Oracle} $+$ adaptive stop & " + " & ".join(
        ("\\emph{1.47\\%}", "\\emph{0.66}", "---") + tuple(f"\\emph{{{value:.2f}}}" for value in values) +
        (f"\\emph{{{_mrr(data['adaptive_oracle_mrr'])}}}",)
    ) + " \\\\ "
    rows["\\emph{Exhaustive cosine}"] = _exhaustive_row(records["oracle"]["10.0"])
    return rows


def _exhaustive_row(cell: Mapping[str, Any]) -> str:
    values = ("100\\%", "44.9", "2590", f"{cell['R@1']:.1f}", f"{cell['R@5']:.1f}",
              f"{cell['R@10']:.1f}", f"{cell['MRR']:.3f}".lstrip("0"))
    return "\\emph{Exhaustive cosine} & " + " & ".join(f"\\emph{{{value}}}" for value in values) + " \\\\"


def render_table(name: str, data: Mapping[str, Any], profile: str, reference_root: Path) -> str:
    """Render one configured table against its frozen layout template."""
    lines = _template(reference_root, name)
    renderers = {
        "tab_ablation_joint": lambda: _ablation(lines, data, profile),
        "tab_rerank": lambda: _rerank(lines, data, profile),
        "supp_tab_text_encoders": lambda: _text_encoders(lines, data),
        "supp_tab_encoders": lambda: _image_encoders(lines, data),
        "supp_tab_strata": lambda: _strata(lines, data, profile),
        "supp_tab_main_full": lambda: _main_full(lines, data),
    }
    if name not in renderers:
        raise ValueError(f"emitter: expected one of {sorted(renderers)}, got {name}")
    return renderers[name]()


def emit_tables(config: ReportConfig, mode: str) -> dict[str, ArtifactInfo]:
    """Render every configured table into the report bundle."""
    root, inputs = Path(config.output), Path(config.output) / "inputs"
    reference = root / config.reference_tables
    output = {}
    for name in config.emitters:
        input_name = TABLE_INPUTS.get(name)
        if input_name is None:
            raise ValueError(f"emitter: expected one of {sorted(TABLE_INPUTS)}, got {name}")
        data = load_json(inputs / f"{input_name}.json")
        text = render_table(name, data, config.profile, reference)
        output[name] = atomic_write(root / "tables" / f"{name}.tex", text, kind="text", mode=mode)
    return output


__all__ = ["TABLE_INPUTS", "emit_tables", "non_comment_text", "render_table"]
