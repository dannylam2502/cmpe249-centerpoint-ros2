"""Markdown and LaTeX result tables.

Empty cells are em-dash. Dummy / harness-test runs are excluded from
deliverable tables unless --include-dummy is set (and then every row is
suffixed DUMMY). This module never invents a number.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python experiments/foo.py` as well as `python -m experiments.foo`.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from experiments.constants import DETECTION_NAMES, PLACEHOLDER, TP_ERROR_PAPER_NAMES

PAPER_TP = list(TP_ERROR_PAPER_NAMES.values())


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return True
    return False


def fmt(value: Any, digits: int = 4) -> str:
    if is_missing(value):
        return PLACEHOLDER
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def latex_escape(text: str) -> str:
    out = text
    for src, dst in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ):
        out = out.replace(src, dst)
    return out


def load_run_file(path: Path) -> Optional[dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def load_runs(
    runs_dir: str | Path | None,
    *,
    include_dummy: bool = False,
    include_superseded: bool = False,
) -> list[dict[str, Any]]:
    if not runs_dir:
        return []
    root = Path(runs_dir)
    if not root.is_dir():
        return []
    files = sorted(root.glob("**/metrics*.json"))
    runs: list[dict[str, Any]] = []
    for path in files:
        # Harness payloads only. Official DetectionEval writes
        # metrics_summary.json / metrics_details.json next to them.
        if path.name not in {"metrics.json", "metrics_DUMMY.json", "metrics_REFUSED.json"}:
            continue
        data = load_run_file(path)
        if data is None:
            continue
        dummy = bool(data.get("dummy") or (data.get("manifest") or {}).get("dummy"))
        if dummy and not include_dummy:
            continue
        superseded = bool(data.get("superseded") or (data.get("manifest") or {}).get("superseded"))
        if superseded and not include_superseded:
            continue
        if dummy:
            data = dict(data)
            data["_row_suffix"] = " (DUMMY)"
        data["_source"] = str(path)
        runs.append(data)
    return runs


def _run_field(run: dict[str, Any], *keys: str) -> Any:
    cur: Any = run
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def detection_rows(runs: Sequence[dict[str, Any]]) -> list[list[str]]:
    rows = []
    for run in runs:
        manifest = run.get("manifest") or {}
        cfg = manifest.get("config") or {}
        split = manifest.get("split") or {}
        metrics = run.get("metrics") or {}
        tp = metrics.get("tp_errors") or {}
        suffix = run.get("_row_suffix", "")
        name = cfg.get("run_config") or Path(run.get("_source", "run")).parent.name
        row = [
            f"{name}{suffix}",
            cfg.get("model") or PLACEHOLDER,
            cfg.get("precision") or PLACEHOLDER,
            _split_label(split),
            fmt(metrics.get("mAP")),
            fmt(metrics.get("NDS")),
        ]
        for paper in PAPER_TP:
            row.append(fmt(tp.get(paper)))
        row.extend(
            [
                fmt(manifest.get("checkpoint_sha256"), digits=0)[:12]
                if manifest.get("checkpoint_sha256")
                else PLACEHOLDER,
                (manifest.get("git_commit") or PLACEHOLDER)[:8]
                if manifest.get("git_commit")
                else PLACEHOLDER,
                _date_cell(manifest),
                _machine_cell(manifest),
            ]
        )
        rows.append([c if c else PLACEHOLDER for c in row])
    return rows


def _split_label(split: dict[str, Any]) -> str:
    version = split.get("version")
    eval_set = split.get("eval_set")
    if not version and not eval_set:
        return PLACEHOLDER
    return f"{version or PLACEHOLDER} / {eval_set or PLACEHOLDER}"


def _date_cell(manifest: dict[str, Any]) -> str:
    ts = manifest.get("timestamp") or {}
    return ts.get("america_los_angeles") or ts.get("utc") or PLACEHOLDER


def _machine_cell(manifest: dict[str, Any]) -> str:
    machine = manifest.get("machine") or {}
    host = machine.get("hostname")
    gpu = machine.get("gpu_name")
    if not host and not gpu:
        return PLACEHOLDER
    if gpu:
        return f"{host or PLACEHOLDER} / {gpu}"
    return str(host)


DETECTION_HEADERS = [
    "Run",
    "Model",
    "Precision",
    "Split",
    "mAP",
    "NDS",
    "mATE",
    "mASE",
    "mAOE",
    "mAVE",
    "mAAE",
    "Ckpt SHA256",
    "Commit",
    "Date (PT)",
    "Machine",
]


def per_class_rows(runs: Sequence[dict[str, Any]]) -> list[list[str]]:
    rows = []
    for run in runs:
        manifest = run.get("manifest") or {}
        cfg = manifest.get("config") or {}
        metrics = run.get("metrics") or {}
        aps = metrics.get("per_class_ap") or {}
        suffix = run.get("_row_suffix", "")
        name = cfg.get("run_config") or Path(run.get("_source", "run")).parent.name
        row = [f"{name}{suffix}", _split_label(manifest.get("split") or {})]
        for cls in DETECTION_NAMES:
            row.append(fmt(aps.get(cls)))
        rows.append(row)
    return rows


PER_CLASS_HEADERS = ["Run", "Split", *DETECTION_NAMES]


LATENCY_HEADERS = [
    "Run",
    "Model",
    "Precision",
    "Machine",
    "e2e mean",
    "e2e p50",
    "e2e p95",
    "infer mean",
    "infer p50",
    "infer p95",
    "CPU proc %",
    "CPU sys %",
    "GPU util %",
    "GPU mem peak-base (MiB)",
    "RAM proc peak (MiB)",
    "RAM sys used peak (MiB)",
    "dropped frames",
    "n",
]


def gpu_mem_peak_minus_baseline_mib(
    summary: dict[str, Any] | None = None,
    *,
    peak: Any = None,
    baseline: Any = None,
) -> Any:
    """Return peak - baseline GPU mem in MiB, or None if either side is missing.

    Raw peak is never used as a stand-in for the delta.
    """
    summary = summary or {}
    if not is_missing(summary.get("gpu_mem_mib_peak_minus_baseline")):
        return summary.get("gpu_mem_mib_peak_minus_baseline")
    if is_missing(peak):
        peak = summary.get("gpu_mem_mib_peak")
    if is_missing(baseline):
        baseline = summary.get("gpu_mem_baseline_mib")
    if is_missing(peak) or is_missing(baseline):
        return None
    return float(peak) - float(baseline)


def _profiler_summary(run: dict[str, Any]) -> dict[str, Any]:
    profiler = run.get("profiler") or run.get("latency") or {}
    if isinstance(profiler, dict) and isinstance(profiler.get("summary"), dict):
        summary = dict(profiler["summary"])
        if is_missing(summary.get("gpu_mem_baseline_mib")):
            summary["gpu_mem_baseline_mib"] = profiler.get("gpu_mem_baseline_mib") or run.get(
                "gpu_mem_baseline_mib"
            )
        # dropped_frames is cumulative and lives only on the run / summary record,
        # never on a per-frame record. Prefer summary, then the run object.
        if is_missing(summary.get("dropped_frames")):
            summary["dropped_frames"] = profiler.get("dropped_frames")
            if is_missing(summary["dropped_frames"]):
                summary["dropped_frames"] = run.get("dropped_frames")
        return summary
    if isinstance(profiler, dict) and profiler:
        return profiler
    if isinstance(run.get("summary"), dict):
        summary = dict(run["summary"])
        if is_missing(summary.get("dropped_frames")):
            summary["dropped_frames"] = run.get("dropped_frames")
        if is_missing(summary.get("gpu_mem_baseline_mib")):
            summary["gpu_mem_baseline_mib"] = run.get("gpu_mem_baseline_mib")
        return summary
    if "dropped_frames" in run or "gpu_mem_baseline_mib" in run:
        return {
            "dropped_frames": run.get("dropped_frames"),
            "gpu_mem_baseline_mib": run.get("gpu_mem_baseline_mib"),
        }
    return {}


def latency_rows(runs: Sequence[dict[str, Any]]) -> list[list[str]]:
    """Latency rows come from an attached profiler summary, never from guesses."""
    rows = []
    for run in runs:
        summary = _profiler_summary(run)
        if not any(
            not is_missing(summary.get(k))
            for k in (
                "e2e_mean_ms",
                "e2e_p50_ms",
                "inference_mean_ms",
                "n_frames",
                "dropped_frames",
            )
        ):
            # No profiler data — skip inventing a row of dashes bound to a run
            # name unless the caller wants a slot. Deliverable default: omit.
            continue
        manifest = run.get("manifest") or {}
        cfg = manifest.get("config") or {}
        suffix = run.get("_row_suffix", "")
        name = cfg.get("run_config") or Path(run.get("_source", "run")).parent.name
        rows.append(
            [
                f"{name}{suffix}",
                cfg.get("model") or PLACEHOLDER,
                cfg.get("precision") or PLACEHOLDER,
                _machine_cell(manifest),
                fmt(summary.get("e2e_mean_ms"), digits=2),
                fmt(summary.get("e2e_p50_ms"), digits=2),
                fmt(summary.get("e2e_p95_ms"), digits=2),
                fmt(summary.get("inference_mean_ms"), digits=2),
                fmt(summary.get("inference_p50_ms"), digits=2),
                fmt(summary.get("inference_p95_ms"), digits=2),
                fmt(summary.get("cpu_process_percent_mean"), digits=1),
                fmt(summary.get("cpu_system_percent_mean"), digits=1),
                fmt(summary.get("gpu_util_percent_mean"), digits=1),
                fmt(gpu_mem_peak_minus_baseline_mib(summary), digits=0),
                fmt(summary.get("host_ram_process_mib_peak"), digits=0),
                fmt(summary.get("host_ram_system_used_mib_peak"), digits=0),
                fmt(summary.get("dropped_frames"), digits=0),
                fmt(summary.get("n_frames"), digits=0),
            ]
        )
    return rows


def to_markdown(headers: Sequence[str], rows: Sequence[Sequence[str]], *, caption: str | None = None) -> str:
    lines = []
    if caption:
        lines.append(f"*{caption}*")
        lines.append("")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    if not rows:
        lines.append("| " + " | ".join(PLACEHOLDER for _ in headers) + " |")
    else:
        for row in rows:
            padded = list(row) + [PLACEHOLDER] * (len(headers) - len(row))
            lines.append("| " + " | ".join(padded[: len(headers)]) + " |")
    return "\n".join(lines) + "\n"


def to_latex(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    caption: str,
    label: str,
) -> str:
    colspec = "l" * len(headers)
    parts = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        " & ".join(latex_escape(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    body_rows = list(rows) or [[PLACEHOLDER] * len(headers)]
    for row in body_rows:
        padded = list(row) + [PLACEHOLDER] * (len(headers) - len(row))
        parts.append(" & ".join(latex_escape(c) for c in padded[: len(headers)]) + r" \\")
    parts.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(parts)


EMPTY_CAPTION = (
    "No measured results yet. Cells are left empty (em dash), not estimated. "
    "Mini and val will never be mixed in one headline number."
)


def render_all(runs: Sequence[dict[str, Any]], *, include_dummy: bool = False) -> dict[str, str]:
    cap = EMPTY_CAPTION
    if include_dummy and any(r.get("dummy") for r in runs):
        cap = "DUMMY/harness test rows are included and labeled. They are not paper results."
    elif not runs:
        cap = EMPTY_CAPTION
    det_rows = detection_rows(runs)
    cls_rows = per_class_rows(runs) if runs else []
    lat_rows = latency_rows(runs)
    return {
        "detection_md": to_markdown(DETECTION_HEADERS, det_rows, caption=cap),
        "per_class_md": to_markdown(PER_CLASS_HEADERS, cls_rows, caption=cap),
        "latency_md": to_markdown(LATENCY_HEADERS, lat_rows, caption=cap),
        "detection_tex": to_latex(DETECTION_HEADERS, det_rows, caption=cap, label="tab:detection"),
        "per_class_tex": to_latex(PER_CLASS_HEADERS, cls_rows, caption=cap, label="tab:per-class-ap"),
        "latency_tex": to_latex(LATENCY_HEADERS, lat_rows, caption=cap, label="tab:latency"),
    }


def write_tables(output_dir: str | Path, rendered: dict[str, str]) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results_detection.md").write_text(rendered["detection_md"], encoding="utf-8")
    (output_dir / "results_per_class.md").write_text(rendered["per_class_md"], encoding="utf-8")
    (output_dir / "results_latency.md").write_text(rendered["latency_md"], encoding="utf-8")
    (output_dir / "results_detection.tex").write_text(rendered["detection_tex"], encoding="utf-8")
    (output_dir / "results_per_class.tex").write_text(rendered["per_class_tex"], encoding="utf-8")
    (output_dir / "results_latency.tex").write_text(rendered["latency_tex"], encoding="utf-8")
    combined = "\n".join(
        [
            "# Generated results tables",
            "",
            rendered["detection_md"],
            rendered["per_class_md"],
            rendered["latency_md"],
            "",
            "LaTeX counterparts: `results_detection.tex`, `results_per_class.tex`, `results_latency.tex`.",
            "",
        ]
    )
    (output_dir / "results_tables.md").write_text(combined, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Markdown and LaTeX result tables.")
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Directory of harness metrics JSON files. If omitted or empty, emit empty tables.",
    )
    parser.add_argument("--output-dir", default="experiments/results")
    parser.add_argument(
        "--include-dummy",
        action="store_true",
        help="Include DUMMY/harness-test runs (labeled). Off by default.",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    runs = load_runs(args.runs_dir, include_dummy=args.include_dummy)
    rendered = render_all(runs, include_dummy=args.include_dummy)
    write_tables(args.output_dir, rendered)
    print(f"wrote tables under {args.output_dir}  ({len(runs)} run(s) included)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
