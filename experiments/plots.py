"""Vector-PDF figures for the paper.

Deliverable figures are generated from PLACEHOLDER data structures only:
named experiment slots with NaN metrics and NaN latencies. Every placeholder
figure carries a visible "PLACEHOLDER: no real data" title and watermark.
No plausible values are inserted.

Official (non-dummy) runs can be plotted later with --from-runs once real
DetectionEval numbers and profiler logs exist. Dummy/harness outputs are
never used for deliverable figures. If --from-runs is empty or only dummy,
the script falls back to placeholders.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python experiments/foo.py` as well as `python -m experiments.foo`.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import math
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiments.constants import DETECTION_NAMES
from experiments.tables import is_missing, load_runs

WATERMARK = "PLACEHOLDER: no real data"
DUMMY_WATERMARK = "DUMMY/harness test — not a result"

PLACEHOLDER_SLOTS = (
    "pillar / fp32",
    "pillar / fp16",
    "voxel0075 / fp32",
    "voxel0075 / fp16",
)


def nan() -> float:
    return float("nan")


def placeholder_accuracy_latency() -> list[dict[str, Any]]:
    """Schema-shaped stubs for the accuracy-vs-latency figure. All values NaN."""
    return [
        {
            "label": slot,
            "mAP": nan(),
            "NDS": nan(),
            "e2e_p50_ms": nan(),
            "inference_p50_ms": nan(),
            "status": "placeholder",
        }
        for slot in PLACEHOLDER_SLOTS
    ]


def placeholder_per_class() -> dict[str, dict[str, float]]:
    """One empty per-class AP series (all NaN) for each planned slot."""
    empty = {name: nan() for name in DETECTION_NAMES}
    return {slot: dict(empty) for slot in PLACEHOLDER_SLOTS}


def _has_plotted_point(series: Sequence[dict[str, Any]], x_key: str, y_key: str) -> bool:
    for item in series:
        if not is_missing(item.get(x_key)) and not is_missing(item.get(y_key)):
            return True
    return False


def add_watermark(ax: Any, text: str = WATERMARK) -> None:
    ax.set_title(text, fontsize=13, fontweight="bold", pad=10)
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        fontsize=16,
        color="0.55",
        ha="center",
        va="center",
        rotation=22,
        fontweight="bold",
        zorder=1000,
        clip_on=False,
    )


def _blank_axes(ax: Any, xlabel: str, ylabel: str, watermark: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # No numeric ticks in placeholder mode: a scale like "50" can be
    # misread as a measured mAP/NDS/latency.
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("auto")
    add_watermark(ax, watermark)


def _legend_slots(ax: Any, labels: Sequence[str]) -> None:
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor="0.4",
            linestyle="None",
            label=f"{label} (no data)",
        )
        for label in labels
    ]
    if handles:
        ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=8)


def plot_accuracy_vs_latency(
    series: Optional[Sequence[dict[str, Any]]] = None,
    *,
    output: str | Path,
    x_key: str = "e2e_p50_ms",
    y_key: str = "mAP",
    xlabel: str = "End-to-end p50 latency (ms)",
    ylabel: str = "mAP",
    placeholder: bool = True,
    title: Optional[str] = None,
) -> Path:
    if series is None or placeholder:
        series = placeholder_accuracy_latency()
        placeholder = True
    elif not _has_plotted_point(series, x_key, y_key):
        placeholder = True

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    if placeholder:
        _blank_axes(ax, xlabel, ylabel, WATERMARK)
        _legend_slots(ax, [s["label"] for s in series])
    else:
        plotted = []
        for item in series:
            x, y = item.get(x_key), item.get(y_key)
            if is_missing(x) or is_missing(y):
                continue
            p95 = item.get("e2e_p95_ms") if x_key == "e2e_p50_ms" else None
            plotted.append((float(x), float(y), item.get("label", "run"), p95))
        for x, y, label, p95 in plotted:
            if not is_missing(p95) and float(p95) >= x:
                ax.errorbar(
                    [x],
                    [y],
                    xerr=[[0.0], [float(p95) - x]],
                    fmt="o",
                    capsize=4,
                    label=label,
                )
            else:
                ax.scatter([x], [y], label=label)
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", fontsize=8)
        ax.set_title(title or "Accuracy vs. latency")
    pdf_title = WATERMARK if placeholder else (title or "Accuracy vs. latency")
    return _save_vector_pdf(fig, output, title=pdf_title)


def plot_per_class_ap(
    series: Optional[dict[str, dict[str, float]]] = None,
    *,
    output: str | Path,
    placeholder: bool = True,
    title: Optional[str] = None,
) -> Path:
    if series is None or placeholder:
        series = placeholder_per_class()
        placeholder = True
    else:
        any_value = any(
            not is_missing(v) for aps in series.values() for v in aps.values()
        )
        if not any_value:
            placeholder = True

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    classes = list(DETECTION_NAMES)
    if placeholder:
        _blank_axes(ax, "Class", "AP", WATERMARK)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=8)
        ax.set_yticks([])
        _legend_slots(ax, list(series.keys()))
    else:
        import numpy as np

        n = len(series)
        width = 0.8 / max(n, 1)
        x = np.arange(len(classes))
        for i, (label, aps) in enumerate(series.items()):
            heights = [aps.get(c, math.nan) for c in classes]
            # matplotlib skips NaN bars; we never coerce NaN to 0.
            ax.bar(x + i * width, heights, width=width, label=label)
        ax.set_xticks(x + width * (n - 1) / 2)
        ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("AP")
        ax.set_xlabel("Class")
        ax.set_ylim(0, 1)
        ax.legend(loc="best", fontsize=8)
        ax.set_title(title or "Per-class AP")
    return _save_vector_pdf(
        fig, output, title=WATERMARK if placeholder else (title or "Per-class AP")
    )


def _save_vector_pdf(fig: Any, output: str | Path, *, title: str | None = None) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    # Vector PDF: do not rasterize the axes or the watermark.
    meta = {"Title": title, "Subject": title} if title else None
    fig.savefig(output, format="pdf", bbox_inches="tight", metadata=meta)
    plt.close(fig)
    return output


def series_from_runs(runs: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Build plot series from official runs only. Missing values stay NaN."""
    acc: list[dict[str, Any]] = []
    per_class: dict[str, dict[str, float]] = {}
    for run in runs:
        if run.get("dummy"):
            continue
        manifest = run.get("manifest") or {}
        cfg = manifest.get("config") or {}
        metrics = run.get("metrics") or {}
        profiler = run.get("profiler") or run.get("latency") or {}
        summary = profiler.get("summary") or profiler
        label = cfg.get("run_config") or f"{cfg.get('model', 'model')} / {cfg.get('precision', '?')}"
        acc.append(
            {
                "label": label,
                "mAP": metrics.get("mAP", nan()),
                "NDS": metrics.get("NDS", nan()),
                "e2e_p50_ms": summary.get("e2e_p50_ms", nan()),
                "e2e_p95_ms": summary.get("e2e_p95_ms", nan()),
                "inference_p50_ms": summary.get("inference_p50_ms", nan()),
                "status": run.get("status") or "unknown",
            }
        )
        aps = metrics.get("per_class_ap") or {}
        per_class[label] = {name: aps.get(name, nan()) for name in DETECTION_NAMES}
    return acc, per_class


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Write vector-PDF figures. Default: PLACEHOLDER data only."
    )
    parser.add_argument(
        "--from-runs",
        default=None,
        help="Optional directory of official metrics JSON. Ignored if empty or dummy-only; "
        "deliverable default is placeholder figures.",
    )
    parser.add_argument("--output-dir", default="experiments/figures")
    parser.add_argument(
        "--force-placeholder",
        action="store_true",
        default=False,
        help="Always emit placeholder figures, even if --from-runs has official metrics.",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    use_placeholder = True
    acc = placeholder_accuracy_latency()
    per_class = placeholder_per_class()

    if args.from_runs and not args.force_placeholder:
        runs = load_runs(args.from_runs, include_dummy=False)
        acc_real, cls_real = series_from_runs(runs)
        if _has_plotted_point(acc_real, "e2e_p50_ms", "mAP") or any(
            not is_missing(v) for aps in cls_real.values() for v in aps.values()
        ):
            use_placeholder = False
            acc, per_class = acc_real, cls_real

    out = Path(args.output_dir)
    p1 = plot_accuracy_vs_latency(acc, output=out / "accuracy_vs_latency.pdf", placeholder=use_placeholder)
    p2 = plot_per_class_ap(per_class, output=out / "per_class_ap.pdf", placeholder=use_placeholder)
    mode = "PLACEHOLDER: no real data" if use_placeholder else "official runs"
    print(f"wrote {p1} and {p2}  ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
