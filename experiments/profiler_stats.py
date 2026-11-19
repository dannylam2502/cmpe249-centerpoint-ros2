"""Recompute latency and resource summaries from v1 profiler records.

Eval recomputes mean / p50 / p95 from non-warmup frames and compares
them to the optional summary block. A mismatch is a blocker, not
something to smooth over (LOGGING_SCHEMA.md §1).

Percentiles use linear interpolation on the sorted sample:
rank = (p / 100) * (n - 1). This matches Horse's metrics_logger
(``writer.percentile``) and NumPy's default ``percentile`` method.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from experiments.constants import DETECTION_NAMES, ZERO_GT_MINI_VAL_CLASSES


def mean(values: Iterable[float]) -> Optional[float]:
    data = [float(v) for v in values]
    if not data:
        return None
    return sum(data) / len(data)


def percentile(values: Iterable[float], p: float) -> Optional[float]:
    """Linear-interpolation percentile, rank = (p/100)*(n-1)."""
    data = sorted(float(v) for v in values)
    if not data:
        return None
    if not 0.0 <= float(p) <= 100.0:
        raise ValueError(f"percentile p must be in [0, 100], got {p!r}")
    if len(data) == 1:
        return data[0]
    rank = (float(p) / 100.0) * (len(data) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return data[lo]
    weight = rank - lo
    return data[lo] * (1.0 - weight) + data[hi] * weight


def resource_overlap(
    frames: Sequence[Mapping[str, Any]],
    resources: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Resource samples whose t_mono_ns falls in the frames' receive..publish window."""
    if not frames or not resources:
        return list(resources)
    starts = [int(f["t_receive_ns"]) for f in frames if f.get("t_receive_ns") is not None]
    ends = [int(f["t_publish_ns"]) for f in frames if f.get("t_publish_ns") is not None]
    if not starts or not ends:
        return list(resources)
    lo, hi = min(starts), max(ends)
    return [r for r in resources if lo <= int(r.get("t_mono_ns", -1)) <= hi]


def measured_frames(frames: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [f for f in frames if not f.get("warmup")]


def audit_dropped_frames(frames: Sequence[Mapping[str, Any]]) -> Optional[int]:
    """Recompute cumulative dropped_frames from input_seq gaps (first seq is baseline)."""
    seqs = [int(f["input_seq"]) for f in frames if f.get("input_seq") is not None]
    if not seqs:
        return None
    last: Optional[int] = None
    dropped = 0
    for seq in seqs:
        if last is None:
            last = seq
            continue
        if seq > last + 1:
            dropped += seq - last - 1
        last = seq
    return dropped


def detection_hz(
    frames: Sequence[Mapping[str, Any]],
    *,
    include_warmup: bool = True,
) -> Optional[float]:
    """Detector rate: (n - 1) / (t_publish_last - t_publish_first) on the steady clock.

    ``include_warmup=True`` uses every recorded frame (the definition that
    matches Horse's reported detection Hz). Warmup-excluded is available
    for a sensitivity check; both are real rates, not estimates.
    """
    chosen = list(frames) if include_warmup else measured_frames(frames)
    stamps = [int(f["t_publish_ns"]) for f in chosen if f.get("t_publish_ns") is not None]
    if len(stamps) < 2:
        return None
    span_s = (max(stamps) - min(stamps)) / 1e9
    if span_s <= 0:
        return None
    return (len(stamps) - 1) / span_s


def publish_hz_from_token_map(tokens: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """(n - 1) / (last - first header stamp). Stamps are ROS header time."""
    stamps: list[int] = []
    for rec in tokens:
        sec, nsec = rec.get("header_stamp_sec"), rec.get("header_stamp_nsec")
        if isinstance(sec, int) and isinstance(nsec, int):
            stamps.append(sec * 1_000_000_000 + nsec)
    if len(stamps) < 2:
        return None
    span_s = (max(stamps) - min(stamps)) / 1e9
    if span_s <= 0:
        return None
    return (len(stamps) - 1) / span_s


def publish_hz_from_elapsed(n_published: int, elapsed_s: float) -> Optional[float]:
    """Publisher convention: (n - 1) / elapsed_s (see nuscenes_publisher._log_rate_summary)."""
    if n_published < 2 or elapsed_s <= 0:
        return None
    return (n_published - 1) / float(elapsed_s)


def supplementary_seven_class_map(per_class_ap: Mapping[str, Any]) -> float:
    """Mean AP over the 7 mini_val classes that have ground truth.

    Excludes trailer, construction_vehicle, and barrier (0 GT in mini_val).
    This is a supplementary number; official 10-class mAP is the headline.
    """
    values: list[float] = []
    missing: list[str] = []
    for name in DETECTION_NAMES:
        if name in ZERO_GT_MINI_VAL_CLASSES:
            continue
        if name not in per_class_ap or per_class_ap[name] is None:
            missing.append(name)
            continue
        values.append(float(per_class_ap[name]))
    if missing or len(values) != 7:
        raise ValueError(
            "supplementary 7-class mAP requires per-class AP for all seven "
            f"classes with mini_val GT; missing {missing or 'count != 7'}"
        )
    return sum(values) / len(values)


_SUMMARY_FLOAT_KEYS = (
    "e2e_mean_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "inference_mean_ms",
    "inference_p50_ms",
    "inference_p95_ms",
    "sensor_to_publish_mean_ms",
    "sensor_to_publish_p50_ms",
    "sensor_to_publish_p95_ms",
    "cpu_process_percent_mean",
    "cpu_system_percent_mean",
    "gpu_util_percent_mean",
    "gpu_mem_baseline_mib",
    "gpu_mem_mib_peak",
    "gpu_mem_mib_peak_minus_baseline",
    "host_ram_process_mib_peak",
    "host_ram_system_used_mib_peak",
)

_SUMMARY_INT_KEYS = (
    "n_frames_total",
    "n_frames_warmup",
    "n_frames",
    "dropped_frames",
)


def compute_profiler_stats(
    frames: Sequence[Mapping[str, Any]],
    resources: Sequence[Mapping[str, Any]],
    *,
    dropped_frames: Any,
    gpu_mem_baseline_mib: Any,
) -> dict[str, Any]:
    """Recompute the v1 summary from raw frame and resource records.

    ``dropped_frames`` and ``gpu_mem_baseline_mib`` are taken from the run
    record (they are not per-frame). GPU mem peak is the max of resource
    samples overlapping the non-warmup window; the table column is
    peak minus baseline (device-wide on WSL).
    """
    n_total = len(frames)
    n_warmup = sum(1 for f in frames if f.get("warmup"))
    measured = measured_frames(frames)
    e2e = [float(f["e2e_ms"]) for f in measured if f.get("e2e_ms") is not None]
    inf = [float(f["inference_ms"]) for f in measured if f.get("inference_ms") is not None]
    s2p = [
        float(f["sensor_to_publish_ms"])
        for f in measured
        if f.get("sensor_to_publish_ms") is not None
    ]
    overlap = resource_overlap(measured, resources)

    def col(name: str) -> list[float]:
        return [float(r[name]) for r in overlap if r.get(name) is not None]

    cpu_p, cpu_s = col("cpu_process_percent"), col("cpu_system_percent")
    gpu_u, gpu_m = col("gpu_util_percent"), col("gpu_mem_mib")
    ram_p, ram_s = col("host_ram_process_mib"), col("host_ram_system_used_mib")
    peak = max(gpu_m) if gpu_m else None
    baseline: Optional[float]
    if gpu_mem_baseline_mib is None:
        baseline = None
    else:
        baseline = float(gpu_mem_baseline_mib)
    delta = None
    if peak is not None and baseline is not None:
        delta = peak - baseline
    return {
        "n_frames_total": n_total,
        "n_frames_warmup": n_warmup,
        "n_frames": len(measured),
        "dropped_frames": dropped_frames,
        "e2e_mean_ms": mean(e2e),
        "e2e_p50_ms": percentile(e2e, 50) if e2e else None,
        "e2e_p95_ms": percentile(e2e, 95) if e2e else None,
        "inference_mean_ms": mean(inf),
        "inference_p50_ms": percentile(inf, 50) if inf else None,
        "inference_p95_ms": percentile(inf, 95) if inf else None,
        "sensor_to_publish_mean_ms": mean(s2p),
        "sensor_to_publish_p50_ms": percentile(s2p, 50) if s2p else None,
        "sensor_to_publish_p95_ms": percentile(s2p, 95) if s2p else None,
        "cpu_process_percent_mean": mean(cpu_p),
        "cpu_system_percent_mean": mean(cpu_s),
        "gpu_util_percent_mean": mean(gpu_u),
        "gpu_mem_baseline_mib": baseline,
        "gpu_mem_mib_peak": peak,
        "gpu_mem_mib_peak_minus_baseline": delta,
        "host_ram_process_mib_peak": max(ram_p) if ram_p else None,
        "host_ram_system_used_mib_peak": max(ram_s) if ram_s else None,
        "detection_hz": detection_hz(frames, include_warmup=True),
        "detection_hz_excluding_warmup": detection_hz(frames, include_warmup=False),
        "n_resource_overlap": len(overlap),
    }


def compare_to_summary(
    computed: Mapping[str, Any],
    summary: Mapping[str, Any],
    *,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> list[dict[str, Any]]:
    """Return one record per mismatched summary field. Empty means exact agreement."""
    mismatches: list[dict[str, Any]] = []
    keys = list(_SUMMARY_INT_KEYS) + list(_SUMMARY_FLOAT_KEYS)
    for key in keys:
        if key not in computed or key not in summary:
            continue
        a, b = computed[key], summary[key]
        if a is None and b is None:
            continue
        if a is None or b is None:
            mismatches.append({"field": key, "computed": a, "summary": b, "delta": None})
            continue
        if key in _SUMMARY_INT_KEYS and int(a) == int(b) and float(a) == float(b):
            continue
        if math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol):
            continue
        mismatches.append(
            {"field": key, "computed": a, "summary": b, "delta": float(a) - float(b)}
        )
    return mismatches


def load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            rec = json.loads(text)
            if not isinstance(rec, dict):
                raise ValueError(f"{path}: JSONL line is not an object")
            records.append(rec)
    return records


def split_profiler_jsonl(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    run = None
    frames: list[Mapping[str, Any]] = []
    resources: list[Mapping[str, Any]] = []
    summaries: list[Mapping[str, Any]] = []
    other = 0
    for rec in records:
        kind = rec.get("record_type")
        if kind == "run":
            if run is not None:
                raise ValueError("JSONL has more than one run record")
            run = dict(rec)
        elif kind == "frame":
            frames.append(dict(rec))
        elif kind == "resource":
            resources.append(dict(rec))
        elif kind == "summary":
            summaries.append(dict(rec))
        else:
            other += 1
    summary = None
    if summaries:
        summary = dict(summaries[-1])
        summary.pop("record_type", None)
    return {
        "run": run,
        "frames": frames,
        "resource_samples": resources,
        "summary": summary,
        "n_summary_records": len(summaries),
        "n_other_records": other,
        "record_counts": {
            "run": 0 if run is None else 1,
            "frame": len(frames),
            "resource": len(resources),
            "summary": len(summaries),
            "other": other,
        },
    }


# Cap's offline bench_mini.py timers (not ROS e2e / inference_ms).
OFFLINE_BENCH_TIMER_KEYS = (
    "load_ms",
    "prep_ms",
    "forward_ms",
    "post_ms",
    "total_ms",
    "total_with_load_ms",
)

# What each timer wraps, from perception/scripts/bench_mini.py (module docstring
# and run_one). total_with_load_ms is offline-only and must not be compared
# to ROS e2e_ms.
OFFLINE_BENCH_TIMER_WRAPS = {
    "load_ms": (
        "keyframe + (MAX_SWEEPS-1) padded sweeps read and aggregated "
        "(disk + numpy). With --preload this is measured during the preload "
        "pass, not between model calls."
    ),
    "prep_ms": "DatasetTemplate.prepare_data + collate + host-to-device copy",
    "forward_ms": (
        "det._forward(batch) (same code path as predict()), with "
        "torch.cuda.synchronize() before and after"
    ),
    "post_ms": "pred dict to numpy (device-to-host copy of boxes, scores, labels)",
    "total_ms": "prep_ms + forward_ms + post_ms (model latency; excludes disk load)",
    "total_with_load_ms": (
        "load_ms + total_ms (offline-only I/O + model breakdown; not ROS e2e)"
    ),
}


def compute_offline_bench_stats(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Recompute mean/p50/p95 from Cap's per-frame bench JSONL.

    Warmup forwards are not written to this file (bench_mini.py runs them on
    the first sample and discards the timings). Every row is a timed sample.
    ``total_with_load_ms`` is returned under that name and is offline-only.
    """
    if not frames:
        raise ValueError("offline bench has no per-frame rows")
    missing = [
        key
        for key in OFFLINE_BENCH_TIMER_KEYS
        if any(key not in row or row[key] is None for row in frames)
    ]
    if missing:
        raise ValueError(f"offline bench rows missing {missing}")

    stats: dict[str, Any] = {
        "n_frames": len(frames),
        "warmup_rows_in_file": 0,
    }
    identity_errors = 0
    for row in frames:
        prep = float(row["prep_ms"])
        fwd = float(row["forward_ms"])
        post = float(row["post_ms"])
        load = float(row["load_ms"])
        if abs((prep + fwd + post) - float(row["total_ms"])) > 1e-9:
            identity_errors += 1
        if abs((load + float(row["total_ms"])) - float(row["total_with_load_ms"])) > 1e-9:
            identity_errors += 1
    stats["row_identity_mismatches"] = identity_errors

    for key in OFFLINE_BENCH_TIMER_KEYS:
        values = [float(row[key]) for row in frames]
        stats[f"{key}_mean"] = mean(values)
        stats[f"{key}_p50"] = percentile(values, 50)
        stats[f"{key}_p95"] = percentile(values, 95)
    return stats


def compare_offline_bench_to_summary(
    computed: Mapping[str, Any],
    timing_summary: Mapping[str, Any],
    *,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> list[dict[str, Any]]:
    """Compare recomputed stats to Cap's timing_*.json latency_ms block."""
    logged = timing_summary.get("latency_ms") or {}
    mismatches: list[dict[str, Any]] = []
    for key in OFFLINE_BENCH_TIMER_KEYS:
        block = logged.get(key) or {}
        for stat in ("mean", "p50", "p95"):
            field = f"{key}_{stat}"
            a, b = computed.get(field), block.get(stat)
            if a is None or b is None:
                mismatches.append({"field": field, "computed": a, "summary": b, "delta": None})
                continue
            if math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol):
                continue
            mismatches.append(
                {"field": field, "computed": a, "summary": b, "delta": float(a) - float(b)}
            )
    n_logged = timing_summary.get("n_samples")
    if n_logged is not None and int(n_logged) != int(computed["n_frames"]):
        mismatches.append(
            {
                "field": "n_frames",
                "computed": computed["n_frames"],
                "summary": n_logged,
                "delta": int(computed["n_frames"]) - int(n_logged),
            }
        )
    return mismatches
