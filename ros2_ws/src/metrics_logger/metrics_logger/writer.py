"""ROS-free JSONL writer matching LOGGING_SCHEMA.md v1 (schema_version \"1.0\")."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, TextIO


SCHEMA_VERSION = "1.0"

STUB_RUN_NOTE = (
    "used_stub=true: boxes are synthetic (StubDetector / in-tree stub), not an eval result."
)


def finalize_used_stub(run_metadata: dict[str, Any], used_stub: bool) -> None:
    """Write the final used_stub flag back onto run metadata.

    used_stub is sticky-true: a late allow_stub fallback must not leave the
    run record at the launch-time force_stub value (usually false).
    """
    if used_stub:
        run_metadata["used_stub"] = True
        notes = run_metadata.get("notes") or ""
        if STUB_RUN_NOTE not in notes:
            run_metadata["notes"] = f"{notes}; {STUB_RUN_NOTE}" if notes else STUB_RUN_NOTE
    else:
        run_metadata["used_stub"] = False

CLOCK = {
    "duration": "steady",
    "duration_api": "time.monotonic_ns",
    "wall": "utc",
    "wall_used_for": ["t_wall", "started_at", "finished_at"],
    "e2e": "node_internal_steady_publish_minus_receive",
    "sensor_to_publish": "ros_system_time_at_publish_minus_header_stamp_same_host_only",
}

FRAME_TIME_FIELDS = (
    "t_receive_ns",
    "t_preprocess_start_ns",
    "t_preprocess_end_ns",
    "t_inference_start_ns",
    "t_inference_end_ns",
    "t_postprocess_start_ns",
    "t_postprocess_end_ns",
    "t_publish_ns",
)


def _clean(value: Any) -> Any:
    """Pass None through. Non-finite floats become None (JSON null, never NaN)."""
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def frame_record(
    *,
    run_id: str,
    frame_index: int,
    warmup: bool,
    t_receive_ns: int,
    t_preprocess_start_ns: int,
    t_preprocess_end_ns: int,
    t_inference_start_ns: int,
    t_inference_end_ns: int,
    t_postprocess_start_ns: int,
    t_postprocess_end_ns: int,
    t_publish_ns: int,
    e2e_ms: float,
    preprocess_ms: float | None,
    inference_ms: float,
    postprocess_ms: float | None,
    n_points: int | None,
    n_detections: int | None,
    sample_token: str | None = None,
    sensor_to_publish_ms: float | None = None,
    input_seq: int | None = None,
    header_stamp_sec: int | None = None,
    header_stamp_nsec: int | None = None,
    bag_playback: bool = False,
    used_stub: bool = False,
) -> dict[str, Any]:
    # Bag playback: always JSON null unless the caller already rewrote stamps
    # (bag_playback=False) at publish time.
    if bag_playback:
        sensor_to_publish_ms = None
    rec = {
        "record_type": "frame",
        "run_id": run_id,
        "frame_index": int(frame_index),
        "input_seq": None if input_seq is None else int(input_seq),
        "header_stamp_sec": None if header_stamp_sec is None else int(header_stamp_sec),
        "header_stamp_nsec": None if header_stamp_nsec is None else int(header_stamp_nsec),
        "sample_token": sample_token if sample_token else None,
        "warmup": bool(warmup),
        "t_receive_ns": int(t_receive_ns),
        "t_preprocess_start_ns": int(t_preprocess_start_ns),
        "t_preprocess_end_ns": int(t_preprocess_end_ns),
        "t_inference_start_ns": int(t_inference_start_ns),
        "t_inference_end_ns": int(t_inference_end_ns),
        "t_postprocess_start_ns": int(t_postprocess_start_ns),
        "t_postprocess_end_ns": int(t_postprocess_end_ns),
        "t_publish_ns": int(t_publish_ns),
        "e2e_ms": float(e2e_ms),
        "preprocess_ms": _clean(preprocess_ms),
        "inference_ms": float(inference_ms),
        "postprocess_ms": _clean(postprocess_ms),
        "sensor_to_publish_ms": _clean(sensor_to_publish_ms),
        "n_points": None if n_points is None else int(n_points),
        "n_detections": None if n_detections is None else int(n_detections),
    }
    if used_stub:
        rec["used_stub"] = True
    return rec


def resource_record(
    *,
    run_id: str,
    t_wall: str,
    t_mono_ns: int,
    cpu_process_percent: float | None,
    cpu_system_percent: float | None,
    host_ram_process_mib: float | None,
    host_ram_system_used_mib: float | None,
    gpu_util_percent: float | None,
    gpu_mem_mib: float | None,
    tool: str,
    gpu_index: int | None = None,
    gpu_temp_c: float | None = None,
    gpu_clock_mhz: float | None = None,
) -> dict[str, Any]:
    # gpu_mem_baseline_mib is run metadata, not a per-sample field.
    # When no collector ran, tool is "none" and every metric must be null.
    if tool == "none":
        cpu_process_percent = None
        cpu_system_percent = None
        gpu_util_percent = None
        gpu_mem_mib = None
        host_ram_process_mib = None
        host_ram_system_used_mib = None
        gpu_temp_c = None
        gpu_clock_mhz = None
        gpu_index = None
    return {
        "record_type": "resource",
        "run_id": run_id,
        "t_wall": t_wall,
        "t_mono_ns": int(t_mono_ns),
        "cpu_process_percent": _clean(cpu_process_percent),
        "cpu_system_percent": _clean(cpu_system_percent),
        "gpu_util_percent": _clean(gpu_util_percent),
        "gpu_mem_mib": _clean(gpu_mem_mib),
        "host_ram_process_mib": _clean(host_ram_process_mib),
        "host_ram_system_used_mib": _clean(host_ram_system_used_mib),
        "tool": tool,
        "gpu_index": gpu_index,
        "gpu_temp_c": _clean(gpu_temp_c),
        "gpu_clock_mhz": _clean(gpu_clock_mhz),
    }


def percentile(values: Iterable[float], p: float) -> float | None:
    data = sorted(float(v) for v in values)
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    rank = (p / 100.0) * (len(data) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return data[lo]
    weight = rank - lo
    return data[lo] * (1.0 - weight) + data[hi] * weight


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _resource_overlap(
    frames: list[Mapping[str, Any]], resources: list[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    if not frames or not resources:
        return list(resources)
    starts = [int(f["t_receive_ns"]) for f in frames if f.get("t_receive_ns") is not None]
    ends = [int(f["t_publish_ns"]) for f in frames if f.get("t_publish_ns") is not None]
    if not starts or not ends:
        return list(resources)
    lo, hi = min(starts), max(ends)
    return [r for r in resources if lo <= int(r.get("t_mono_ns", -1)) <= hi]


def summary_from_frames(
    frames: list[Mapping[str, Any]],
    resources: list[Mapping[str, Any]],
    *,
    dropped_frames: int | None,
    gpu_mem_baseline_mib: float | None,
) -> dict[str, Any]:
    """Optional summary from recorded samples only. Missing sides stay null."""
    n_total = len(frames)
    n_warmup = sum(1 for f in frames if f.get("warmup"))
    measured = [f for f in frames if not f.get("warmup")]
    e2e = [float(f["e2e_ms"]) for f in measured if f.get("e2e_ms") is not None]
    inf = [float(f["inference_ms"]) for f in measured if f.get("inference_ms") is not None]
    s2p = [
        float(f["sensor_to_publish_ms"])
        for f in measured
        if f.get("sensor_to_publish_ms") is not None
    ]
    overlap = _resource_overlap(measured, resources)

    def col(name: str) -> list[float]:
        return [float(r[name]) for r in overlap if r.get(name) is not None]

    cpu_p, cpu_s = col("cpu_process_percent"), col("cpu_system_percent")
    gpu_u, gpu_m = col("gpu_util_percent"), col("gpu_mem_mib")
    ram_p, ram_s = col("host_ram_process_mib"), col("host_ram_system_used_mib")
    peak = max(gpu_m) if gpu_m else None
    baseline = _clean(gpu_mem_baseline_mib)
    delta = None
    if peak is not None and baseline is not None:
        delta = peak - float(baseline)
    return {
        "n_frames_total": n_total,
        "n_frames_warmup": n_warmup,
        "n_frames": len(measured),
        "dropped_frames": dropped_frames,
        "e2e_mean_ms": _mean(e2e),
        "e2e_p50_ms": percentile(e2e, 50) if e2e else None,
        "e2e_p95_ms": percentile(e2e, 95) if e2e else None,
        "inference_mean_ms": _mean(inf),
        "inference_p50_ms": percentile(inf, 50) if inf else None,
        "inference_p95_ms": percentile(inf, 95) if inf else None,
        "sensor_to_publish_mean_ms": _mean(s2p),
        "sensor_to_publish_p50_ms": percentile(s2p, 50) if s2p else None,
        "sensor_to_publish_p95_ms": percentile(s2p, 95) if s2p else None,
        "cpu_process_percent_mean": _mean(cpu_p),
        "cpu_system_percent_mean": _mean(cpu_s),
        "gpu_util_percent_mean": _mean(gpu_u),
        "gpu_mem_baseline_mib": baseline,
        "gpu_mem_mib_peak": peak,
        "gpu_mem_mib_peak_minus_baseline": delta,
        "host_ram_process_mib_peak": max(ram_p) if ram_p else None,
        "host_ram_system_used_mib_peak": max(ram_s) if ram_s else None,
    }


class JsonlRunWriter:
    """Write a run record first, then frame/resource lines, optional summary last.

    Also writes a bundled `<stem>.json` on close so eval can validate a closed run.
    """

    def __init__(self, path: str | Path, run_metadata: Mapping[str, Any]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.bundled_path = self.path.with_suffix(".json")
        self._fh: TextIO = self.path.open("w", encoding="utf-8")
        self.frames: list[dict[str, Any]] = []
        self.resources: list[dict[str, Any]] = []
        meta = dict(run_metadata)
        meta.setdefault("schema_version", SCHEMA_VERSION)
        meta.setdefault("record_type", "run")
        meta.setdefault("clock", dict(CLOCK))
        self.run_metadata = meta
        self._write(meta)

    def write_frame(self, record: Mapping[str, Any]) -> None:
        rec = dict(record)
        rec["record_type"] = "frame"
        self.frames.append(rec)
        self._write(rec)

    def write_resource(self, record: Mapping[str, Any]) -> None:
        rec = dict(record)
        rec["record_type"] = "resource"
        self.resources.append(rec)
        self._write(rec)

    def close(
        self,
        *,
        finished_at: str | None,
        dropped_frames: int | None = None,
        write_summary: bool = True,
        used_stub: bool | None = None,
    ) -> None:
        if dropped_frames is not None:
            self.run_metadata["dropped_frames"] = dropped_frames
        if finished_at is not None:
            self.run_metadata["finished_at"] = finished_at
        # Launch only knows force_stub when the run record is first written.
        # OR in per-frame used_stub (and an explicit close() flag) so an
        # allow_stub fallback is visible on the bundled run and summary.
        # The already-written JSONL run line is left as-is, same as
        # dropped_frames / finished_at.
        frames_used_stub = any(bool(f.get("used_stub")) for f in self.frames)
        final_used_stub = bool(self.run_metadata.get("used_stub")) or frames_used_stub
        if used_stub is not None:
            final_used_stub = final_used_stub or bool(used_stub)
        finalize_used_stub(self.run_metadata, final_used_stub)
        summary = None
        if write_summary:
            summary = summary_from_frames(
                self.frames,
                self.resources,
                dropped_frames=self.run_metadata.get("dropped_frames"),
                gpu_mem_baseline_mib=self.run_metadata.get("gpu_mem_baseline_mib"),
            )
            rec = {
                "record_type": "summary",
                "run_id": self.run_metadata.get("run_id"),
                **summary,
                "used_stub": bool(self.run_metadata.get("used_stub")),
            }
            if finished_at is not None:
                rec["finished_at"] = finished_at
            self._write(rec)
        if self._fh and not self._fh.closed:
            self._fh.close()
        bundled = dict(self.run_metadata)
        bundled["frames"] = self.frames
        bundled["resource_samples"] = self.resources
        if summary is not None:
            bundled["summary"] = summary
        self.bundled_path.write_text(
            json.dumps(bundled, ensure_ascii=True, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _write(self, record: Mapping[str, Any]) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")
        self._fh.flush()
