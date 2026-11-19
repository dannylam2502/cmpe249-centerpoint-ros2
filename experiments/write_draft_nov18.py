"""Build the Nov 18 draft accuracy-vs-latency table, manifests, and real plot.

Reads Horse's ROS logs in place (never modifies them) and the already-verified
A1/A2/A4 mini_val metrics. Every number is recomputed or copied unchanged
from those files.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from experiments.manifest import build_manifest, now_timestamps, sha256_file
from experiments.plots import plot_accuracy_vs_latency
from experiments.profiler_stats import (
    compare_offline_bench_to_summary,
    compare_to_summary,
    compute_offline_bench_stats,
    compute_profiler_stats,
    load_jsonl_records,
    publish_hz_from_elapsed,
    publish_hz_from_token_map,
    split_profiler_jsonl,
    supplementary_seven_class_map,
)
from experiments.schemas import load_json, validate_run_log_bundle, validate_token_map_file
from experiments.tables import to_latex, to_markdown

PT = ZoneInfo("America/Los_Angeles")
LOGS = Path("/workspace/cmpe249/ros2_ws/logs")
PERCEPTION_RESULTS = Path("/workspace/cmpe249/perception/results")
RUNS_DIR = _ROOT / "experiments" / "runs"
RESULTS_DIR = _ROOT / "experiments" / "results"

IN_ROS_PLOT_TITLE = (
    "10-class mAP vs in-ROS e2e p50 latency\n"
    "nuScenes v1.0-mini mini_val (not zoo-comparable); whiskers to e2e p95\n"
    "In-ROS (MSI, RTX 2070, WSL) only — not the offline detector bench"
)
IN_ROS_PLOT_XLABEL = (
    "In-ROS end-to-end p50 latency (ms), whisker to p95 (MSI, RTX 2070, WSL)"
)
IN_ROS_PLOT_YLABEL = "10-class mAP (mini_val)"

# Official 4-decimal DetectionEval summaries, as printed by the evaluator.
# Exact values live in metrics.json and are also written in RESULTS.md.
DISPLAY_ACCURACY = {
    "A1-mini": {"mAP": 0.4371, "NDS": 0.4993},
    "A2-mini": {"mAP": 0.5378, "NDS": 0.5621},
    "A4-mini": {"mAP": 0.4371, "NDS": 0.4993},
}

PERCEPTION_ACC_COMMIT = "7cce4d79d04dd918be755748c3186571b5db2901"
PERCEPTION_ROS_COMMIT = "99df2c7099a9ad26f1a428b4df2b669d598ecec2"
ROS_CLEAN_COMMIT = "6e3de9acdcc05bcbdab07cb1c6bf72a817c8dd88"
ROS_PRELIM_COMMIT = "a8b279dcf37ef2df75b0abe9e7b13adc95b26ba0"

CLEAN_RUNS = {
    "pillar": {
        "run_id": "msi_pillar_fp32_20261117T2027",
        "cell": "S1",
        "accuracy_cell": "A1-mini",
        "label": "Pillar FP32",
        "model": "pillar",
        "precision": "fp32",
        "launch_log": "launch_msi_pillar_fp32_20261117T2027.log",
        "prelim": False,
        "folder": "S1-msi_pillar_fp32_20261117T2027",
    },
    "voxel": {
        "run_id": "msi_voxel0075_fp32_20261117T2030",
        "cell": "S3",
        "accuracy_cell": "A2-mini",
        "label": "Voxel0075 FP32",
        "model": "voxel0075",
        "precision": "fp32",
        "launch_log": "launch_msi_voxel0075_fp32_20261117T2030.log",
        "prelim": False,
        "folder": "S3-msi_voxel0075_fp32_20261117T2030",
    },
}
PRELIM_RUN = {
    "run_id": "msi_pillar_fp32_prelim",
    "cell": "S1-prelim",
    "accuracy_cell": "A1-mini",
    "label": "Pillar FP32 (PRELIM)",
    "model": "pillar",
    "precision": "fp32",
    "launch_log": "launch_pillar_fp32.log",
    "prelim": True,
    "folder": "PRELIM-msi_pillar_fp32_prelim",
}

OFFLINE_BENCHES = (
    {
        "cell": "A1-mini",
        "label": "Pillar FP32",
        "model": "pillar",
        "precision": "fp32",
        "root": PERCEPTION_RESULTS / "pillar_fp32_mini_A1",
        "timing_name": "timing_pillar_fp32_mini_val_preload.json",
        "frames_name": "timing_pillar_fp32_mini_val_preload_per_frame.jsonl",
        "manifest_name": "A1-mini_pillar_fp32_v1.0-mini_mini_val.manifest.json",
    },
    {
        "cell": "A2-mini",
        "label": "Voxel0075 FP32",
        "model": "voxel0075",
        "precision": "fp32",
        "root": PERCEPTION_RESULTS / "voxel0075_fp32_mini",
        "timing_name": "timing_voxel_fp32_mini_val_preload.json",
        "frames_name": "timing_voxel_fp32_mini_val_preload_per_frame.jsonl",
        "manifest_name": "A2-mini_voxel0075_fp32_v1.0-mini_mini_val.manifest.json",
    },
    {
        "cell": "A4-mini",
        "label": "Pillar FP16",
        "model": "pillar",
        "precision": "fp16",
        "root": PERCEPTION_RESULTS / "pillar_fp16_mini",
        "timing_name": "timing_pillar_fp16_mini_val_preload.json",
        "frames_name": "timing_pillar_fp16_mini_val_preload_per_frame.jsonl",
        "manifest_name": "A4-mini_pillar_fp16_v1.0-mini_mini_val.manifest.json",
    },
)

PENDING = "pending (no in-ROS run)"
PLACEHOLDER = "—"


def to_pt(stamp: str | None) -> str | None:
    if not stamp:
        return None
    text = stamp.replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(PT).isoformat()


def parse_publisher_summary(launch_log: Path) -> dict[str, Any]:
    text = launch_log.read_text(encoding="utf-8", errors="replace")
    match = re.search(
        r"Publisher summary: n=(\d+) elapsed_s=([0-9.]+) achieved_hz=([0-9.]+)",
        text,
    )
    if not match:
        raise ValueError(f"no Publisher summary in {launch_log}")
    n = int(match.group(1))
    elapsed = float(match.group(2))
    logged_hz = float(match.group(3))
    stack = None
    stack_match = re.search(r"mean_stage_ms: stack=([0-9.]+)", text)
    if stack_match:
        stack = float(stack_match.group(1))
    recomputed = publish_hz_from_elapsed(n, elapsed)
    return {
        "n_published": n,
        "elapsed_s": elapsed,
        "achieved_hz_logged": logged_hz,
        "achieved_hz_recomputed": recomputed,
        "mean_stack_ms": stack,
        "source": str(launch_log),
    }


def load_accuracy(cell: str) -> dict[str, Any]:
    folder = RUNS_DIR / cell
    metrics = load_json(folder / "metrics.json")
    if not isinstance(metrics, dict):
        raise ValueError(f"bad metrics.json for {cell}")
    per_class = (metrics.get("metrics") or {}).get("per_class_ap") or {}
    seven = supplementary_seven_class_map(per_class)
    return {
        "cell": cell,
        "mAP": metrics["metrics"]["mAP"],
        "NDS": metrics["metrics"]["NDS"],
        "mAP_4dp": DISPLAY_ACCURACY[cell]["mAP"],
        "NDS_4dp": DISPLAY_ACCURACY[cell]["NDS"],
        "seven_class_mAP": seven,
        "per_class_ap": per_class,
        "metrics_path": str(folder / "metrics.json"),
    }


def ingest_run(spec: dict[str, Any]) -> dict[str, Any]:
    run_id = spec["run_id"]
    json_path = LOGS / f"{run_id}.json"
    jsonl_path = LOGS / f"{run_id}.jsonl"
    tokens_path = LOGS / f"{run_id}_tokens.jsonl"
    launch_path = LOGS / spec["launch_log"]
    report = validate_run_log_bundle(
        json_path, jsonl_path=jsonl_path, tokens_path=tokens_path
    )
    bundled = load_json(json_path)
    split = split_profiler_jsonl(load_jsonl_records(jsonl_path))
    tokens, _token_errors = validate_token_map_file(tokens_path)
    stats = compute_profiler_stats(
        split["frames"],
        split["resource_samples"],
        dropped_frames=bundled.get("dropped_frames"),
        gpu_mem_baseline_mib=bundled.get("gpu_mem_baseline_mib"),
    )
    mismatches = compare_to_summary(stats, bundled.get("summary") or {})
    pub = parse_publisher_summary(launch_path)
    token_hz = publish_hz_from_token_map(tokens)
    audited = None
    from experiments.profiler_stats import audit_dropped_frames

    audited = audit_dropped_frames(split["frames"])
    sources = {}
    for label, path in {
        "json": json_path,
        "jsonl": jsonl_path,
        "tokens": tokens_path,
        "launch_log": launch_path,
    }.items():
        sources[label] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    return {
        **spec,
        "validation": report,
        "validator_status": report["status"],
        "bundled": bundled,
        "stats": stats,
        "summary_mismatches": mismatches,
        "publisher": pub,
        "token_map_publish_hz": token_hz,
        "audited_dropped_frames": audited,
        "sources": sources,
        "started_at_pt": to_pt(bundled.get("started_at")),
        "finished_at_pt": to_pt(bundled.get("finished_at")),
        "ros_git_commit": bundled.get("git_commit"),
        "ros_git_dirty": bundled.get("git_dirty"),
        "checkpoint_sha256": bundled.get("checkpoint_sha256"),
        "notes": bundled.get("notes"),
        "machine": bundled.get("machine"),
        "config": bundled.get("config"),
        "perception_git": PERCEPTION_ROS_COMMIT,
    }


def fmt_ms(value: Any, digits: int = 2) -> str:
    if value is None:
        return PLACEHOLDER
    return f"{float(value):.{digits}f}"


def fmt_hz(value: Any) -> str:
    if value is None:
        return PLACEHOLDER
    return f"{float(value):.3f}"


def write_run_folder(ingested: dict[str, Any], accuracy: dict[str, Any] | None) -> Path:
    folder = RUNS_DIR / ingested["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    stats = {
        k: v
        for k, v in ingested["stats"].items()
        if k
        not in {
            # nothing extra; all JSON-serializable
        }
    }
    payload = {
        "schema_version": "1.0",
        "label": "PRELIM" if ingested["prelim"] else "official-eval",
        "prelim": ingested["prelim"],
        "run_id": ingested["run_id"],
        "cell": ingested["cell"],
        "model": ingested["model"],
        "precision": ingested["precision"],
        "validator_status": ingested["validator_status"],
        "summary_mismatches": ingested["summary_mismatches"],
        "stats": stats,
        "publisher": ingested["publisher"],
        "token_map_publish_hz": ingested["token_map_publish_hz"],
        "audited_dropped_frames": ingested["audited_dropped_frames"],
        "sources": ingested["sources"],
        "ros_git_commit": ingested["ros_git_commit"],
        "ros_git_dirty": ingested["ros_git_dirty"],
        "perception_git": ingested["perception_git"],
        "checkpoint_sha256": ingested["checkpoint_sha256"],
        "started_at_pt": ingested["started_at_pt"],
        "finished_at_pt": ingested["finished_at_pt"],
        "accuracy_cell": ingested["accuracy_cell"] if accuracy else None,
    }
    (folder / "profiler_stats.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (folder / "validation.json").write_text(
        json.dumps(ingested["validation"], indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    notes = (
        f"Recomputed v1 profiler stats from Horse ROS logs at {LOGS} "
        f"(files not copied; SHA256 in profiler_stats.json). "
        f"Validator {ingested['validator_status']}. "
        f"ros2_ws feat/ros2 @ {ingested['ros_git_commit']}, git_dirty={ingested['ros_git_dirty']}. "
        f"perception {ingested['perception_git']}. "
    )
    if ingested["prelim"]:
        notes += (
            "PRELIMINARY: dirty tree (a8b279d, git_dirty=true). "
            "Kept out of the headline table; appendix only."
        )
    manifest = build_manifest(
        version="v1.0-mini",
        eval_set="mini_val",
        output_dir=str(folder),
        run_config=ingested["cell"],
        extra_config={
            "model": ingested["model"],
            "precision": ingested["precision"],
            "matrix_cell_id": ingested["cell"],
            "ros_run_id": ingested["run_id"],
            "ros_git_commit": ingested["ros_git_commit"],
            "ros_git_dirty": ingested["ros_git_dirty"],
            "perception_git": ingested["perception_git"],
            "prelim": ingested["prelim"],
        },
        checkpoint_sha256=ingested["checkpoint_sha256"],
        dummy=False,
        status="prelim" if ingested["prelim"] else "ok",
        notes=notes,
        machine={
            "hostname": (ingested["machine"] or {}).get("hostname"),
            "gpu_name": (ingested["machine"] or {}).get("gpu_name"),
            "id": (ingested["machine"] or {}).get("id"),
            "resource_scope": (ingested["machine"] or {}).get("resource_scope"),
            "resource_scope_note": (ingested["machine"] or {}).get("resource_scope_note"),
        },
        timestamps=now_timestamps(),
    )
    if ingested["prelim"]:
        manifest["label"] = "PRELIM — dirty ROS tree, not a headline result"
        manifest["prelim"] = True
    (folder / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return folder



def ingest_offline_bench(spec: dict[str, Any]) -> dict[str, Any]:
    root = Path(spec["root"])
    timing_path = root / spec["timing_name"]
    frames_path = root / spec["frames_name"]
    manifest_path = root / spec["manifest_name"]
    timing = load_json(timing_path)
    manifest = load_json(manifest_path)
    frames = load_jsonl_records(frames_path)
    stats = compute_offline_bench_stats(frames)
    mismatches = compare_offline_bench_to_summary(stats, timing)
    if stats["row_identity_mismatches"]:
        raise ValueError(
            f"{spec['cell']}: {stats['row_identity_mismatches']} rows fail "
            "total_ms = prep+forward+post or total_with_load_ms = load+total"
        )
    if mismatches:
        raise ValueError(f"{spec['cell']} offline bench summary mismatch: {mismatches}")
    return {
        **spec,
        "timing": timing,
        "manifest": manifest,
        "stats": stats,
        "summary_mismatches": mismatches,
        "sources": {
            "timing": {"path": str(timing_path), "sha256": sha256_file(timing_path)},
            "frames": {"path": str(frames_path), "sha256": sha256_file(frames_path)},
            "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        },
        "inference_git_commit": manifest.get("inference_git_commit"),
        "git_dirty": manifest.get("git_dirty"),
        "checkpoint_sha256": manifest.get("checkpoint_sha256") or timing.get("checkpoint_sha256"),
        "machine": manifest.get("machine") or timing.get("machine"),
        "preload": timing.get("preload"),
        "warmup_forwards_on_first_sample": timing.get("warmup_forwards_on_first_sample"),
        "dump_timestamp": manifest.get("timestamp_america_los_angeles"),
        "command": timing.get("command"),
    }


def _latency_cells(stats: dict[str, Any], ingested: dict[str, Any]) -> list[str]:
    return [
        fmt_ms(stats["e2e_mean_ms"]),
        fmt_ms(stats["e2e_p50_ms"]),
        fmt_ms(stats["e2e_p95_ms"]),
        fmt_ms(stats["inference_mean_ms"]),
        fmt_ms(stats["inference_p50_ms"]),
        fmt_ms(stats["inference_p95_ms"]),
        fmt_hz(stats["detection_hz"]),
        fmt_hz(ingested["publisher"]["achieved_hz_recomputed"]),
        fmt_ms(stats["cpu_process_percent_mean"]),
        fmt_ms(stats["cpu_system_percent_mean"]),
        fmt_ms(stats["gpu_util_percent_mean"]),
        fmt_ms(stats["gpu_mem_mib_peak_minus_baseline"], digits=0),
        fmt_ms(stats["host_ram_process_mib_peak"], digits=0),
        fmt_ms(stats["host_ram_system_used_mib_peak"], digits=0),
        str(int(stats["dropped_frames"])),
        str(int(stats["n_frames"])),
    ]


HEADLINE_HEADERS = [
    "Model",
    "Precision",
    "10-class mAP",
    "NDS",
    "7-class mAP (suppl.)",
    "in-ROS e2e mean (ms)",
    "in-ROS e2e p50 (ms)",
    "in-ROS e2e p95 (ms)",
    "in-ROS infer mean (ms)",
    "in-ROS infer p50 (ms)",
    "in-ROS infer p95 (ms)",
    "in-ROS det. Hz",
    "in-ROS pub. Hz",
    "in-ROS CPU proc %",
    "in-ROS CPU sys %",
    "in-ROS GPU util %",
    "in-ROS GPU mem peak−base (MiB)",
    "in-ROS RAM proc peak (MiB)",
    "in-ROS RAM sys used peak (MiB)",
    "in-ROS dropped",
    "in-ROS n (ex. warmup)",
]

OFFLINE_HEADERS = [
    "Model",
    "Precision",
    "Split",
    "n (ex. warmup)",
    "offline total_ms mean",
    "offline total_ms p50",
    "offline total_ms p95",
    "offline forward_ms mean",
    "offline forward_ms p50",
    "offline forward_ms p95",
    "offline prep_ms mean",
    "offline post_ms mean",
    "offline total_with_load_ms mean (I/O+model; not ROS e2e)",
    "Commit",
    "dirty",
    "Machine",
]


def _offline_cells(bench: dict[str, Any]) -> list[str]:
    s = bench["stats"]
    machine = bench["machine"] or {}
    host = machine.get("hostname") or PLACEHOLDER
    gpu = machine.get("gpu_name") or PLACEHOLDER
    commit = bench["inference_git_commit"] or PLACEHOLDER
    dirty = bench["git_dirty"]
    dirty_s = "false" if dirty is False else ("true" if dirty is True else PLACEHOLDER)
    return [
        bench["label"],
        bench["precision"].upper(),
        "v1.0-mini / mini_val",
        str(int(s["n_frames"])),
        fmt_ms(s["total_ms_mean"]),
        fmt_ms(s["total_ms_p50"]),
        fmt_ms(s["total_ms_p95"]),
        fmt_ms(s["forward_ms_mean"]),
        fmt_ms(s["forward_ms_p50"]),
        fmt_ms(s["forward_ms_p95"]),
        fmt_ms(s["prep_ms_mean"]),
        fmt_ms(s["post_ms_mean"]),
        fmt_ms(s["total_with_load_ms_mean"]),
        commit[:8] if isinstance(commit, str) and commit != PLACEHOLDER else commit,
        dirty_s,
        f"{host} / {gpu}",
    ]


def build_tables(
    pillar: dict[str, Any],
    voxel: dict[str, Any],
    prelim: dict[str, Any],
    acc: dict[str, dict[str, Any]],
    offline: list[dict[str, Any]],
) -> tuple[str, str]:
    def row(spec_ingested: dict[str, Any], acc_cell: str, *, latency: bool) -> list[str]:
        a = acc[acc_cell]
        cells = [
            spec_ingested["label"],
            spec_ingested["precision"].upper(),
            f"{a['mAP_4dp']:.4f}",
            f"{a['NDS_4dp']:.4f}",
            f"{a['seven_class_mAP']:.4f}",
        ]
        if latency:
            cells.extend(_latency_cells(spec_ingested["stats"], spec_ingested))
        else:
            cells.extend([PENDING] * 16)
        return cells

    fp16_spec = {"label": "Pillar FP16", "precision": "fp16"}
    rows = [
        row(pillar, "A1-mini", latency=True),
        row(voxel, "A2-mini", latency=True),
        row(fp16_spec, "A4-mini", latency=False),
    ]
    caption = (
        "Accuracy paired with in-ROS latency (MSI, RTX 2070, WSL). "
        "Split is nuScenes v1.0-mini mini_val (2 scenes, 81 samples); "
        "not comparable to official val or OpenPCDet zoo numbers. "
        "Headline mAP is official 10-class DetectionEval (detection_cvpr_2019). "
        "7-class mAP is supplementary. Accuracy is from offline dumps at "
        "perception 7cce4d7 (git_dirty=false). Latency and resources are from "
        "clean in-ROS runs at feat/ros2 6e3de9a (git_dirty=false), perception "
        "99df2c7. These in-ROS numbers are not Cap's offline detector bench; "
        "that bench is in a separate table below. Pillar FP16 has no in-ROS run yet."
    )
    md = []
    md.append("# Draft accuracy-vs-latency table (Nov 18, 2026; revised Nov 18)")
    md.append("")
    md.append("**Status:** draft for the Nov 18 handoff / Nov 19 talk. Not a Canvas submission.")
    md.append("**Timezone:** America/Los_Angeles.")
    md.append(
        "**Numbers:** every accuracy figure is from `experiments/runs/A{1,2,4}-mini/metrics.json` "
        "(official DetectionEval). Every in-ROS latency and resource figure is recomputed by "
        "`experiments/profiler_stats.py` from Horse's raw JSONL under "
        "`/workspace/cmpe249/ros2_ws/logs/`. Every offline bench figure is recomputed "
        "from Cap's `*_preload_per_frame.jsonl` under `/workspace/cmpe249/perception/results/`. "
        "In-ROS and offline numbers are never placed in the same column or row. "
        "Nothing here is estimated."
    )
    md.append("")
    md.append("## Accuracy and in-ROS latency (MSI, RTX 2070, WSL)")
    md.append("")
    md.append(to_markdown(HEADLINE_HEADERS, rows, caption=caption))
    md.append("")
    md.append("### In-ROS footnotes")
    md.append("")
    md.append(
        "1. **Split.** nuScenes `v1.0-mini` / `mini_val` is 2 scenes (`scene-0103`, "
        "`scene-0916`), 81 samples. These scores are not comparable to official val "
        "or to the published OpenPCDet zoo table."
    )
    md.append(
        "2. **Voxel0075 weights.** Community re-upload, SHA256 "
        "`147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182`, "
        "not verified against the official zoo file. The official OpenPCDet Drive "
        "link (`1XOHAWm1MPkCKr1gqmc3TWi5AYZgPsgxU`) returned HTTP 404. See "
        "`/workspace/cmpe249/perception/CHECKPOINTS.md`."
    )
    md.append(
        "3. **Pillar weights.** Official zoo PointPillar, SHA256 "
        "`955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a`."
    )
    md.append(
        "4. **Two commits.** Accuracy comes from offline prediction dumps at "
        f"perception `{PERCEPTION_ACC_COMMIT}` (`git_dirty=false`). "
        "In-ROS latency comes from ROS runs at "
        f"feat/ros2 `{ROS_CLEAN_COMMIT}` (`git_dirty=false`) with perception "
        f"`{PERCEPTION_ROS_COMMIT}` (clean, imported in place read-only). "
        "Those are different perception commits; both are named here on purpose."
    )
    md.append(
        "5. **In-ROS timer definitions** (from `centerpoint_ros/detector_node.py`, "
        "`_on_cloud`). `inference_ms` wraps only `self._predictor.predict(points)`, "
        "from `t_inf_start` to `t_inf_end` on the steady clock. `e2e_ms` runs from "
        "the receive callback (`t_receive` at the start of `_on_cloud`) to publish "
        "(`t_publish` after `Detection3DArray`, velocity, and markers are published), "
        "so it includes PointCloud2 unpacking (`self._unpack` / `unpack_for_predictor`), "
        "postprocessing (score filter plus building `Detection3DArray` and markers), "
        "and the publish calls. These are not the same timers as the offline bench."
    )
    md.append(
        "6. **Shared machine, unverified.** During the in-ROS runs the publisher, "
        "metrics logger, and RViz shared the MSI, and RViz shared the GPU. That is a "
        "plausible but unverified cause of the higher in-ROS numbers relative to the "
        "offline detector bench. It is not treated as a measured explanation."
    )
    md.append(
        "7. **ROS run caveats (both clean runs).** Each started on a freshly booted "
        "WSL VM with a cold page cache (detector load ~150 s pillar, ~137 s voxel; "
        "publisher was already looping, first detected `input_seq` is ~235). "
        "Publisher mean `stack_ms` was "
        f"{pillar['publisher']['mean_stack_ms']:.1f} ms (pillar) and "
        f"{voxel['publisher']['mean_stack_ms']:.1f} ms (voxel), so publishing ran "
        "below the 2 Hz keyframe target (see in-ROS pub. Hz). Each run was stopped by hand, "
        "so frame counts differ. Shutdown tracebacks in the launch logs come from "
        "Ctrl-C / RViz teardown, not from inference."
    )
    md.append(
        "8. **WSL resources.** On the MSI, CPU and host RAM describe the WSL VM, "
        "not Windows. `gpu_mem_mib` is device-wide, so the table shows peak minus "
        "the recorded idle baseline (both clean runs: baseline 515 MiB)."
    )
    md.append(
        "9. **10-class vs 7-class.** Official mAP averages all 10 classes, including "
        "three with 0 GT in mini_val (their AP is 0, which caps mini mAP at 0.7). "
        "The 7-class figure is supplementary only and is the unweighted mean of "
        "car, truck, bus, pedestrian, motorcycle, bicycle, and traffic_cone APs."
    )
    md.append(
        "10. **Displayed precision.** mAP / NDS / 7-class mAP are shown to four "
        "decimals (DetectionEval's usual print). Exact values are in "
        "`metrics.json`, `profiler_stats.json`, and the offline-bench stats files. "
        "Latency is shown to two decimals; rates to three."
    )
    md.append(
        "11. **Rates.** `in-ROS det. Hz` is `(n_frames_total - 1) / (t_publish_last - "
        "t_publish_first)` on the steady clock, including warmup frames. "
        "`in-ROS pub. Hz` is the publisher convention `(n_published - 1) / elapsed_s` "
        "from the launch-log Publisher summary, recomputed from the logged n and "
        "elapsed_s (not copied from the pre-rounded achieved_hz token)."
    )
    md.append(
        "12. **Score threshold mismatch, recorded not adjusted.** Offline dumps "
        "used `dump_score_threshold` 0.05; in-ROS runs used launch default 0.1. "
        "Accuracy and in-ROS latency are still paired in this table, with that "
        "difference disclosed. No number was adjusted to hide it."
    )
    md.append("")

    offline_rows = [_offline_cells(b) for b in offline]
    offline_cap = (
        "Offline detector bench (not in ROS), same clean mini_val dumps as A1/A2/A4. "
        "Source: Cap's --preload benches in perception/results (points in RAM, "
        "model calls back to back). Warmup is 10 untimed forwards on the first "
        "sample (and 10 more after the preload pass); those timings are not in the "
        "JSONL. n=81 timed mini_val samples. total_ms is prep+forward+post and "
        "excludes disk load; this is the field Cap quoted as about 72 ms (Pillar) "
        "and 148 ms (Voxel). total_with_load_ms is offline-only (load I/O + model) "
        "and is not ROS e2e. Perception 7cce4d7, git_dirty=false, MSI / RTX 2070. "
        "Pillar FP16 is included here because this offline bench is real and clean; "
        "it still has no in-ROS row above."
    )
    md.append("## Offline detector bench (not in ROS)")
    md.append("")
    md.append(to_markdown(OFFLINE_HEADERS, offline_rows, caption=offline_cap))
    md.append("")
    md.append("### Offline bench footnotes")
    md.append("")
    md.append(
        "1. **Timers** (from `perception/scripts/bench_mini.py`). "
        "`load_ms`: keyframe + (MAX_SWEEPS−1) padded sweeps read and aggregated "
        "(disk + numpy); with `--preload` this is measured during preload, not "
        "between model calls. `prep_ms`: `DatasetTemplate.prepare_data` + collate + "
        "host-to-device copy. `forward_ms`: `det._forward(batch)` (same code path "
        "as `predict()`), with `torch.cuda.synchronize()` before and after. "
        "`post_ms`: pred dict to numpy (device-to-host). `total_ms`: prep + forward "
        "+ post (model latency; excludes disk load). `total_with_load_ms`: load + "
        "total (offline-only I/O + model; not ROS e2e)."
    )
    md.append(
        "2. **What Cap quoted.** The “about 72 ms Pillar / 148 ms Voxel” figures "
        "are the preload `total_ms` means. Recomputed from the per-frame JSONL they "
        "are 72.43441906182763 ms (Pillar FP32) and 148.0491423209273 ms "
        "(Voxel0075 FP32), which match Cap's timing JSON and the results README "
        "values 72.4 / 148.0. They are not in-ROS inference or e2e."
    )
    md.append(
        "3. **Provenance.** All three benches: `--preload --warmup 10`, dataroot "
        "`/home/quoc/data/nuscenes`, eval_set `mini_val`, batch 1, nsweeps 10, "
        "perception `7cce4d79d04dd918be755748c3186571b5db2901`, `git_dirty=false`, "
        "machine MSI / NVIDIA GeForce RTX 2070, Thursday, Nov 12, 2026 "
        "(America/Los_Angeles). Commands are in each `timing_*_preload.json`."
    )
    md.append("")

    prelim_row = row(prelim, "A1-mini", latency=True)
    prelim_row[0] = "Pillar FP32 (PRELIM, dirty tree a8b279d)"
    prelim_cap = (
        "APPENDIX ONLY. Preliminary in-ROS Pillar FP32 run at feat/ros2 a8b279d, "
        "git_dirty=true. Same accuracy cell (A1-mini) as the headline Pillar FP32 "
        "row. Not a headline result; included so the dirty-tree run is not silently "
        "dropped. Recorded Thursday, Nov 12, 2026, 3:14–3:17 PM America/Los_Angeles."
    )
    md.append("## Appendix: preliminary in-ROS Pillar FP32 run (dirty tree, not headline)")
    md.append("")
    md.append(to_markdown(HEADLINE_HEADERS, [prelim_row], caption=prelim_cap))
    md.append("")
    md.append(
        "Prelim provenance: ros2_ws `a8b279dcf37ef2df75b0abe9e7b13adc95b26ba0`, "
        "`git_dirty=true` (uncommitted change was the notes launch arg, later "
        "committed as 6e3de9a). Perception `99df2c7` (clean). Validator PASS. "
        "GPU baseline 498 MiB, peak 2146 MiB. This row stays here, not above. "
        "These are still in-ROS numbers, not the offline bench."
    )
    md.append("")

    md.append("## Exact recomputed values (unrounded)")
    md.append("")
    md.append("Official 10-class DetectionEval (from `metrics.json`):")
    md.append("")
    for cell, a in acc.items():
        md.append(
            f"- **{cell}:** mAP `{a['mAP']}`, NDS `{a['NDS']}`, "
            f"7-class mAP `{a['seven_class_mAP']}`"
        )
    md.append("")
    md.append("In-ROS latency/resource (recomputed from JSONL; matches each run's summary block):")
    md.append("")
    for ingested in (pillar, voxel, prelim):
        s = ingested["stats"]
        md.append(
            f"- **{ingested['run_id']}** "
            f"(validator {ingested['validator_status']}, "
            f"summary mismatches {len(ingested['summary_mismatches'])}): "
            f"n={s['n_frames']} used / {s['n_frames_warmup']} warmup / "
            f"{s['n_frames_total']} total; "
            f"in-ROS inference mean/p50/p95 = {s['inference_mean_ms']} / "
            f"{s['inference_p50_ms']} / {s['inference_p95_ms']}; "
            f"in-ROS e2e mean/p50/p95 = {s['e2e_mean_ms']} / {s['e2e_p50_ms']} / "
            f"{s['e2e_p95_ms']}; "
            f"det. Hz (all frames, n−1 over publish span) = {s['detection_hz']}; "
            f"pub. Hz (recomputed) = {ingested['publisher']['achieved_hz_recomputed']} "
            f"(n={ingested['publisher']['n_published']}, "
            f"elapsed_s={ingested['publisher']['elapsed_s']}); "
            f"dropped={s['dropped_frames']} (input_seq audit={ingested['audited_dropped_frames']}); "
            f"GPU peak={s['gpu_mem_mib_peak']} baseline={s['gpu_mem_baseline_mib']} "
            f"delta={s['gpu_mem_mib_peak_minus_baseline']}; "
            f"CPU proc/sys mean = {s['cpu_process_percent_mean']} / "
            f"{s['cpu_system_percent_mean']}."
        )
    md.append("")
    md.append("Offline detector bench (recomputed from `*_preload_per_frame.jsonl`; matches each timing JSON):")
    md.append("")
    for bench in offline:
        s = bench["stats"]
        md.append(
            f"- **{bench['cell']} {bench['label']}** "
            f"(preload={bench['preload']}, warmup_forwards_on_first_sample="
            f"{bench['warmup_forwards_on_first_sample']}, n={s['n_frames']}, "
            f"identity_mismatches={s['row_identity_mismatches']}, "
            f"summary mismatches {len(bench['summary_mismatches'])}, "
            f"commit {bench['inference_git_commit']}, git_dirty={bench['git_dirty']}): "
            f"total_ms mean/p50/p95 = {s['total_ms_mean']} / {s['total_ms_p50']} / {s['total_ms_p95']}; "
            f"forward_ms mean/p50/p95 = {s['forward_ms_mean']} / {s['forward_ms_p50']} / {s['forward_ms_p95']}; "
            f"prep_ms mean = {s['prep_ms_mean']}; post_ms mean = {s['post_ms_mean']}; "
            f"load_ms mean = {s['load_ms_mean']}; "
            f"total_with_load_ms mean/p50/p95 = {s['total_with_load_ms_mean']} / "
            f"{s['total_with_load_ms_p50']} / {s['total_with_load_ms_p95']} "
            f"(offline-only; not ROS e2e)."
        )
    md.append("")

    tex_parts = [
        to_latex(
            HEADLINE_HEADERS,
            rows,
            caption=(
                "Accuracy vs in-ROS latency (MSI, RTX 2070, WSL) on nuScenes "
                "v1.0-mini mini_val (not comparable to official val). Headline mAP "
                "is official 10-class; 7-class mAP is supplementary. Accuracy from "
                "perception 7cce4d7; in-ROS latency from clean ROS runs at feat/ros2 "
                "6e3de9a, perception 99df2c7. Pillar FP16 in-ROS latency is pending. "
                "Offline detector-bench numbers are in a separate table. "
                "See the Markdown draft for full footnotes."
            ),
            label="tab:draft-acc-lat-nov18-in-ros",
        ),
        to_latex(
            OFFLINE_HEADERS,
            offline_rows,
            caption=(
                "Offline detector bench (not in ROS) from Cap's --preload "
                "mini_val benches at perception 7cce4d7 (git dirty false), MSI / "
                "RTX 2070. total_ms is prep+forward+post and is the field quoted "
                "as about 72 ms (Pillar) and 148 ms (Voxel). total_with_load_ms is "
                "offline-only and is not ROS e2e. Pillar FP16 is included here only."
            ),
            label="tab:draft-offline-bench-nov18",
        ),
        to_latex(
            HEADLINE_HEADERS,
            [prelim_row],
            caption=(
                "Appendix only. Preliminary in-ROS Pillar FP32 run at feat/ros2 a8b279d "
                "(git dirty). Not a headline result. Not the offline bench."
            ),
            label="tab:draft-acc-lat-nov18-prelim",
        ),
    ]
    tex = (
        "% Draft accuracy-vs-latency tables, Nov 18, 2026 (revised to separate in-ROS and offline).\n"
        "% Requires booktabs and graphicx (\\resizebox). Generated; do not hand-edit numbers.\n"
        "% Split: nuScenes v1.0-mini mini_val; not zoo-comparable.\n"
        "% In-ROS and offline detector-bench numbers are in separate tables on purpose.\n\n"
        + "\n".join(tex_parts)
    )
    return "\n".join(md), tex


def write_plot(pillar: dict[str, Any], voxel: dict[str, Any], acc: dict[str, dict[str, Any]]) -> Path:
    series = [
        {
            "label": "Pillar FP32 (in-ROS)",
            "mAP": acc["A1-mini"]["mAP"],
            "e2e_p50_ms": pillar["stats"]["e2e_p50_ms"],
            "e2e_p95_ms": pillar["stats"]["e2e_p95_ms"],
        },
        {
            "label": "Voxel0075 FP32 (in-ROS)",
            "mAP": acc["A2-mini"]["mAP"],
            "e2e_p50_ms": voxel["stats"]["e2e_p50_ms"],
            "e2e_p95_ms": voxel["stats"]["e2e_p95_ms"],
        },
    ]
    out = RUNS_DIR / "accuracy_vs_latency_mini_val.pdf"
    plot_accuracy_vs_latency(
        series,
        output=out,
        placeholder=False,
        title=IN_ROS_PLOT_TITLE,
        xlabel=IN_ROS_PLOT_XLABEL,
        ylabel=IN_ROS_PLOT_YLABEL,
    )
    return out


def write_offline_stats(benches: list[dict[str, Any]]) -> Path:
    folder = RUNS_DIR / "offline_bench_preload"
    folder.mkdir(parents=True, exist_ok=True)
    payload = []
    for bench in benches:
        payload.append(
            {
                "cell": bench["cell"],
                "label": bench["label"],
                "model": bench["model"],
                "precision": bench["precision"],
                "preload": bench["preload"],
                "warmup_forwards_on_first_sample": bench["warmup_forwards_on_first_sample"],
                "inference_git_commit": bench["inference_git_commit"],
                "git_dirty": bench["git_dirty"],
                "checkpoint_sha256": bench["checkpoint_sha256"],
                "machine": bench["machine"],
                "command": bench["command"],
                "dump_timestamp": bench["dump_timestamp"],
                "sources": bench["sources"],
                "stats": bench["stats"],
                "summary_mismatches": bench["summary_mismatches"],
            }
        )
        (folder / f"{bench['cell']}_preload_stats.json").write_text(
            json.dumps(payload[-1], indent=2) + "\n", encoding="utf-8"
        )
    manifest = {
        "schema_version": "1.0",
        "label": "offline-detector-bench",
        "not_in_ros": True,
        "notes": (
            "Recomputed from Cap's --preload per-frame JSONL next to the clean "
            "A1/A2/A4 dumps. Not in-ROS. total_with_load_ms is offline-only."
        ),
        "benches": [
            {"cell": b["cell"], "frames": b["sources"]["frames"]["path"]} for b in benches
        ],
    }
    path = folder / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return folder


def main() -> int:
    acc = {cell: load_accuracy(cell) for cell in ("A1-mini", "A2-mini", "A4-mini")}
    pillar = ingest_run(CLEAN_RUNS["pillar"])
    voxel = ingest_run(CLEAN_RUNS["voxel"])
    prelim = ingest_run(PRELIM_RUN)
    for ingested in (pillar, voxel, prelim):
        if ingested["validator_status"] != "PASS":
            raise SystemExit(f"validator FAIL for {ingested['run_id']}: {ingested['validation']}")
        if ingested["summary_mismatches"]:
            raise SystemExit(
                f"summary mismatch for {ingested['run_id']}: {ingested['summary_mismatches']}"
            )
        write_run_folder(ingested, acc.get(ingested["accuracy_cell"]))
        print(
            f"{ingested['run_id']}: validator={ingested['validator_status']} "
            f"mismatches={len(ingested['summary_mismatches'])} "
            f"n={ingested['stats']['n_frames']} "
            f"e2e_p50={ingested['stats']['e2e_p50_ms']}"
        )

    offline = [ingest_offline_bench(spec) for spec in OFFLINE_BENCHES]
    write_offline_stats(offline)
    for bench in offline:
        s = bench["stats"]
        print(
            f"offline {bench['cell']}: total_ms mean={s['total_ms_mean']} "
            f"forward_ms mean={s['forward_ms_mean']} n={s['n_frames']} "
            f"commit={bench['inference_git_commit']} dirty={bench['git_dirty']}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md, tex = build_tables(pillar, voxel, prelim, acc, offline)
    md_path = RESULTS_DIR / "draft_table_nov18.md"
    tex_path = RESULTS_DIR / "draft_table_nov18.tex"
    md_path.write_text(md, encoding="utf-8")
    tex_path.write_text(tex, encoding="utf-8")
    plot_path = write_plot(pillar, voxel, acc)
    print(f"wrote {md_path}")
    print(f"wrote {tex_path}")
    print(f"wrote {plot_path}")
    placeholder = RUNS_DIR / "accuracy_vs_latency_PLACEHOLDER.pdf"
    print(f"placeholder kept at {placeholder} exists={placeholder.is_file()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
