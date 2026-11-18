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
    compare_to_summary,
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
RUNS_DIR = _ROOT / "experiments" / "runs"
RESULTS_DIR = _ROOT / "experiments" / "results"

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

PENDING = "pending (no ROS run)"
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
    "e2e mean (ms)",
    "e2e p50 (ms)",
    "e2e p95 (ms)",
    "infer mean (ms)",
    "infer p50 (ms)",
    "infer p95 (ms)",
    "det. Hz",
    "pub. Hz",
    "CPU proc %",
    "CPU sys %",
    "GPU util %",
    "GPU mem peak−base (MiB)",
    "RAM proc peak (MiB)",
    "RAM sys used peak (MiB)",
    "dropped",
    "n (ex. warmup)",
]


def build_tables(
    pillar: dict[str, Any],
    voxel: dict[str, Any],
    prelim: dict[str, Any],
    acc: dict[str, dict[str, Any]],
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
        "Draft accuracy-vs-latency table for the Nov 18 handoff. "
        "Split is nuScenes v1.0-mini mini_val (2 scenes, 81 samples); "
        "not comparable to official val or OpenPCDet zoo numbers. "
        "Headline mAP is official 10-class DetectionEval (detection_cvpr_2019). "
        "7-class mAP is supplementary (mean of the seven classes with mini_val GT; "
        "excludes trailer, construction_vehicle, and barrier). "
        "Accuracy is from offline dumps at perception 7cce4d7 (git_dirty=false). "
        "Latency and resources are from clean ROS runs at feat/ros2 6e3de9a "
        "(git_dirty=false), perception 99df2c7, MSI / RTX 2070 under WSL. "
        "Pillar FP16 has no ROS run yet."
    )
    md = []
    md.append("# Draft accuracy-vs-latency table (Nov 18, 2026)")
    md.append("")
    md.append("**Status:** draft for the Nov 18 handoff / Nov 19 talk. Not a Canvas submission.")
    md.append("**Timezone:** America/Los_Angeles.")
    md.append(
        "**Numbers:** every accuracy figure is from `experiments/runs/A{1,2,4}-mini/metrics.json` "
        "(official DetectionEval). Every latency and resource figure is recomputed by "
        "`experiments/profiler_stats.py` from Horse's raw JSONL frames and resource "
        "records under `/workspace/cmpe249/ros2_ws/logs/`. Nothing here is estimated."
    )
    md.append("")
    md.append("## Headline (clean ROS runs at feat/ros2 `6e3de9a`)")
    md.append("")
    md.append(to_markdown(HEADLINE_HEADERS, rows, caption=caption))
    md.append("")
    md.append("### Footnotes")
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
        "Latency comes from ROS runs at "
        f"feat/ros2 `{ROS_CLEAN_COMMIT}` (`git_dirty=false`) with perception "
        f"`{PERCEPTION_ROS_COMMIT}` (clean, imported in place read-only). "
        "Those are different perception commits; both are named here on purpose."
    )
    md.append(
        "5. **ROS run caveats (both clean runs).** Each started on a freshly booted "
        "WSL VM with a cold page cache (detector load ~150 s pillar, ~137 s voxel; "
        "publisher was already looping, first detected `input_seq` is ~235). "
        "Publisher mean `stack_ms` was "
        f"{pillar['publisher']['mean_stack_ms']:.1f} ms (pillar) and "
        f"{voxel['publisher']['mean_stack_ms']:.1f} ms (voxel), so publishing ran "
        "below the 2 Hz keyframe target (see pub. Hz). Each run was stopped by hand, "
        "so frame counts differ. Shutdown tracebacks in the launch logs come from "
        "Ctrl-C / RViz teardown, not from inference."
    )
    md.append(
        "6. **WSL resources.** On the MSI, CPU and host RAM describe the WSL VM, "
        "not Windows. `gpu_mem_mib` is device-wide, so the table shows peak minus "
        "the recorded idle baseline (both clean runs: baseline 515 MiB)."
    )
    md.append(
        "7. **10-class vs 7-class.** Official mAP averages all 10 classes, including "
        "three with 0 GT in mini_val (their AP is 0, which caps mini mAP at 0.7). "
        "The 7-class figure is supplementary only and is the unweighted mean of "
        "car, truck, bus, pedestrian, motorcycle, bicycle, and traffic_cone APs."
    )
    md.append(
        "8. **Displayed precision.** mAP / NDS / 7-class mAP are shown to four "
        "decimals (DetectionEval's usual print). Exact values are in "
        "`metrics.json` and `profiler_stats.json`. Latency is shown to two decimals; "
        "rates to three."
    )
    md.append(
        "9. **Rates.** `det. Hz` is `(n_frames_total - 1) / (t_publish_last - "
        "t_publish_first)` on the steady clock, including warmup frames. "
        "`pub. Hz` is the publisher convention `(n_published - 1) / elapsed_s` "
        "from the launch-log Publisher summary, recomputed from the logged n and "
        "elapsed_s (not copied from the pre-rounded achieved_hz token)."
    )
    md.append(
        "10. **Score threshold mismatch, recorded not adjusted.** Offline dumps "
        "used `dump_score_threshold` 0.05; ROS runs used launch default 0.1. "
        "Accuracy and latency are still paired in this draft table, with that "
        "difference disclosed. No number was adjusted to hide it."
    )
    md.append("")

    prelim_row = row(prelim, "A1-mini", latency=True)
    prelim_row[0] = "Pillar FP32 (PRELIM, dirty tree a8b279d)"
    prelim_cap = (
        "APPENDIX ONLY. Preliminary Pillar FP32 ROS run at feat/ros2 a8b279d, "
        "git_dirty=true. Same accuracy cell (A1-mini) as the headline Pillar FP32 "
        "row. Not a headline result; included so the dirty-tree run is not silently "
        "dropped. Recorded Thursday, Nov 12, 2026, 3:14–3:17 PM America/Los_Angeles."
    )
    md.append("## Appendix: preliminary Pillar FP32 run (dirty tree, not headline)")
    md.append("")
    md.append(to_markdown(HEADLINE_HEADERS, [prelim_row], caption=prelim_cap))
    md.append("")
    md.append(
        "Prelim provenance: ros2_ws `a8b279dcf37ef2df75b0abe9e7b13adc95b26ba0`, "
        "`git_dirty=true` (uncommitted change was the notes launch arg, later "
        "committed as 6e3de9a). Perception `99df2c7` (clean). Validator PASS. "
        "GPU baseline 498 MiB, peak 2146 MiB. This row stays here, not above."
    )
    md.append("")

    # Exact (unrounded) block for audit.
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
    md.append("ROS latency/resource (recomputed from JSONL; matches each run's summary block):")
    md.append("")
    for ingested in (pillar, voxel, prelim):
        s = ingested["stats"]
        md.append(
            f"- **{ingested['run_id']}** "
            f"(validator {ingested['validator_status']}, "
            f"summary mismatches {len(ingested['summary_mismatches'])}): "
            f"n={s['n_frames']} used / {s['n_frames_warmup']} warmup / "
            f"{s['n_frames_total']} total; "
            f"inference mean/p50/p95 = {s['inference_mean_ms']} / "
            f"{s['inference_p50_ms']} / {s['inference_p95_ms']}; "
            f"e2e mean/p50/p95 = {s['e2e_mean_ms']} / {s['e2e_p50_ms']} / "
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

    tex_parts = [
        to_latex(
            HEADLINE_HEADERS,
            rows,
            caption=(
                "Draft accuracy vs.\\ latency on nuScenes v1.0-mini mini_val "
                "(not comparable to official val). Headline mAP is official 10-class; "
                "7-class mAP is supplementary. Accuracy from perception 7cce4d7; "
                "latency from clean ROS runs at feat/ros2 6e3de9a, perception 99df2c7. "
                "Pillar FP16 ROS latency is pending. See the Markdown draft for full footnotes."
            ),
            label="tab:draft-acc-lat-nov18",
        ),
        to_latex(
            HEADLINE_HEADERS,
            [prelim_row],
            caption=(
                "Appendix only. Preliminary Pillar FP32 ROS run at feat/ros2 a8b279d "
                "(git dirty). Not a headline result."
            ),
            label="tab:draft-acc-lat-nov18-prelim",
        ),
    ]
    # booktabs is already used by to_latex (top/mid/bottomrule).
    tex = (
        "% Draft accuracy-vs-latency tables, Nov 18, 2026.\n"
        "% Requires booktabs and graphicx (\\resizebox). Generated; do not hand-edit numbers.\n"
        "% Split: nuScenes v1.0-mini mini_val; not zoo-comparable.\n\n"
        + "\n".join(tex_parts)
    )
    return "\n".join(md), tex


def write_plot(pillar: dict[str, Any], voxel: dict[str, Any], acc: dict[str, dict[str, Any]]) -> Path:
    series = [
        {
            "label": "Pillar FP32",
            "mAP": acc["A1-mini"]["mAP"],
            "e2e_p50_ms": pillar["stats"]["e2e_p50_ms"],
            "e2e_p95_ms": pillar["stats"]["e2e_p95_ms"],
        },
        {
            "label": "Voxel0075 FP32",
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
        title=(
            "10-class mAP vs e2e p50 latency\n"
            "nuScenes v1.0-mini mini_val (not zoo-comparable); whiskers to e2e p95"
        ),
        xlabel="End-to-end p50 latency (ms), whisker to p95",
        ylabel="10-class mAP (mini_val)",
    )
    return out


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

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md, tex = build_tables(pillar, voxel, prelim, acc)
    md_path = RESULTS_DIR / "draft_table_nov18.md"
    tex_path = RESULTS_DIR / "draft_table_nov18.tex"
    md_path.write_text(md, encoding="utf-8")
    tex_path.write_text(tex, encoding="utf-8")
    plot_path = write_plot(pillar, voxel, acc)
    print(f"wrote {md_path}")
    print(f"wrote {tex_path}")
    print(f"wrote {plot_path}")
    # Leave the old placeholder file in place, named as such.
    placeholder = RUNS_DIR / "accuracy_vs_latency_PLACEHOLDER.pdf"
    print(f"placeholder kept at {placeholder} exists={placeholder.is_file()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
