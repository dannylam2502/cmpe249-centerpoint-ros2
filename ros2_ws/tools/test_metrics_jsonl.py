#!/usr/bin/env python3
"""ROS-free checks for the v1 JSONL writer, token map, and timing helpers.

All constructed records are SYNTHETIC test fixtures, not measured runs.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "metrics_logger"))
sys.path.insert(0, str(ROOT / "src" / "centerpoint_ros"))
sys.path.insert(0, str(ROOT / "src" / "nuscenes_publisher"))

from centerpoint_ros.timing import (  # noqa: E402
    ms_from_ns_span,
    sensor_to_publish_ms,
    update_dropped_frames,
)
from metrics_logger.tokens import load_token_index, lookup_sample_token  # noqa: E402
from metrics_logger.writer import (  # noqa: E402
    CLOCK,
    SCHEMA_VERSION,
    JsonlRunWriter,
    frame_record,
    resource_record,
    summary_from_frames,
)
from nuscenes_publisher.tokens import TokenLog, token_record, tokens_path  # noqa: E402

EVAL_SCHEMAS = Path("/workspace/cmpe249/eval_work/experiments")


def _run_meta(run_id: str, notes: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "run",
        "run_id": run_id,
        "model": "pillar",
        "precision": "fp32",
        "machine": {
            "id": "synthetic-test-host",
            "hostname": "synthetic-test-host",
            "gpu_name": None,
            "gpu_mem_total_mib": None,
            "cpu_model": None,
            "host_ram_total_mib": None,
            "resource_scope": "other",
            "resource_scope_note": None,
        },
        "git_commit": None,
        "git_dirty": None,
        "config": {
            "score_threshold": 0.3,
            "nsweeps": None,
            "point_cloud_range": None,
            "launch_file": None,
            "node_name": "centerpoint_node",
        },
        "checkpoint_sha256": None,
        "ros_rate_hz": 2.0,
        "warmup_frames_excluded": 1,
        "batch_size": 1,
        "dropped_frames": None,
        "gpu_mem_baseline_mib": 128.0,
        "resource_sample_hz": 10.0,
        "topic_in": "/lidar/points",
        "topic_out": "/detections",
        "topic_metrics": "/perception/metrics",
        "tokens_path": None,
        "clock": dict(CLOCK),
        "tools": {
            "kind": "python_sidecar",
            "subscribes": "/perception/metrics",
            "message_type": "cmpe249_msgs/PerceptionMetrics",
            "topic_contract": "ros2_ws/TOPIC_CONTRACT.md",
            "sample_hz": 10.0,
            "gpu": None,
            "cpu_ram": None,
            "output": "jsonl",
        },
        "started_at": "2026-11-12T20:00:00.000Z",
        "finished_at": None,
        "notes": notes,
    }


def test_timing_helpers():
    if abs(ms_from_ns_span(1_000_000_000, 1_002_500_000) - 2.5) > 1e-9:
        raise AssertionError("ms_from_ns_span")
    if not math.isnan(sensor_to_publish_ms(0, 0, 10, 0)):
        raise AssertionError("zero stamp should be NaN")
    if not math.isnan(sensor_to_publish_ms(0, 0, 10, 0)):
        raise AssertionError("zero stamp")
    # dataset-epoch style: years of delta -> NaN
    if not math.isnan(sensor_to_publish_ms(1_500_000_000, 0, 1_800_000_000, 0)):
        raise AssertionError("huge delta should be NaN")
    val = sensor_to_publish_ms(10, 0, 10, 5_000_000)
    if abs(val - 5.0) > 1e-6:
        raise AssertionError(f"sensor_to_publish_ms {val}")
    dropped, last = update_dropped_frames(None, 2, 0)
    if dropped != 0 or last != 2:
        raise AssertionError("first seq is baseline")
    dropped, last = update_dropped_frames(last, 5, dropped)
    if dropped != 2 or last != 5:
        raise AssertionError(f"gap 3,4 should add 2, got {dropped}")
    dropped, last = update_dropped_frames(last, 4, dropped)
    if dropped != 2:
        raise AssertionError("backwards seq must not reduce dropped")


def test_token_map_and_join(tmp: Path):
    run_id = "synthetic_token_test"
    path = tokens_path(tmp, run_id)
    log = TokenLog(path)
    rec = token_record(
        run_id=run_id,
        header_stamp_sec=12,
        header_stamp_nsec=34,
        sample_token="tok_abc",
    )
    if rec != {
        "record_type": "token_map",
        "run_id": run_id,
        "header_stamp_sec": 12,
        "header_stamp_nsec": 34,
        "sample_token": "tok_abc",
    }:
        raise AssertionError(f"token record must be exact v1 shape, got {rec}")
    log.write(rec)
    log.write(
        token_record(
            run_id=run_id,
            header_stamp_sec=12,
            header_stamp_nsec=99,
            sample_token=None,
        )
    )
    log.close()
    index = load_token_index(path)
    if lookup_sample_token(index, 12, 34) != "tok_abc":
        raise AssertionError("exact (sec,nsec) join failed")
    if lookup_sample_token(index, 12, 99) is not None:
        raise AssertionError("null token must stay null")
    if lookup_sample_token(index, 12, 35) is not None:
        raise AssertionError("must not fuzzy-match neighboring nsec")


def test_jsonl_writer_synthetic(tmp: Path):
    notes = "SYNTHETIC test inputs, not a measured run."
    run_id = "synthetic_writer_test"
    path = tmp / f"{run_id}.jsonl"
    writer = JsonlRunWriter(path, _run_meta(run_id, notes))

    t0 = 1_000_000_000
    # Frame 0: warmup, bag playback -> sensor_to_publish_ms must be JSON null
    writer.write_frame(
        frame_record(
            run_id=run_id,
            frame_index=0,
            warmup=True,
            t_receive_ns=t0,
            t_preprocess_start_ns=t0 + 1000,
            t_preprocess_end_ns=t0 + 2000,
            t_inference_start_ns=t0 + 2000,
            t_inference_end_ns=t0 + 12_000,
            t_postprocess_start_ns=t0 + 12_000,
            t_postprocess_end_ns=t0 + 13_000,
            t_publish_ns=t0 + 13_000,
            e2e_ms=ms_from_ns_span(t0, t0 + 13_000),
            preprocess_ms=ms_from_ns_span(t0 + 1000, t0 + 2000),
            inference_ms=ms_from_ns_span(t0 + 2000, t0 + 12_000),
            postprocess_ms=ms_from_ns_span(t0 + 12_000, t0 + 13_000),
            n_points=10,
            n_detections=1,
            sample_token=None,
            sensor_to_publish_ms=15.0,  # would be a number, but bag_playback forces null
            input_seq=0,
            header_stamp_sec=12,
            header_stamp_nsec=34,
            bag_playback=True,
        )
    )
    t1 = t0 + 50_000_000
    writer.write_frame(
        frame_record(
            run_id=run_id,
            frame_index=1,
            warmup=False,
            t_receive_ns=t1,
            t_preprocess_start_ns=t1 + 1000,
            t_preprocess_end_ns=t1 + 2000,
            t_inference_start_ns=t1 + 2000,
            t_inference_end_ns=t1 + 8_000,
            t_postprocess_start_ns=t1 + 8_000,
            t_postprocess_end_ns=t1 + 9_000,
            t_publish_ns=t1 + 9_000,
            e2e_ms=ms_from_ns_span(t1, t1 + 9_000),
            preprocess_ms=ms_from_ns_span(t1 + 1000, t1 + 2000),
            inference_ms=ms_from_ns_span(t1 + 2000, t1 + 8_000),
            postprocess_ms=ms_from_ns_span(t1 + 8_000, t1 + 9_000),
            n_points=11,
            n_detections=2,
            sample_token="tok_abc",
            sensor_to_publish_ms=4.5,
            input_seq=2,  # gap from 0 -> dropped later in summary
            header_stamp_sec=12,
            header_stamp_nsec=99,
            bag_playback=False,
        )
    )
    # Resource sample with unavailable GPU/CPU left as null (not 0).
    writer.write_resource(
        resource_record(
            run_id=run_id,
            t_wall="2026-11-12T20:00:01.000Z",
            t_mono_ns=t1 + 1000,
            cpu_process_percent=None,
            cpu_system_percent=None,
            host_ram_process_mib=None,
            host_ram_system_used_mib=None,
            gpu_util_percent=None,
            gpu_mem_mib=None,
            tool="none",
            gpu_index=None,
            gpu_temp_c=None,
            gpu_clock_mhz=None,
        )
    )
    # A second sample with synthetic but finite host figures (clearly test-only).
    writer.write_resource(
        resource_record(
            run_id=run_id,
            t_wall="2026-11-12T20:00:01.100Z",
            t_mono_ns=t1 + 2000,
            cpu_process_percent=12.5,
            cpu_system_percent=8.0,
            host_ram_process_mib=256.0,
            host_ram_system_used_mib=1024.0,
            gpu_util_percent=None,
            gpu_mem_mib=200.0,
            tool="psutil",
            gpu_index=0,
            gpu_temp_c=None,
            gpu_clock_mhz=None,
        )
    )
    writer.close(finished_at="2026-11-12T20:00:02.000Z", dropped_frames=1)

    lines = path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    if first["record_type"] != "run" or first["schema_version"] != "1.0":
        raise AssertionError(f"first line must be run/1.0, got {first.get('schema_version')}")
    if first["notes"] != notes:
        raise AssertionError("synthetic marker missing from run notes")
    if "gpu_mem_baseline_mib" not in first:
        raise AssertionError("baseline must live on the run record")
    if first["gpu_mem_baseline_mib"] != 128.0:
        raise AssertionError("baseline value")
    frames = [json.loads(x) for x in lines if json.loads(x).get("record_type") == "frame"]
    if frames[0]["sensor_to_publish_ms"] is not None:
        raise AssertionError("bag playback must write JSON null for sensor_to_publish_ms")
    if frames[0]["warmup"] is not True:
        raise AssertionError("first frame should be warmup")
    if frames[1]["sensor_to_publish_ms"] != 4.5:
        raise AssertionError("non-bag frame should keep the value")
    if frames[1]["header_stamp_sec"] != 12 or frames[1]["header_stamp_nsec"] != 99:
        raise AssertionError("header_stamp fields")
    # e2e invariant
    expected = (frames[1]["t_publish_ns"] - frames[1]["t_receive_ns"]) / 1e6
    if abs(expected - frames[1]["e2e_ms"]) > 0.01:
        raise AssertionError("e2e_ms mismatch")
    resources = [json.loads(x) for x in lines if json.loads(x).get("record_type") == "resource"]
    if "gpu_mem_baseline_mib" in resources[0]:
        raise AssertionError("baseline must not appear on resource samples")
    if resources[0]["gpu_util_percent"] is not None or resources[0]["cpu_process_percent"] is not None:
        raise AssertionError("unavailable sensors must be null, not 0")
    if "t_wall" not in resources[0] or not isinstance(resources[0]["t_mono_ns"], int):
        raise AssertionError("resource samples need t_wall and t_mono_ns")
    last = json.loads(lines[-1])
    if last["record_type"] != "summary":
        raise AssertionError("last line should be summary")
    if last["dropped_frames"] != 1:
        raise AssertionError("summary dropped_frames")
    if last["n_frames_warmup"] != 1 or last["n_frames"] != 1:
        raise AssertionError("warmup exclusion counts")
    # peak - baseline
    if last["gpu_mem_mib_peak"] != 200.0:
        raise AssertionError("peak")
    if last["gpu_mem_mib_peak_minus_baseline"] != 72.0:
        raise AssertionError("peak minus baseline")

    bundled = json.loads((tmp / f"{run_id}.json").read_text(encoding="utf-8"))
    if bundled["dropped_frames"] != 1:
        raise AssertionError("bundled run metadata should get final dropped_frames")
    if bundled["finished_at"] != "2026-11-12T20:00:02.000Z":
        raise AssertionError("finished_at")
    if "SYNTHETIC" not in bundled["notes"]:
        raise AssertionError("bundled notes must mark synthetic")
    return bundled


def test_ricku_validator(bundled: dict, token_dir: Path):
    if not EVAL_SCHEMAS.is_dir():
        print("Ricku validator not on this box; skipped.")
        return
    sys.path.insert(0, str(EVAL_SCHEMAS.parent))
    from experiments.schemas import (  # type: ignore
        validate_profiler_run,
        validate_token_map_record,
    )

    errors = validate_profiler_run(bundled, allow_empty=False)
    if errors:
        raise AssertionError("validate_profiler_run failed:\n" + "\n".join(errors))
    token_file = token_dir / "synthetic_token_test_tokens.jsonl"
    for line in token_file.read_text(encoding="utf-8").splitlines():
        terr = validate_token_map_record(json.loads(line))
        if terr:
            raise AssertionError("validate_token_map_record failed:\n" + "\n".join(terr))


def main() -> int:
    tmp = Path("/tmp/cmpe249_metrics_jsonl_tests")
    tmp.mkdir(parents=True, exist_ok=True)
    test_timing_helpers()
    test_token_map_and_join(tmp)
    bundled = test_jsonl_writer_synthetic(tmp)
    test_ricku_validator(bundled, tmp)
    print("All SYNTHETIC JSONL / token / timing checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
