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
from metrics_logger.models import EvalModelError, resolve_run_model  # noqa: E402
from metrics_logger.tokens import (  # noqa: E402
    load_token_index,
    lookup_sample_token,
    token_map_run_id_matches,
)
from metrics_logger.writer import (  # noqa: E402
    CLOCK,
    SCHEMA_VERSION,
    STUB_RUN_NOTE,
    JsonlRunWriter,
    frame_record,
    resource_record,
    summary_from_frames,
)
from nuscenes_publisher.tokens import TokenLog, token_record, tokens_path  # noqa: E402

_REPO_EXPERIMENTS = ROOT.parent / "experiments"
EVAL_SCHEMAS = (
    _REPO_EXPERIMENTS
    if (_REPO_EXPERIMENTS / "schemas.py").is_file()
    else Path("/workspace/cmpe249/eval_work/experiments")
)


def _run_meta(run_id: str, notes: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "run",
        "run_id": run_id,
        "model": "pillar",
        "ros_model_param": "pillar",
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
    # Shared token map: launch run_id is a prefix of the frame run_id at '_'.
    if not token_map_run_id_matches(run_id, run_id):
        raise AssertionError("equal run_ids must match")
    if not token_map_run_id_matches(run_id, run_id + "_pillar"):
        raise AssertionError("prefix at '_' boundary must match")
    if token_map_run_id_matches(run_id, run_id + "def"):
        raise AssertionError("prefix without '_' boundary must not match")
    if lookup_sample_token(index, 12, 34, frame_run_id=run_id + "_voxel") != "tok_abc":
        raise AssertionError("stamp join must succeed when token run_id prefixes the frame run_id")
    if lookup_sample_token(index, 12, 34, frame_run_id="other_run") is not None:
        raise AssertionError("must not join a token map from an unrelated run_id")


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
    for fr in frames:
        if "dropped_frames" in fr:
            raise AssertionError("dropped_frames must not appear on frame records")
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


def test_resolve_run_model():
    model, ros = resolve_run_model("", "pillar")
    if model != "pillar" or ros != "pillar":
        raise AssertionError(f"pillar default {model} {ros}")
    model, ros = resolve_run_model("voxel0075", "voxel")
    if model != "voxel0075" or ros != "voxel":
        raise AssertionError(f"voxel0075 {model} {ros}")
    try:
        resolve_run_model("voxel", "voxel")
    except EvalModelError as exc:
        if "bare ROS param" not in str(exc) or "voxel0075" not in str(exc):
            raise AssertionError(f"bare voxel message unclear: {exc}")
    else:
        raise AssertionError("bare eval_model='voxel' must raise")
    try:
        resolve_run_model("", "voxel")
        resolve_run_model(None, "voxel")
    except EvalModelError as exc:
        if "required for a voxel run" not in str(exc):
            raise AssertionError(f"missing eval_model message unclear: {exc}")
    else:
        raise AssertionError("missing eval_model on a voxel run must raise")
    try:
        resolve_run_model("voxel0075", "pillar")
    except EvalModelError:
        pass
    else:
        raise AssertionError("inconsistent pillar/voxel0075 must raise")


def test_tool_none_forces_null():
    rec = resource_record(
        run_id="synthetic_writer_test",
        t_wall="2026-11-12T20:00:01.000Z",
        t_mono_ns=1,
        cpu_process_percent=99.0,
        cpu_system_percent=10.0,
        host_ram_process_mib=1.0,
        host_ram_system_used_mib=2.0,
        gpu_util_percent=3.0,
        gpu_mem_mib=4.0,
        tool="none",
        gpu_index=0,
        gpu_temp_c=70.0,
        gpu_clock_mhz=1500.0,
    )
    metrics = (
        "cpu_process_percent",
        "cpu_system_percent",
        "gpu_util_percent",
        "gpu_mem_mib",
        "host_ram_process_mib",
        "host_ram_system_used_mib",
        "gpu_temp_c",
        "gpu_clock_mhz",
        "gpu_index",
    )
    leftover = [k for k in metrics if rec.get(k) is not None]
    if leftover:
        raise AssertionError(f"tool=none must null every resource metric, leftover={leftover}")


def test_ricku_validator(bundled: dict, token_dir: Path):
    if not EVAL_SCHEMAS.is_dir():
        print("Ricku validator not on this box; skipped.")
        return
    sys.path.insert(0, str(EVAL_SCHEMAS.parent))
    import subprocess
    from experiments.schemas import (  # type: ignore
        token_map_joins_frame,
        validate_profiler_run,
        validate_run_model,
        validate_token_map_record,
        _validate_resource_record,
    )

    head = subprocess.check_output(
        ["git", "-C", str(EVAL_SCHEMAS.parent), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    # Schema v1 is frozen; the validator repo keeps moving (new eval features),
    # so report which validator commit was used instead of pinning one HEAD.
    print(f"Ricku validator: {EVAL_SCHEMAS} at {head[:7]}")

    errors = validate_profiler_run(bundled, allow_empty=False)
    if errors:
        raise AssertionError("validate_profiler_run failed:\n" + "\n".join(errors))
    bare = validate_run_model("voxel", "voxel")
    if not bare:
        raise AssertionError("validate_run_model must reject bare voxel")
    ok = validate_run_model("voxel0075", "voxel")
    if ok:
        raise AssertionError(f"voxel0075+voxel should be clean, got {ok}")
    token_file = token_dir / "synthetic_token_test_tokens.jsonl"
    token_recs = [json.loads(line) for line in token_file.read_text(encoding="utf-8").splitlines()]
    for rec in token_recs:
        terr = validate_token_map_record(rec)
        if terr:
            raise AssertionError("validate_token_map_record failed:\n" + "\n".join(terr))
    frame = {
        "run_id": "synthetic_token_test_pillar",
        "header_stamp_sec": 12,
        "header_stamp_nsec": 34,
    }
    if not token_map_joins_frame(token_recs[0], frame):
        raise AssertionError("token_map_joins_frame should accept launch-id prefix")
    if token_map_joins_frame(token_recs[0], {**frame, "run_id": "synthetic_token_testdef"}):
        raise AssertionError("token_map_joins_frame must require an '_' boundary")
    none_errs = _validate_resource_record(0, {
        "record_type": "resource",
        "run_id": "synthetic_writer_test",
        "t_wall": "2026-11-12T20:00:01.000Z",
        "t_mono_ns": 1,
        "tool": "none",
        "cpu_process_percent": None,
        "cpu_system_percent": None,
        "gpu_util_percent": None,
        "gpu_mem_mib": None,
        "host_ram_process_mib": None,
        "host_ram_system_used_mib": None,
        "gpu_temp_c": None,
        "gpu_clock_mhz": None,
    })
    if none_errs:
        raise AssertionError("tool=none all-null sample should pass: " + "; ".join(none_errs))
    bad_none = _validate_resource_record(0, {
        "record_type": "resource",
        "run_id": "synthetic_writer_test",
        "t_wall": "2026-11-12T20:00:01.000Z",
        "t_mono_ns": 1,
        "tool": "none",
        "cpu_process_percent": 1.0,
        "cpu_system_percent": None,
        "gpu_util_percent": None,
        "gpu_mem_mib": None,
        "host_ram_process_mib": None,
        "host_ram_system_used_mib": None,
    })
    if not bad_none:
        raise AssertionError("tool=none with a non-null metric must fail the current feat/eval validator")



def test_close_writes_back_used_stub(tmp: Path):
    """Launch-time used_stub=false must be updated if a later frame used the stub."""
    run_id = "synthetic_used_stub_close"
    path = tmp / f"{run_id}.jsonl"
    meta = _run_meta(run_id, "SYNTHETIC test inputs, not a measured run.")
    meta["used_stub"] = False
    meta["fail_soft"] = True
    meta["allow_stub"] = True
    meta["allow_synthetic"] = True
    meta["force_stub"] = False
    writer = JsonlRunWriter(path, meta)

    t0 = 2_000_000_000
    writer.write_frame(
        frame_record(
            run_id=run_id,
            frame_index=0,
            warmup=False,
            t_receive_ns=t0,
            t_preprocess_start_ns=t0 + 1000,
            t_preprocess_end_ns=t0 + 2000,
            t_inference_start_ns=t0 + 2000,
            t_inference_end_ns=t0 + 3000,
            t_postprocess_start_ns=t0 + 3000,
            t_postprocess_end_ns=t0 + 4000,
            t_publish_ns=t0 + 4000,
            e2e_ms=ms_from_ns_span(t0, t0 + 4000),
            preprocess_ms=ms_from_ns_span(t0 + 1000, t0 + 2000),
            inference_ms=ms_from_ns_span(t0 + 2000, t0 + 3000),
            postprocess_ms=ms_from_ns_span(t0 + 3000, t0 + 4000),
            n_points=4,
            n_detections=1,
            used_stub=True,
        )
    )
    writer.close(finished_at="2026-11-18T20:00:00.000Z", dropped_frames=0)

    first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    if first.get("used_stub") is not False:
        raise AssertionError("JSONL run line keeps the launch-time used_stub, like dropped_frames")
    last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    if last["record_type"] != "summary" or last.get("used_stub") is not True:
        raise AssertionError(f"summary must record used_stub=true, got {last}")
    bundled = json.loads((tmp / f"{run_id}.json").read_text(encoding="utf-8"))
    if bundled.get("used_stub") is not True:
        raise AssertionError("bundled run record must write back per-frame used_stub")
    if STUB_RUN_NOTE not in (bundled.get("notes") or ""):
        raise AssertionError("bundled notes must mark the run synthetic once stub frames appear")
    if bundled.get("fail_soft") is not True or bundled.get("allow_stub") is not True:
        raise AssertionError("launch flags must stay on the run record")

    # A fail_soft empty run (no stub frames) must keep used_stub=false, with
    # fail_soft recorded so it is not mistaken for a quiet real-model run.
    run_id2 = "synthetic_fail_soft_empty"
    path2 = tmp / f"{run_id2}.jsonl"
    meta2 = _run_meta(run_id2, "SYNTHETIC test inputs, not a measured run.")
    meta2["used_stub"] = False
    meta2["fail_soft"] = True
    meta2["allow_stub"] = False
    meta2["allow_synthetic"] = True
    meta2["force_stub"] = False
    writer2 = JsonlRunWriter(path2, meta2)
    writer2.write_frame(
        frame_record(
            run_id=run_id2,
            frame_index=0,
            warmup=False,
            t_receive_ns=t0,
            t_preprocess_start_ns=t0 + 1000,
            t_preprocess_end_ns=t0 + 2000,
            t_inference_start_ns=t0 + 2000,
            t_inference_end_ns=t0 + 3000,
            t_postprocess_start_ns=t0 + 3000,
            t_postprocess_end_ns=t0 + 4000,
            t_publish_ns=t0 + 4000,
            e2e_ms=ms_from_ns_span(t0, t0 + 4000),
            preprocess_ms=ms_from_ns_span(t0 + 1000, t0 + 2000),
            inference_ms=ms_from_ns_span(t0 + 2000, t0 + 3000),
            postprocess_ms=ms_from_ns_span(t0 + 3000, t0 + 4000),
            n_points=4,
            n_detections=0,
            used_stub=False,
        )
    )
    writer2.close(finished_at="2026-11-18T20:00:01.000Z", dropped_frames=0, used_stub=False)
    bundled2 = json.loads((tmp / f"{run_id2}.json").read_text(encoding="utf-8"))
    if bundled2.get("used_stub") is not False:
        raise AssertionError("empty fail_soft frames are not stub boxes")
    if bundled2.get("fail_soft") is not True:
        raise AssertionError("fail_soft must be recorded so a failed load is auditable")
    if STUB_RUN_NOTE in (bundled2.get("notes") or ""):
        raise AssertionError("must not mark empty fail_soft frames as stub")


def main() -> int:
    tmp = Path("/tmp/cmpe249_metrics_jsonl_tests")
    tmp.mkdir(parents=True, exist_ok=True)
    test_timing_helpers()
    test_resolve_run_model()
    test_tool_none_forces_null()
    test_token_map_and_join(tmp)
    bundled = test_jsonl_writer_synthetic(tmp)
    test_close_writes_back_used_stub(tmp)
    test_ricku_validator(bundled, tmp)
    print("All SYNTHETIC JSONL / token / timing checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
