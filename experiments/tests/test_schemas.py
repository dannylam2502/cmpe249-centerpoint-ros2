"""Schema tests for submissions and the v1 profiler contract."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.dummy_predictions import generate_fixture_submission, write_submission
from experiments.schemas import (
    SCHEMA_VERSION,
    token_map_joins_frame,
    token_map_run_id_matches,
    validate_profiler_run,
    validate_run_model,
    validate_submission,
    validate_token_map_record,
)

REPO = Path(__file__).resolve().parents[2]
LOGGING = REPO / "experiments" / "logging_schema"

SUMMARY_MEASURED = (
    "e2e_mean_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "inference_mean_ms",
    "inference_p50_ms",
    "inference_p95_ms",
    "sensor_to_publish_mean_ms",
    "cpu_process_percent_mean",
    "cpu_system_percent_mean",
    "gpu_util_percent_mean",
    "gpu_mem_baseline_mib",
    "gpu_mem_mib_peak",
    "gpu_mem_mib_peak_minus_baseline",
    "host_ram_process_mib_peak",
    "host_ram_system_used_mib_peak",
    "dropped_frames",
)


def test_fixture_submission_is_valid_and_has_no_extra_top_level_keys(tmp_path):
    data = generate_fixture_submission(n_samples=2, n_boxes=1, seed=0)
    assert validate_submission(data) == []
    assert set(data) <= {"meta", "results"}
    path = write_submission(data, tmp_path / "dummy_fixture.json")
    assert path.is_file()
    loaded = json.loads(path.read_text())
    assert set(loaded) == {"meta", "results"}


def test_submission_rejects_extra_top_level_keys():
    data = generate_fixture_submission(n_samples=1, n_boxes=1, seed=0)
    data["fake"] = True
    errors = validate_submission(data)
    assert any("extra top-level" in e for e in errors)


def test_submission_rejects_unknown_class():
    data = generate_fixture_submission(n_samples=1, n_boxes=1, seed=1)
    token = next(iter(data["results"]))
    data["results"][token][0]["detection_name"] = "sedan"
    errors = validate_submission(data)
    assert any("detection_name" in e for e in errors)


def test_submission_rejects_too_many_boxes():
    data = generate_fixture_submission(n_samples=1, n_boxes=1, seed=2)
    token = next(iter(data["results"]))
    box = data["results"][token][0]
    data["results"][token] = [dict(box) for _ in range(501)]
    errors = validate_submission(data)
    assert any("500" in e for e in errors)


def test_example_run_template_valid_when_empty_allowed():
    data = json.loads((LOGGING / "example_run.json").read_text())
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["frames"] == []
    assert data["resource_samples"] == []
    assert data["dropped_frames"] is None
    assert data["gpu_mem_baseline_mib"] is None
    assert data["model"] == "pillar"
    assert data["ros_model_param"] == "pillar"
    assert data["clock"]["duration_api"] == "time.monotonic_ns"
    assert data["tools"]["kind"] == "python_sidecar"
    assert data["tools"]["subscribes"] == "/perception/metrics"
    assert data["topic_metrics"] == "/perception/metrics"
    note = data["machine"]["resource_scope_note"]
    assert "WSL VM" in note and "not Windows" in note
    summary = data["summary"]
    for key in SUMMARY_MEASURED:
        assert key in summary, key
        assert summary[key] is None, key
    errors = validate_profiler_run(data, allow_empty=True)
    assert errors == [], errors


def test_templates_have_no_retired_mb_or_ambiguous_cpu_fields():
    banned = (
        "gpu_mem_mb",
        "host_ram_mb",
        "gpu_mem_total_mb",
        "host_ram_total_mb",
        "gpu_mem_mb_peak",
        "host_ram_mb_peak",
        "cpu_percent_mean",
        '"cpu_percent"',
    )
    for path in LOGGING.iterdir():
        if path.suffix not in {".json", ".jsonl", ".csv", ".md"}:
            continue
        text = path.read_text()
        for token in banned:
            assert token not in text, (path.name, token)


def test_example_run_not_valid_as_completed_log():
    data = json.loads((LOGGING / "example_run.json").read_text())
    errors = validate_profiler_run(data, allow_empty=False)
    assert any("empty" in e for e in errors)


def test_retired_field_names_are_rejected():
    data = json.loads((LOGGING / "example_run.json").read_text())
    data["summary"]["gpu_mem_mb_peak"] = None
    errors = validate_profiler_run(data, allow_empty=True)
    assert any("retired" in e or "gpu_mem_mb" in e for e in errors)


def test_csv_templates_are_header_only():
    for name in (
        "example_run.csv",
        "example_frames.csv",
        "example_resources.csv",
        "example_tokens.csv",
    ):
        text = (LOGGING / name).read_text()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        assert len(lines) == 1, name
        assert "," in lines[0]
    assert "gpu_mem_mib" in (LOGGING / "example_resources.csv").read_text()
    assert "cpu_process_percent" in (LOGGING / "example_resources.csv").read_text()
    assert "sensor_to_publish_ms" in (LOGGING / "example_frames.csv").read_text()
    assert "dropped_frames" in (LOGGING / "example_run.csv").read_text()
    assert "gpu_mem_baseline_mib" in (LOGGING / "example_run.csv").read_text()


def test_jsonl_templates_have_no_frame_or_resource_rows():
    assert (LOGGING / "example_frames.jsonl").read_text() == ""
    assert (LOGGING / "example_resources.jsonl").read_text() == ""
    assert (LOGGING / "example_tokens.jsonl").read_text() == ""
    run_line = json.loads((LOGGING / "example_run.jsonl").read_text().strip())
    assert run_line["record_type"] == "run"
    assert run_line["schema_version"] == SCHEMA_VERSION
    assert run_line["notes"].startswith("PLACEHOLDER")


def test_token_map_template_and_validator():
    data = json.loads((LOGGING / "token_map.template.json").read_text())
    assert data["_label"].startswith("PLACEHOLDER")
    assert data["record_type"] == "token_map"
    assert data["header_stamp_sec"] is None
    assert data["sample_token"] is None
    # Templates keep the keys; a real line must have run_id and record_type.
    # The template run_id is a placeholder string, which is enough to validate shape.
    errors = validate_token_map_record(
        {k: v for k, v in data.items() if not k.startswith("_")}
    )
    assert errors == [], errors


def test_frame_timestamp_order_and_e2e_consistency():
    run = json.loads((LOGGING / "example_run.json").read_text())
    # A structurally valid frame (still a unit-test fixture, not a result).
    recv = 1_000_000_000
    frame = {
        "record_type": "frame",
        "run_id": run["run_id"],
        "frame_index": 0,
        "input_seq": None,
        "header_stamp_sec": None,
        "header_stamp_nsec": None,
        "sample_token": None,
        "warmup": False,
        "t_receive_ns": recv,
        "t_preprocess_start_ns": recv + 1,
        "t_preprocess_end_ns": recv + 2,
        "t_inference_start_ns": recv + 3,
        "t_inference_end_ns": recv + 4,
        "t_postprocess_start_ns": recv + 5,
        "t_postprocess_end_ns": recv + 6,
        "t_publish_ns": recv + 10_000_000,  # 10 ms later
        "e2e_ms": 10.0,
        "preprocess_ms": None,
        "inference_ms": 0.001,
        "postprocess_ms": None,
        "sensor_to_publish_ms": None,
    }
    run["frames"] = [frame]
    assert validate_profiler_run(run, allow_empty=False) == []
    run["frames"][0]["e2e_ms"] = 99.0
    errors = validate_profiler_run(run, allow_empty=False)
    assert any("e2e_ms" in e for e in errors)


def _example_run():
    return json.loads((LOGGING / "example_run.json").read_text())


def test_rejects_bare_voxel_model_with_clear_error():
    errors = validate_run_model("voxel")
    text = " ".join(errors)
    assert errors, "bare 'voxel' must be rejected"
    assert "voxel0075" in text and "voxel01" in text
    assert "eval_model" in text
    assert "ros_model_param" in text
    run = _example_run()
    run["model"] = "voxel"
    run["ros_model_param"] = "voxel"
    errors = validate_profiler_run(run, allow_empty=True)
    assert any("voxel0075" in e or "bare ROS param" in e for e in errors)


def test_run_model_variants_and_optional_ros_model_param():
    assert validate_run_model("pillar") == []
    assert validate_run_model("voxel0075") == []
    assert validate_run_model("voxel01") == []
    assert validate_run_model("pillar", "pillar") == []
    assert validate_run_model("voxel0075", "voxel") == []
    assert validate_run_model("voxel01", "voxel") == []
    assert validate_run_model("pillar", "voxel")
    assert validate_run_model("voxel0075", "pillar")
    assert validate_run_model("voxel01", "not-a-param")
    run = _example_run()
    run["model"] = "voxel0075"
    run["ros_model_param"] = "voxel"
    assert validate_profiler_run(run, allow_empty=True) == []


def test_token_map_run_id_equals_or_prefix_at_underscore_boundary():
    launch = "20261112_launch_abc"
    assert token_map_run_id_matches(launch, launch)
    assert token_map_run_id_matches(launch, f"{launch}_pillar")
    assert token_map_run_id_matches(launch, f"{launch}_voxel")
    # Prefix must land on an '_' boundary, not a longer shared stem.
    assert not token_map_run_id_matches(launch, f"{launch}def_pillar")
    assert not token_map_run_id_matches("launch_x", "launch_xy_pillar")
    assert not token_map_run_id_matches("run", "runtime_pillar")
    # Reverse (frame id is the prefix) is not accepted.
    assert not token_map_run_id_matches(f"{launch}_pillar", launch)
    assert not token_map_run_id_matches("other", f"{launch}_pillar")
    assert not token_map_run_id_matches("", launch)
    assert not token_map_run_id_matches(launch, None)


def test_shared_token_map_joins_on_exact_stamps_for_both_detectors():
    launch = "20261112_launch_abc"
    token = {
        "record_type": "token_map",
        "run_id": launch,
        "header_stamp_sec": 10,
        "header_stamp_nsec": 20,
        "sample_token": "tok-a",
    }
    assert validate_token_map_record(token) == []
    pillar = {
        "record_type": "frame",
        "run_id": f"{launch}_pillar",
        "header_stamp_sec": 10,
        "header_stamp_nsec": 20,
    }
    voxel = {
        "record_type": "frame",
        "run_id": f"{launch}_voxel",
        "header_stamp_sec": 10,
        "header_stamp_nsec": 20,
    }
    assert token_map_joins_frame(token, pillar)
    assert token_map_joins_frame(token, voxel)
    # Same launch-compatible run_id, but a different nsec, must not join.
    missed = dict(pillar, header_stamp_nsec=21)
    assert not token_map_joins_frame(token, missed)
    # Exact stamps on an incompatible run_id must not join.
    other = dict(pillar, run_id="unrelated_pillar")
    assert not token_map_joins_frame(token, other)
    # Equal run_id (single-detector launch) still joins.
    single = dict(pillar, run_id=launch)
    assert token_map_joins_frame(token, single)


def test_dropped_frames_rejected_on_frame_records():
    run = _example_run()
    recv = 1_000_000_000
    frame = {
        "record_type": "frame",
        "run_id": run["run_id"],
        "frame_index": 0,
        "input_seq": 0,
        "header_stamp_sec": None,
        "header_stamp_nsec": None,
        "sample_token": None,
        "warmup": False,
        "t_receive_ns": recv,
        "t_preprocess_start_ns": recv + 1,
        "t_preprocess_end_ns": recv + 2,
        "t_inference_start_ns": recv + 3,
        "t_inference_end_ns": recv + 4,
        "t_postprocess_start_ns": recv + 5,
        "t_postprocess_end_ns": recv + 6,
        "t_publish_ns": recv + 10_000_000,
        "e2e_ms": 10.0,
        "inference_ms": 0.001,
        "dropped_frames": 2,
    }
    run["frames"] = [frame]
    run["dropped_frames"] = 2
    errors = validate_profiler_run(run, allow_empty=False)
    assert any("dropped_frames is not allowed on a frame" in e for e in errors)
    del frame["dropped_frames"]
    assert validate_profiler_run(run, allow_empty=False) == []


def test_tool_none_requires_all_resource_metrics_null():
    run = _example_run()
    sample = {
        "record_type": "resource",
        "run_id": run["run_id"],
        "t_wall": "2026-11-12T00:00:00+00:00",
        "t_mono_ns": 1,
        "cpu_process_percent": None,
        "cpu_system_percent": None,
        "gpu_util_percent": None,
        "gpu_mem_mib": None,
        "host_ram_process_mib": None,
        "host_ram_system_used_mib": None,
        "tool": "none",
        "gpu_temp_c": None,
        "gpu_clock_mhz": None,
    }
    run["resource_samples"] = [sample]
    assert validate_profiler_run(run, allow_empty=True) == []
    bad = dict(sample, gpu_util_percent=12.0)
    run["resource_samples"] = [bad]
    errors = validate_profiler_run(run, allow_empty=True)
    assert any("tool is 'none'" in e and "gpu_util_percent" in e for e in errors)
