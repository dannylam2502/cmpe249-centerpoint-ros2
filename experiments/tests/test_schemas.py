"""Schema tests for submissions and the Horse-review profiler draft."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.dummy_predictions import generate_fixture_submission, write_submission
from experiments.schemas import (
    is_dummy_submission,
    validate_profiler_run,
    validate_submission,
)

REPO = Path(__file__).resolve().parents[2]
LOGGING = REPO / "experiments" / "logging_schema"


def test_fixture_submission_is_valid_and_stamped_dummy(tmp_path):
    data = generate_fixture_submission(n_samples=2, n_boxes=1, seed=0)
    assert validate_submission(data) == []
    assert is_dummy_submission(data)
    assert data["harness"]["dummy"] is True
    path = write_submission(data, tmp_path / "dummy_fixture.json")
    assert path.is_file()
    loaded = json.loads(path.read_text())
    assert loaded["harness"]["label"].startswith("DUMMY")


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
    assert data["frames"] == []
    assert data["resource_samples"] == []
    summary = data["summary"]
    measured = [
        "e2e_mean_ms",
        "e2e_p50_ms",
        "e2e_p95_ms",
        "inference_mean_ms",
        "cpu_percent_mean",
        "gpu_util_percent_mean",
        "gpu_mem_mb_peak",
        "host_ram_mb_peak",
    ]
    for key in measured:
        assert summary[key] is None, key
    errors = validate_profiler_run(data, allow_empty=True)
    assert errors == [], errors


def test_example_run_not_valid_as_completed_log():
    data = json.loads((LOGGING / "example_run.json").read_text())
    errors = validate_profiler_run(data, allow_empty=False)
    assert any("empty" in e for e in errors)


def test_csv_templates_are_header_only():
    for name in ("example_run.csv", "example_frames.csv", "example_resources.csv"):
        text = (LOGGING / name).read_text()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        assert len(lines) == 1, name
        assert "," in lines[0]


def test_jsonl_templates_have_no_frame_or_resource_rows():
    assert (LOGGING / "example_frames.jsonl").read_text() == ""
    assert (LOGGING / "example_resources.jsonl").read_text() == ""
    run_line = json.loads((LOGGING / "example_run.jsonl").read_text().strip())
    assert run_line["record_type"] == "run"
    assert run_line["notes"].startswith("PLACEHOLDER")


def test_frame_timestamp_order_and_e2e_consistency():
    run = json.loads((LOGGING / "example_run.json").read_text())
    # A structurally valid frame (still a unit-test fixture, not a result).
    recv = 1_000_000_000
    frame = {
        "record_type": "frame",
        "run_id": run["run_id"],
        "frame_index": 0,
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
    }
    run["frames"] = [frame]
    assert validate_profiler_run(run, allow_empty=False) == []
    run["frames"][0]["e2e_ms"] = 99.0
    errors = validate_profiler_run(run, allow_empty=False)
    assert any("e2e_ms" in e for e in errors)
