"""Profiler stats are recomputed from raw frames; no invented numbers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.constants import SEVEN_CLASS_MINI_VAL, ZERO_GT_MINI_VAL_CLASSES
from experiments.profiler_stats import (
    audit_dropped_frames,
    compare_to_summary,
    compute_profiler_stats,
    detection_hz,
    mean,
    percentile,
    publish_hz_from_elapsed,
    publish_hz_from_token_map,
    resource_overlap,
    supplementary_seven_class_map,
)
from experiments.schemas import (
    validate_profiler_jsonl_file,
    validate_profiler_run,
    validate_run_log_bundle,
    validate_token_map_file,
)


def test_percentile_linear_interpolation_and_edges():
    assert percentile([], 50) is None
    assert percentile([7.0], 95) == 7.0
    # n=2, p=50 is the midpoint; p=95 is 95% of the way from first to second.
    assert percentile([0.0, 10.0], 50) == 5.0
    assert percentile([0.0, 10.0], 95) == pytest.approx(9.5)
    # Odd n, p=50 is the middle sample.
    assert percentile([1.0, 2.0, 3.0], 50) == 2.0
    # rank = 0.95 * 3 = 2.85 for n=4 → interpolate between index 2 and 3.
    data = [10.0, 20.0, 30.0, 40.0]
    assert percentile(data, 95) == pytest.approx(30.0 * 0.15 + 40.0 * 0.85)
    with pytest.raises(ValueError):
        percentile([1.0], -1)


def test_mean_and_publish_hz_helpers():
    assert mean([]) is None
    assert mean([1.0, 3.0, 5.0]) == 3.0
    assert publish_hz_from_elapsed(571, 302.964) == pytest.approx((571 - 1) / 302.964)
    assert publish_hz_from_elapsed(1, 10.0) is None
    tokens = [
        {"header_stamp_sec": 10, "header_stamp_nsec": 0},
        {"header_stamp_sec": 11, "header_stamp_nsec": 0},
        {"header_stamp_sec": 12, "header_stamp_nsec": 0},
    ]
    assert publish_hz_from_token_map(tokens) == pytest.approx(1.0)


def _frame(index: int, *, warmup: bool, recv: int, infer_ms: float, e2e_ms: float, seq: int):
    infer_ns = int(infer_ms * 1e6)
    e2e_ns = int(e2e_ms * 1e6)
    pub = recv + e2e_ns
    return {
        "record_type": "frame",
        "run_id": "unit",
        "frame_index": index,
        "input_seq": seq,
        "header_stamp_sec": 100 + index,
        "header_stamp_nsec": 0,
        "sample_token": f"tok-{index}",
        "warmup": warmup,
        "t_receive_ns": recv,
        "t_preprocess_start_ns": recv + 1,
        "t_preprocess_end_ns": recv + 2,
        "t_inference_start_ns": recv + 3,
        "t_inference_end_ns": recv + 3 + infer_ns,
        "t_postprocess_start_ns": recv + 3 + infer_ns + 1,
        "t_postprocess_end_ns": recv + 3 + infer_ns + 2,
        "t_publish_ns": pub,
        "e2e_ms": e2e_ms,
        "inference_ms": infer_ms,
        "sensor_to_publish_ms": None,
    }


def _resource(t_mono: int, *, gpu_mem: float, cpu_p: float = 10.0, cpu_s: float = 5.0):
    return {
        "record_type": "resource",
        "run_id": "unit",
        "t_wall": "2026-11-17T00:00:00+00:00",
        "t_mono_ns": t_mono,
        "cpu_process_percent": cpu_p,
        "cpu_system_percent": cpu_s,
        "gpu_util_percent": 20.0,
        "gpu_mem_mib": gpu_mem,
        "host_ram_process_mib": 100.0,
        "host_ram_system_used_mib": 200.0,
        "tool": "pynvml,psutil",
    }


def test_compute_profiler_stats_excludes_warmup_and_uses_overlap_only():
    # Two warmup frames, three measured. Inference 10, 20, 30 ms (warmup 999 ignored).
    frames = [
        _frame(0, warmup=True, recv=1_000, infer_ms=999.0, e2e_ms=1000.0, seq=0),
        _frame(1, warmup=True, recv=2_000_000_000, infer_ms=998.0, e2e_ms=50.0, seq=1),
        _frame(2, warmup=False, recv=3_000_000_000, infer_ms=10.0, e2e_ms=40.0, seq=2),
        _frame(3, warmup=False, recv=3_500_000_000, infer_ms=20.0, e2e_ms=50.0, seq=3),
        _frame(4, warmup=False, recv=4_000_000_000, infer_ms=30.0, e2e_ms=60.0, seq=5),  # one drop
    ]
    # Resource outside the measured window must not affect peak or CPU mean.
    resources = [
        _resource(0, gpu_mem=9999.0, cpu_p=90.0),
        _resource(3_100_000_000, gpu_mem=150.0, cpu_p=10.0, cpu_s=4.0),
        _resource(3_800_000_000, gpu_mem=180.0, cpu_p=14.0, cpu_s=6.0),
        _resource(9_000_000_000, gpu_mem=8888.0, cpu_p=80.0),
    ]
    stats = compute_profiler_stats(
        frames, resources, dropped_frames=1, gpu_mem_baseline_mib=50.0
    )
    assert stats["n_frames_total"] == 5
    assert stats["n_frames_warmup"] == 2
    assert stats["n_frames"] == 3
    assert stats["dropped_frames"] == 1
    assert stats["inference_mean_ms"] == pytest.approx(20.0)
    assert stats["inference_p50_ms"] == pytest.approx(20.0)
    assert stats["e2e_mean_ms"] == pytest.approx(50.0)
    assert stats["gpu_mem_mib_peak"] == 180.0
    assert stats["gpu_mem_mib_peak_minus_baseline"] == 130.0
    assert stats["cpu_process_percent_mean"] == pytest.approx(12.0)
    assert stats["cpu_system_percent_mean"] == pytest.approx(5.0)
    assert stats["n_resource_overlap"] == 2
    assert audit_dropped_frames(frames) == 1
    # Detection Hz includes warmup: (5-1) / (last_pub - first_pub)
    first_pub = frames[0]["t_publish_ns"]
    last_pub = frames[-1]["t_publish_ns"]
    assert stats["detection_hz"] == pytest.approx(4 / ((last_pub - first_pub) / 1e9))
    assert detection_hz(frames, include_warmup=False) == pytest.approx(
        2 / ((frames[-1]["t_publish_ns"] - frames[2]["t_publish_ns"]) / 1e9)
    )


def test_compare_to_summary_flags_mismatch_and_passes_identical():
    frames = [
        _frame(0, warmup=False, recv=1_000_000_000, infer_ms=10.0, e2e_ms=20.0, seq=0),
        _frame(1, warmup=False, recv=1_500_000_000, infer_ms=12.0, e2e_ms=22.0, seq=1),
    ]
    resources = [_resource(1_200_000_000, gpu_mem=80.0)]
    stats = compute_profiler_stats(
        frames, resources, dropped_frames=0, gpu_mem_baseline_mib=20.0
    )
    assert compare_to_summary(stats, stats) == []
    bad = dict(stats)
    bad["inference_mean_ms"] = stats["inference_mean_ms"] + 0.5
    mismatches = compare_to_summary(stats, bad)
    assert len(mismatches) == 1
    assert mismatches[0]["field"] == "inference_mean_ms"


def test_gpu_delta_none_without_baseline():
    frames = [_frame(0, warmup=False, recv=1_000_000_000, infer_ms=10.0, e2e_ms=20.0, seq=0)]
    resources = [_resource(1_000_000_000, gpu_mem=80.0)]
    stats = compute_profiler_stats(
        frames, resources, dropped_frames=0, gpu_mem_baseline_mib=None
    )
    assert stats["gpu_mem_mib_peak"] == 80.0
    assert stats["gpu_mem_mib_peak_minus_baseline"] is None


def test_resource_overlap_window():
    frames = [_frame(0, warmup=False, recv=100, infer_ms=1.0, e2e_ms=2.0, seq=0)]
    # e2e 2 ms → publish = 100 + 2e6
    samples = [
        {"t_mono_ns": 99},
        {"t_mono_ns": 100},
        {"t_mono_ns": 1_000_000},
        {"t_mono_ns": 3_000_000},
    ]
    overlap = resource_overlap(frames, samples)
    assert [s["t_mono_ns"] for s in overlap] == [100, 1_000_000]


def test_seven_class_map_excludes_zero_gt_classes():
    aps = {name: 0.1 * (i + 1) for i, name in enumerate(
        [
            "car",
            "truck",
            "bus",
            "trailer",
            "construction_vehicle",
            "pedestrian",
            "motorcycle",
            "bicycle",
            "traffic_cone",
            "barrier",
        ]
    )}
    # trailer, construction_vehicle, barrier must not enter the average.
    expected = (
        aps["car"]
        + aps["truck"]
        + aps["bus"]
        + aps["pedestrian"]
        + aps["motorcycle"]
        + aps["bicycle"]
        + aps["traffic_cone"]
    ) / 7
    assert supplementary_seven_class_map(aps) == pytest.approx(expected)
    assert set(ZERO_GT_MINI_VAL_CLASSES) == {"trailer", "construction_vehicle", "barrier"}
    assert len(SEVEN_CLASS_MINI_VAL) == 7
    with pytest.raises(ValueError):
        supplementary_seven_class_map({"car": 0.5})


def _minimal_run_metadata():
    return {
        "schema_version": "1.0",
        "record_type": "run",
        "run_id": "unit",
        "model": "pillar",
        "ros_model_param": "pillar",
        "precision": "fp32",
        "batch_size": 1,
        "warmup_frames_excluded": 0,
        "dropped_frames": 0,
        "gpu_mem_baseline_mib": 20.0,
        "machine": {"id": "test", "hostname": "test", "gpu_name": "test-gpu"},
        "git_commit": "abc",
        "checkpoint_sha256": "a" * 64,
        "ros_rate_hz": 2.0,
    }


def test_jsonl_and_bundle_validators(tmp_path):
    frames = [
        _frame(0, warmup=False, recv=1_000_000_000, infer_ms=10.0, e2e_ms=20.0, seq=0),
        _frame(1, warmup=False, recv=1_500_000_000, infer_ms=12.0, e2e_ms=22.0, seq=1),
    ]
    resources = [_resource(1_200_000_000, gpu_mem=80.0)]
    run = _minimal_run_metadata()
    bundled = dict(run)
    bundled["frames"] = frames
    bundled["resource_samples"] = resources
    assert validate_profiler_run(bundled) == []

    json_path = tmp_path / "unit.json"
    jsonl_path = tmp_path / "unit.jsonl"
    tokens_path = tmp_path / "unit_tokens.jsonl"
    json_path.write_text(json.dumps(bundled), encoding="utf-8")
    with jsonl_path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(run) + "\n")
        for rec in frames + resources:
            handle.write(json.dumps(rec) + "\n")
    with tokens_path.open("w", encoding="utf-8") as handle:
        for fr in frames:
            handle.write(
                json.dumps(
                    {
                        "record_type": "token_map",
                        "run_id": "unit",
                        "header_stamp_sec": fr["header_stamp_sec"],
                        "header_stamp_nsec": fr["header_stamp_nsec"],
                        "sample_token": fr["sample_token"],
                    }
                )
                + "\n"
            )
    assert validate_profiler_jsonl_file(jsonl_path) == []
    tokens, token_errors = validate_token_map_file(tokens_path)
    assert token_errors == []
    assert len(tokens) == 2
    report = validate_run_log_bundle(
        json_path, jsonl_path=jsonl_path, tokens_path=tokens_path
    )
    assert report["status"] == "PASS"
    assert report["json_status"] == "PASS"
    assert report["jsonl_status"] == "PASS"
    assert report["token_status"] == "PASS"
    assert report["frames_joined"] == 2
    assert report["frames_unmatched"] == []


def test_offline_bench_stats_recomputed_from_rows_and_excludes_load_from_total():
    frames = [
        {
            "load_ms": 10.0,
            "prep_ms": 2.0,
            "forward_ms": 7.0,
            "post_ms": 1.0,
            "total_ms": 10.0,
            "total_with_load_ms": 20.0,
        },
        {
            "load_ms": 20.0,
            "prep_ms": 4.0,
            "forward_ms": 9.0,
            "post_ms": 1.0,
            "total_ms": 14.0,
            "total_with_load_ms": 34.0,
        },
    ]
    from experiments.profiler_stats import (
        compute_offline_bench_stats,
        compare_offline_bench_to_summary,
        OFFLINE_BENCH_TIMER_WRAPS,
    )

    stats = compute_offline_bench_stats(frames)
    assert stats["n_frames"] == 2
    assert stats["warmup_rows_in_file"] == 0
    assert stats["row_identity_mismatches"] == 0
    assert stats["total_ms_mean"] == pytest.approx(12.0)
    assert stats["forward_ms_mean"] == pytest.approx(8.0)
    assert stats["total_with_load_ms_mean"] == pytest.approx(27.0)
    # total_ms must not include disk load
    assert stats["total_ms_mean"] == pytest.approx(
        stats["prep_ms_mean"] + stats["forward_ms_mean"] + stats["post_ms_mean"]
    )
    assert "not ROS e2e" in OFFLINE_BENCH_TIMER_WRAPS["total_with_load_ms"]
    summary = {
        "n_samples": 2,
        "latency_ms": {
            key: {
                "mean": stats[f"{key}_mean"],
                "p50": stats[f"{key}_p50"],
                "p95": stats[f"{key}_p95"],
            }
            for key in (
                "load_ms",
                "prep_ms",
                "forward_ms",
                "post_ms",
                "total_ms",
                "total_with_load_ms",
            )
        },
    }
    assert compare_offline_bench_to_summary(stats, summary) == []
    bad = dict(summary)
    bad["latency_ms"] = dict(summary["latency_ms"])
    bad["latency_ms"]["total_ms"] = dict(summary["latency_ms"]["total_ms"])
    bad["latency_ms"]["total_ms"]["mean"] = 99.0
    mismatches = compare_offline_bench_to_summary(stats, bad)
    assert any(m["field"] == "total_ms_mean" for m in mismatches)


def test_offline_bench_rejects_incomplete_rows():
    from experiments.profiler_stats import compute_offline_bench_stats

    with pytest.raises(ValueError):
        compute_offline_bench_stats([])
    with pytest.raises(ValueError):
        compute_offline_bench_stats([{"total_ms": 1.0}])
