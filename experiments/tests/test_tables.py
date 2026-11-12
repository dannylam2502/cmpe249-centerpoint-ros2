"""Tables stay empty when there are no official runs; no invented numbers."""

from __future__ import annotations

from experiments.constants import PLACEHOLDER
from experiments.tables import (
    DETECTION_HEADERS,
    LATENCY_HEADERS,
    gpu_mem_peak_minus_baseline_mib,
    latency_rows,
    render_all,
    to_latex,
    to_markdown,
    write_tables,
)


def test_empty_tables_use_em_dash_not_numbers(tmp_path):
    rendered = render_all([])
    for key, text in rendered.items():
        assert PLACEHOLDER in text
        # No fabricated-looking scores in an empty table body.
        for banned in ("50.03", "60.70", "0.123", "99.9"):
            assert banned not in text, (key, banned)
    write_tables(tmp_path, rendered)
    assert (tmp_path / "results_detection.md").is_file()
    assert (tmp_path / "results_detection.tex").is_file()
    md = (tmp_path / "results_detection.md").read_text()
    assert "mAP" in md
    assert PLACEHOLDER in md


def test_dummy_runs_excluded_by_default(tmp_path):
    from experiments.tables import load_runs

    run_dir = tmp_path / "runs" / "dummy"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics_DUMMY.json").write_text(
        '{"dummy": true, "status": "dummy_harness_test", "metrics": {"mAP": 0.42, "NDS": 0.55}}'
    )
    assert load_runs(tmp_path / "runs", include_dummy=False) == []
    included = load_runs(tmp_path / "runs", include_dummy=True)
    assert len(included) == 1
    # Even if included, the row must be labeled DUMMY and we still do not
    # treat this as a deliverable (caller must pass --include-dummy).
    rendered = render_all(included, include_dummy=True)
    assert "DUMMY" in rendered["detection_md"]


def test_markdown_and_latex_empty_row():
    md = to_markdown(["A", "B"], [])
    assert f"| {PLACEHOLDER} | {PLACEHOLDER} |" in md
    tex = to_latex(["A", "B"], [], caption="Empty", label="tab:x")
    assert PLACEHOLDER in tex
    assert r"\begin{table}" in tex


def test_empty_latency_table_has_v1_columns_and_em_dash():
    rendered = render_all([])
    md = rendered["latency_md"]
    for header in (
        "CPU proc %",
        "CPU sys %",
        "GPU mem peak-base (MiB)",
        "RAM proc peak (MiB)",
        "RAM sys used peak (MiB)",
        "dropped frames",
    ):
        assert header in md
        assert header in LATENCY_HEADERS
    # No fabricated resource numbers in the empty table.
    assert md.count(PLACEHOLDER) >= len(LATENCY_HEADERS)


def test_gpu_mem_delta_requires_both_peak_and_baseline():
    assert gpu_mem_peak_minus_baseline_mib({"gpu_mem_mib_peak": 100}) is None
    assert gpu_mem_peak_minus_baseline_mib({"gpu_mem_baseline_mib": 30}) is None
    assert gpu_mem_peak_minus_baseline_mib({}) is None
    # Reduction logic only — this is not a deliverable figure or RESULTS row.
    assert gpu_mem_peak_minus_baseline_mib(
        {"gpu_mem_mib_peak": 100, "gpu_mem_baseline_mib": 30}
    ) == 70
    assert gpu_mem_peak_minus_baseline_mib(
        {"gpu_mem_mib_peak_minus_baseline": 12, "gpu_mem_mib_peak": 100, "gpu_mem_baseline_mib": 30}
    ) == 12


def test_latency_row_reports_delta_not_raw_peak_and_dropped_frames():
    run = {
        "manifest": {"config": {"run_config": "unit_test_row", "model": "pillar", "precision": "fp32"}},
        "profiler": {
            "gpu_mem_baseline_mib": 20,
            "dropped_frames": 3,
            "summary": {
                "e2e_mean_ms": 1.0,
                "e2e_p50_ms": 1.0,
                "e2e_p95_ms": 1.0,
                "inference_mean_ms": 1.0,
                "inference_p50_ms": 1.0,
                "inference_p95_ms": 1.0,
                "cpu_process_percent_mean": 1.0,
                "cpu_system_percent_mean": 1.0,
                "gpu_util_percent_mean": 1.0,
                "gpu_mem_mib_peak": 50,
                "gpu_mem_baseline_mib": 20,
                "host_ram_process_mib_peak": 1,
                "host_ram_system_used_mib_peak": 1,
                "n_frames": 4,
            },
        },
    }
    rows = latency_rows([run])
    assert len(rows) == 1
    # GPU mem column is peak-base (50-20=30), not raw peak 50.
    gpu_col = LATENCY_HEADERS.index("GPU mem peak-base (MiB)")
    dropped_col = LATENCY_HEADERS.index("dropped frames")
    assert rows[0][gpu_col] == "30"
    assert rows[0][dropped_col] == "3"
    # Peak without baseline stays empty.
    del run["profiler"]["summary"]["gpu_mem_baseline_mib"]
    del run["profiler"]["gpu_mem_baseline_mib"]
    rows = latency_rows([run])
    assert rows[0][gpu_col] == PLACEHOLDER



def _latency_fixture(**summary_extra):
    summary = {
        "e2e_mean_ms": 1.0,
        "e2e_p50_ms": 1.0,
        "e2e_p95_ms": 1.0,
        "inference_mean_ms": 1.0,
        "inference_p50_ms": 1.0,
        "inference_p95_ms": 1.0,
        "n_frames": 4,
    }
    summary.update(summary_extra)
    return {
        "manifest": {
            "config": {"run_config": "unit_test_row", "model": "pillar", "precision": "fp32"}
        },
        "profiler": {"summary": summary},
    }


def test_latency_table_reads_dropped_frames_from_summary_or_run_not_frames():
    dropped_col = LATENCY_HEADERS.index("dropped frames")
    # Only on a frame record — must not be picked up.
    run = _latency_fixture()
    run["frames"] = [{"dropped_frames": 99, "input_seq": 3}]
    rows = latency_rows([run])
    assert len(rows) == 1
    assert rows[0][dropped_col] == PLACEHOLDER
    # Fall back to the run record when the summary omits it.
    run["dropped_frames"] = 4
    rows = latency_rows([run])
    assert rows[0][dropped_col] == "4"
    # Summary wins over a stale run-level value.
    run["profiler"]["summary"]["dropped_frames"] = 2
    rows = latency_rows([run])
    assert rows[0][dropped_col] == "2"


def test_latency_table_shows_em_dash_when_tool_is_none():
    run = _latency_fixture(
        cpu_process_percent_mean=None,
        cpu_system_percent_mean=None,
        gpu_util_percent_mean=None,
        gpu_mem_mib_peak=None,
        gpu_mem_baseline_mib=None,
        host_ram_process_mib_peak=None,
        host_ram_system_used_mib_peak=None,
    )
    run["resource_samples"] = [
        {
            "tool": "none",
            "cpu_process_percent": None,
            "cpu_system_percent": None,
            "gpu_util_percent": None,
            "gpu_mem_mib": None,
            "host_ram_process_mib": None,
            "host_ram_system_used_mib": None,
        }
    ]
    rows = latency_rows([run])
    assert len(rows) == 1
    for header in (
        "CPU proc %",
        "CPU sys %",
        "GPU util %",
        "GPU mem peak-base (MiB)",
        "RAM proc peak (MiB)",
        "RAM sys used peak (MiB)",
    ):
        assert rows[0][LATENCY_HEADERS.index(header)] == PLACEHOLDER
