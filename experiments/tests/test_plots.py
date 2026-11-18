"""Placeholder plots: watermark, vector PDF, no fabricated numbers."""

from __future__ import annotations

import math
from pathlib import Path

from experiments.plots import (
    WATERMARK,
    placeholder_accuracy_latency,
    placeholder_per_class,
    plot_accuracy_vs_latency,
    plot_per_class_ap,
)


def _pdf_text(path: Path) -> str:
    import subprocess

    result = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    info = subprocess.run(
        ["pdfinfo", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout + "\n" + info.stdout


def test_placeholder_structures_are_all_nan():
    series = placeholder_accuracy_latency()
    assert series, "need named slots"
    for item in series:
        assert math.isnan(item["mAP"])
        assert math.isnan(item["NDS"])
        assert math.isnan(item["e2e_p50_ms"])
        assert math.isnan(item["inference_p50_ms"])
        assert item["status"] == "placeholder"
    per_class = placeholder_per_class()
    for aps in per_class.values():
        assert aps
        assert all(math.isnan(v) for v in aps.values())


def test_placeholder_pdfs_have_watermark_and_are_pdf(tmp_path):
    p1 = plot_accuracy_vs_latency(output=tmp_path / "accuracy_vs_latency.pdf", placeholder=True)
    p2 = plot_per_class_ap(output=tmp_path / "per_class_ap.pdf", placeholder=True)
    for path in (p1, p2):
        raw = path.read_bytes()
        assert raw.startswith(b"%PDF")
        text = _pdf_text(path)
        assert "PLACEHOLDER" in text
        assert "no real data" in text
        # Must not look like a measured zoo or dummy score landed on the canvas.
        for banned in ("50.03", "60.70", "59.22", "0.42", "0.55"):
            assert banned not in text, (path.name, banned)
        # Vector: a Content stream exists; we did not save a raster-only PNG.
        assert b"/Type /Page" in raw or b"/Type/Page" in raw


def test_cli_defaults_to_placeholder(tmp_path):
    from experiments.plots import main

    out = tmp_path / "figures"
    assert main(["--output-dir", str(out), "--force-placeholder"]) == 0
    assert (out / "accuracy_vs_latency.pdf").is_file()
    text = _pdf_text(out / "accuracy_vs_latency.pdf")
    assert WATERMARK.split(":")[0] in text


def test_real_accuracy_latency_pdf_has_no_placeholder_and_is_vector(tmp_path):
    """A real two-point figure must not carry the placeholder watermark."""
    series = [
        {
            "label": "Pillar FP32",
            "mAP": 0.25,
            "e2e_p50_ms": 100.0,
            "e2e_p95_ms": 150.0,
        },
        {
            "label": "Voxel0075 FP32",
            "mAP": 0.35,
            "e2e_p50_ms": 120.0,
            "e2e_p95_ms": 160.0,
        },
    ]
    path = plot_accuracy_vs_latency(
        series,
        output=tmp_path / "accuracy_vs_latency_real.pdf",
        placeholder=False,
        title="10-class mAP vs e2e p50 (unit test)",
        xlabel="End-to-end p50 latency (ms), whisker to p95",
        ylabel="10-class mAP",
    )
    raw = path.read_bytes()
    assert raw.startswith(b"%PDF")
    assert b"/Type /Page" in raw or b"/Type/Page" in raw
    text = _pdf_text(path)
    assert "PLACEHOLDER" not in text
    assert "no real data" not in text
    assert "Pillar FP32" in text
    assert "Voxel0075 FP32" in text
    assert "10-class mAP" in text
