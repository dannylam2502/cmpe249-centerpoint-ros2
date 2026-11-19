"""Nov 18 draft: in-ROS and offline detector-bench numbers stay in separate tables."""

from __future__ import annotations

import re
from pathlib import Path

from experiments.write_draft_nov18 import (
    HEADLINE_HEADERS,
    IN_ROS_PLOT_TITLE,
    IN_ROS_PLOT_XLABEL,
    IN_ROS_PLOT_YLABEL,
    OFFLINE_HEADERS,
    PENDING,
)

_ROOT = Path(__file__).resolve().parents[2]
DRAFT_MD = _ROOT / "experiments" / "results" / "draft_table_nov18.md"
DRAFT_TEX = _ROOT / "experiments" / "results" / "draft_table_nov18.tex"
RESULTS_MD = _ROOT / "experiments" / "RESULTS.md"
PLOT_PDF = _ROOT / "experiments" / "runs" / "accuracy_vs_latency_mini_val.pdf"

# Displayed in-ROS (clean runs) and offline total_ms / total_with_load means.
IN_ROS_DISPLAY = (
    "203.59",
    "188.81",
    "327.44",
    "112.89",
    "250.52",
    "240.55",
    "349.13",
)
OFFLINE_DISPLAY = (
    "72.43",
    "148.05",
    "82.01",
    "144.51",
    "201.65",
    "165.46",
)


def _markdown_tables(text: str) -> list[str]:
    tables: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("|"):
            current.append(line)
            continue
        if current:
            tables.append("\n".join(current))
            current = []
    if current:
        tables.append("\n".join(current))
    return tables


def _is_in_ros_table(table: str) -> bool:
    header = table.splitlines()[0].lower()
    return "in-ros e2e" in header or "in-ros infer" in header


def _is_offline_table(table: str) -> bool:
    header = table.splitlines()[0].lower()
    return "offline total_ms" in header or "offline forward_ms" in header


def _pdf_text(path: Path) -> str:
    import subprocess

    result = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def test_headline_headers_are_labeled_in_ros():
    latency = [h for h in HEADLINE_HEADERS if h not in {"Model", "Precision", "10-class mAP", "NDS", "7-class mAP (suppl.)"}]
    assert latency, "expected latency/resource columns"
    assert all(h.startswith("in-ROS") for h in latency)
    assert "in-ROS e2e mean (ms)" in HEADLINE_HEADERS
    assert "in-ROS infer mean (ms)" in HEADLINE_HEADERS
    assert PENDING == "pending (no in-ROS run)"


def test_offline_headers_are_labeled_offline_and_exclude_ros_e2e():
    assert any("offline total_ms" in h for h in OFFLINE_HEADERS)
    assert any("not ROS e2e" in h for h in OFFLINE_HEADERS)
    assert all("in-ROS" not in h and "e2e" not in h.replace("not ROS e2e", "") for h in OFFLINE_HEADERS)
    joined = " ".join(OFFLINE_HEADERS)
    for token in IN_ROS_DISPLAY:
        assert token not in joined


def test_plot_constants_say_in_ros_only():
    assert "in-ROS" in IN_ROS_PLOT_TITLE
    assert "MSI" in IN_ROS_PLOT_TITLE and "RTX 2070" in IN_ROS_PLOT_TITLE and "WSL" in IN_ROS_PLOT_TITLE
    assert "not the offline detector bench" in IN_ROS_PLOT_TITLE
    assert IN_ROS_PLOT_XLABEL.startswith("In-ROS")
    assert "MSI" in IN_ROS_PLOT_XLABEL
    assert "10-class mAP" in IN_ROS_PLOT_YLABEL


def test_draft_markdown_keeps_in_ros_and_offline_in_separate_tables():
    text = DRAFT_MD.read_text(encoding="utf-8")
    assert "## Accuracy and in-ROS latency (MSI, RTX 2070, WSL)" in text
    assert "## Offline detector bench (not in ROS)" in text
    assert "self._predictor.predict(points)" in text
    assert "PointCloud2 unpacking" in text
    assert "plausible but unverified" in text
    tables = _markdown_tables(text)
    in_ros = [t for t in tables if _is_in_ros_table(t)]
    offline = [t for t in tables if _is_offline_table(t)]
    assert len(in_ros) >= 1, tables
    assert len(offline) == 1, tables
    for table in in_ros:
        for token in OFFLINE_DISPLAY:
            assert token not in table, (token, table)
        assert "total_with_load" not in table
    for table in offline:
        for token in IN_ROS_DISPLAY:
            assert token not in table, (token, table)
        assert "in-ROS e2e" not in table
        assert "pending (no in-ROS run)" not in table


def test_draft_tex_keeps_in_ros_and_offline_in_separate_tables():
    text = DRAFT_TEX.read_text(encoding="utf-8")
    assert "tab:draft-acc-lat-nov18-in-ros" in text
    assert "tab:draft-offline-bench-nov18" in text
    assert "In-ROS and offline detector-bench numbers are in separate tables" in text
    # Split tabular environments.
    blocks = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", text, flags=re.S)
    assert len(blocks) == 3
    in_ros_blocks = [b for b in blocks if "in-ROS e2e mean" in b]
    offline_blocks = [b for b in blocks if "offline total" in b and "mean" in b]
    assert len(in_ros_blocks) == 2  # headline + prelim appendix
    assert len(offline_blocks) == 1
    for block in in_ros_blocks:
        for token in OFFLINE_DISPLAY:
            assert token not in block
    for block in offline_blocks:
        for token in IN_ROS_DISPLAY:
            assert token not in block


def test_results_md_keeps_in_ros_and_offline_in_separate_tables():
    text = RESULTS_MD.read_text(encoding="utf-8")
    assert "## In-ROS latency and resources (MSI, RTX 2070, WSL)" in text
    assert "## Offline detector bench (not in ROS)" in text
    assert "self._predictor.predict(points)" in text
    assert "plausible but unverified" in text
    assert "no mismatch" in text.lower() or "match Cap" in text
    tables = _markdown_tables(text)
    in_ros = [t for t in tables if _is_in_ros_table(t)]
    offline = [t for t in tables if _is_offline_table(t)]
    assert len(in_ros) == 1
    assert len(offline) == 1
    for token in OFFLINE_DISPLAY:
        assert token not in in_ros[0]
    for token in IN_ROS_DISPLAY:
        assert token not in offline[0]


def test_accuracy_vs_latency_pdf_is_in_ros_only():
    text = _pdf_text(PLOT_PDF)
    assert "in-ROS" in text or "In-ROS" in text
    assert "MSI" in text
    assert "RTX 2070" in text
    assert "WSL" in text
    assert "PLACEHOLDER" not in text
    for token in OFFLINE_DISPLAY:
        assert token not in text, token
    assert "Pillar FP32 (in-ROS)" in text
    assert "Voxel0075 FP32 (in-ROS)" in text
    assert "offline detector bench" in text  # title states the plot is not that bench
