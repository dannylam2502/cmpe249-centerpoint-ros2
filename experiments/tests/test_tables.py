"""Tables stay empty when there are no official runs; no invented numbers."""

from __future__ import annotations

from experiments.constants import PLACEHOLDER
from experiments.tables import (
    DETECTION_HEADERS,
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
