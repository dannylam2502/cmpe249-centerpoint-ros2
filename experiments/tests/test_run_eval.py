"""Eval runner: missing data is a hard stop, not a guessed metric."""

from __future__ import annotations

import json

from experiments.dummy_predictions import generate_fixture_submission, write_submission
from experiments.run_detection_eval import (
    EvalBlocked,
    check_split,
    find_dataroot_tables,
    main,
)


def test_split_guard_rejects_val_on_mini():
    try:
        check_split("v1.0-mini", "val")
    except EvalBlocked as exc:
        assert "not compatible" in str(exc)
    else:
        raise AssertionError("expected EvalBlocked")


def test_missing_dataroot_is_blocked(tmp_path):
    try:
        find_dataroot_tables(tmp_path / "no_nuscenes", "v1.0-mini")
    except EvalBlocked as exc:
        assert "not found" in str(exc)
        assert "nuScenes-mini" in str(exc) or "metadata" in str(exc)
    else:
        raise AssertionError("expected EvalBlocked")


def test_cli_writes_blocked_dummy_outputs_without_inventing_metrics(tmp_path):
    submission = write_submission(
        generate_fixture_submission(n_samples=1, n_boxes=1, seed=0),
        tmp_path / "dummy_fixture.json",
    )
    out = tmp_path / "run"
    rc = main(
        [
            "--result-path",
            str(submission),
            "--dataroot",
            str(tmp_path / "missing_nuscenes"),
            "--version",
            "v1.0-mini",
            "--eval-set",
            "mini_val",
            "--output-dir",
            str(out),
            "--dummy",
            "--quiet",
        ]
    )
    assert rc == 3
    metrics_path = out / "metrics_DUMMY.json"
    payload = json.loads(metrics_path.read_text())
    assert payload["dummy"] is True
    assert payload["status"] == "blocked"
    assert payload["metrics"] is None
    assert payload["official_metrics_summary"] is None
    assert payload["blocked_reason"]
    manifest = json.loads((out / "run_manifest_DUMMY.json").read_text())
    assert manifest["dummy"] is True
    assert "DUMMY" in manifest["label"]



def test_refuses_to_score_fake_format_check_manifest(tmp_path):
    """Even with a valid submission, a fake/format-check sidecar must not be scored."""
    import json
    from experiments.dummy_predictions import generate_fixture_submission, write_submission
    from experiments.run_detection_eval import main
    from experiments.schemas import dump_manifest_path

    submission = tmp_path / "format_check_submission.json"
    write_submission(generate_fixture_submission(n_samples=1, n_boxes=3, seed=0), submission)
    sidecar = {
        "schema": "cmpe249-perception-dump-manifest/v1",
        "format_check_only": True,
        "fake": True,
        "note": "FORMAT-ONLY sample. Not a measured result.",
        "model": "stub",
        "precision": "fp32",
        "checkpoint_sha256": None,
    }
    dump_manifest_path(submission).write_text(json.dumps(sidecar, indent=2))
    out = tmp_path / "run"
    # A dataroot is passed so a missing-data block cannot be mistaken for this refusal.
    rc = main(
        [
            "--result-path",
            str(submission),
            "--dataroot",
            str(tmp_path / "would_otherwise_be_checked"),
            "--version",
            "v1.0-mini",
            "--eval-set",
            "mini_val",
            "--output-dir",
            str(out),
            "--quiet",
        ]
    )
    assert rc == 4
    payload = json.loads((out / "metrics_REFUSED.json").read_text())
    assert payload["status"] == "refused_fake_or_format_check"
    assert payload["metrics"] is None
    assert payload["official_metrics_summary"] is None
    assert "format_check_only" in payload["blocked_reason"] or "fake" in payload["blocked_reason"]
    assert "refusing to score" in payload["blocked_reason"]
    # Must not have written an official metrics.json.
    assert not (out / "metrics.json").exists()
