"""Dummy generator CLI and missing-dataroot behavior."""

from __future__ import annotations

import json

from experiments.dummy_predictions import main
from experiments.schemas import dump_manifest_path, unscorable_manifest_reason, validate_submission


def test_fixture_cli(tmp_path):
    out = tmp_path / "fixture.json"
    assert main(["--mode", "fixture", "--output", str(out), "--n-samples", "2"]) == 0
    data = json.loads(out.read_text())
    assert set(data) == {"meta", "results"}
    assert validate_submission(data) == []
    assert len(data["results"]) == 2
    sidecar = json.loads(dump_manifest_path(out).read_text())
    assert sidecar["fake"] is True
    assert sidecar["format_check_only"] is True
    assert sidecar["harness_dummy"] is True
    assert sidecar["mode"] == "fixture"
    assert unscorable_manifest_reason(sidecar)


def test_gt_jitter_without_dataroot_fails(tmp_path):
    rc = main(["--mode", "gt_jitter", "--output", str(tmp_path / "x.json")])
    assert rc == 2
    assert not (tmp_path / "x.json").exists()
