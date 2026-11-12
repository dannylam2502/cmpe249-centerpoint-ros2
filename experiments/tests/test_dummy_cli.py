"""Dummy generator CLI and missing-dataroot behavior."""

from __future__ import annotations

import json

from experiments.dummy_predictions import main


def test_fixture_cli(tmp_path):
    out = tmp_path / "fixture.json"
    assert main(["--mode", "fixture", "--output", str(out), "--n-samples", "2"]) == 0
    data = json.loads(out.read_text())
    assert data["harness"]["dummy"] is True
    assert data["harness"]["mode"] == "fixture"
    assert len(data["results"]) == 2


def test_gt_jitter_without_dataroot_fails(tmp_path):
    rc = main(["--mode", "gt_jitter", "--output", str(tmp_path / "x.json")])
    assert rc == 2
    assert not (tmp_path / "x.json").exists()
