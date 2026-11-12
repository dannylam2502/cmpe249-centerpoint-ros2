"""Manifest provenance fields."""

from __future__ import annotations

from experiments.manifest import build_manifest, now_timestamps, resolve_checkpoint_sha256, sha256_text


def test_mini_split_gets_a_caveat():
    manifest = build_manifest(
        version="v1.0-mini",
        eval_set="mini_val",
        dummy=True,
        dummy_mode="fixture",
        status="dummy_harness_test",
        machine={"hostname": "test", "gpu_name": None},
        timestamps=now_timestamps(),
    )
    assert manifest["dummy"] is True
    assert "DUMMY" in manifest["label"]
    assert manifest["split"]["caveat"]
    assert "not zoo-comparable" in manifest["split"]["caveat"]
    assert manifest["timestamp"]["timezone_label"] == "America/Los_Angeles"


def test_checkpoint_hex_and_file(tmp_path):
    digest = "a" * 64
    assert resolve_checkpoint_sha256(digest) == digest
    path = tmp_path / "ckpt.bin"
    path.write_bytes(b"weights")
    assert resolve_checkpoint_sha256(str(path)) == sha256_text(b"weights")


def test_checkpoint_rejects_garbage():
    try:
        resolve_checkpoint_sha256("not-a-hash")
    except ValueError as exc:
        assert "checkpoint SHA256" in str(exc)
    else:
        raise AssertionError("expected ValueError")
