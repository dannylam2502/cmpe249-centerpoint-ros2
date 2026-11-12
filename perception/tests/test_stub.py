"""End-to-end StubDetector tests (numpy only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from perception import LABEL_NAMES, StubDetector, aggregate_sweeps, load_nuscenes_bin
from perception.stub import STUB_BOXES, STUB_LABELS, STUB_SCORES

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "samples" / "sample_frame.npy"
EXPECTED = REPO / "samples" / "expected_stub.json"


def test_sample_frame_exists_and_has_five_columns():
    assert SAMPLE.is_file(), f"missing {SAMPLE}"
    points = np.load(SAMPLE)
    assert points.ndim == 2 and points.shape[1] == 5
    assert points.shape[0] > 100
    assert points.dtype == np.float32
    # keyframe-only sample: time_lag column is zero
    assert np.allclose(points[:, 4], 0.0)


def test_stub_matches_frozen_json():
    points = np.load(SAMPLE)
    out = StubDetector().predict(points)
    expected = json.loads(EXPECTED.read_text())

    np.testing.assert_allclose(out["boxes"], np.asarray(expected["boxes"], dtype=np.float32), rtol=0, atol=1e-6)
    np.testing.assert_allclose(out["scores"], np.asarray(expected["scores"], dtype=np.float32), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(out["labels"], np.asarray(expected["labels"], dtype=np.int32))
    assert out["label_names"] == expected["label_names"] == LABEL_NAMES
    assert out["label_names"][int(out["labels"][0])] == "car"
    assert out["label_names"][int(out["labels"][1])] == "pedestrian"
    assert out["label_names"][int(out["labels"][2])] == "traffic_cone"


def test_stub_is_deterministic_and_ignores_point_values():
    a = StubDetector().predict(np.load(SAMPLE))
    b = StubDetector(model="voxel", precision="fp16", device="cuda").predict(np.ones((32, 5), dtype=np.float32))
    np.testing.assert_array_equal(a["boxes"], b["boxes"])
    np.testing.assert_array_equal(a["scores"], b["scores"])
    np.testing.assert_array_equal(a["labels"], b["labels"])
    np.testing.assert_array_equal(a["boxes"], STUB_BOXES)
    np.testing.assert_array_equal(a["scores"], STUB_SCORES)
    np.testing.assert_array_equal(a["labels"], STUB_LABELS)


def test_stub_empty_cloud_returns_no_boxes():
    out = StubDetector().predict(np.zeros((0, 5), dtype=np.float32))
    assert out["boxes"].shape == (0, 9)
    assert out["scores"].shape == (0,)
    assert out["labels"].shape == (0,)
    assert out["label_names"] == LABEL_NAMES


def test_stub_rejects_bad_shape():
    det = StubDetector()
    with pytest.raises(ValueError, match="shape"):
        det.predict(np.zeros((10, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        det.predict(np.zeros((10,), dtype=np.float32))


def test_stub_rejects_bad_ctor_args():
    with pytest.raises(ValueError):
        StubDetector(model="pointpillar")
    with pytest.raises(ValueError):
        StubDetector(precision="bf16")


def test_aggregate_sweeps_appends_time_lag_and_transforms():
    key = np.array([[1.0, 0.0, 0.0, 0.5]], dtype=np.float32)
    # Translate sweep points by +10 m in x via a 4x4 matrix, time_lag=0.25
    tm = np.eye(4, dtype=np.float64)
    tm[0, 3] = 10.0
    sweep_pts = np.array([[0.0, 2.0, 0.0, 0.3], [0.0, 0.0, 0.0, 0.1]], dtype=np.float32)
    out = aggregate_sweeps(
        key,
        sweeps=[{"points": sweep_pts, "transform_matrix": tm, "time_lag": 0.25}],
    )
    # ego-radius 1.0 drops the (0,0) sweep point before transform
    assert out.shape == (2, 5)
    np.testing.assert_allclose(out[0], [1.0, 0.0, 0.0, 0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(out[1], [10.0, 2.0, 0.0, 0.3, 0.25], atol=1e-6)


def test_load_nuscenes_bin_rejects_non_multiple_of_five(tmp_path: Path):
    path = tmp_path / "bad.pcd.bin"
    np.arange(6, dtype=np.float32).tofile(path)
    with pytest.raises(ValueError, match="multiple of 5"):
        load_nuscenes_bin(path)


def test_load_nuscenes_bin_keeps_first_four_columns(tmp_path: Path):
    path = tmp_path / "one.pcd.bin"
    packed = np.array([1, 2, 3, 0.4, 7, 4, 5, 6, 0.8, 9], dtype=np.float32)
    packed.tofile(path)
    pts = load_nuscenes_bin(path)
    assert pts.shape == (2, 4)
    np.testing.assert_allclose(pts[0], [1, 2, 3, 0.4])
    np.testing.assert_allclose(pts[1], [4, 5, 6, 0.8])
