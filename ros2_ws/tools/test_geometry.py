#!/usr/bin/env python3
"""ROS-free checks for yaw, box wireframes, pack/unpack, and the stub backend."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "centerpoint_ros"))
sys.path.insert(0, str(ROOT / "src" / "nuscenes_publisher"))

from centerpoint_ros.geometry import box_corners, box_line_list, yaw_to_quaternion  # noqa: E402
from centerpoint_ros.stub_backend import StubPredictor  # noqa: E402
from centerpoint_ros.cloud import unpack_points  # noqa: E402
from nuscenes_publisher.pointcloud import (  # noqa: E402
    load_nuscenes_bin,
    pack_points,
)


def assert_close(a, b, tol=1e-6, msg=""):
    if not np.allclose(a, b, atol=tol, rtol=0):
        raise AssertionError(f"{msg}: {a} != {b}")


def test_yaw_quaternion():
    qx, qy, qz, qw = yaw_to_quaternion(0.0)
    assert_close((qx, qy, qz, qw), (0.0, 0.0, 0.0, 1.0), msg="yaw 0")
    qx, qy, qz, qw = yaw_to_quaternion(math.pi)
    assert_close((qx, qy), (0.0, 0.0), msg="yaw pi xy")
    assert_close(abs(qz), 1.0, msg="yaw pi qz")
    assert_close(qw, 0.0, msg="yaw pi qw")
    # rotate a unit-x corner by pi/2: should land on +y
    corners = box_corners(0, 0, 0, 2.0, 2.0, 2.0, math.pi / 2)
    # local +l,0,0 at (1,0,0) is not a listed corner; check +l +w +h = (1,1,1)
    # after yaw pi/2: (x,y) = (-1, 1) because R@ (1,1) = (-1, 1)
    top_front_left = corners[0]  # +l +w +h
    assert_close(top_front_left, (-1.0, 1.0, 1.0), msg="corner after yaw pi/2")


def test_line_list_count_and_extent():
    pts = box_line_list(10.0, -3.0, 1.0, 4.0, 2.0, 2.0, 0.0)
    if pts.shape != (24, 3):
        raise AssertionError(f"expected 24 points, got {pts.shape}")
    # axis-aligned: x in [8, 12], y in [-4, -2], z in [0, 2]
    if pts[:, 0].min() < 8 - 1e-9 or pts[:, 0].max() > 12 + 1e-9:
        raise AssertionError(f"x extent {pts[:, 0].min()}..{pts[:, 0].max()}")
    if pts[:, 1].min() < -4 - 1e-9 or pts[:, 1].max() > -2 + 1e-9:
        raise AssertionError(f"y extent {pts[:, 1].min()}..{pts[:, 1].max()}")


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(17, 5)).astype(np.float32)
    fields, data, step = pack_points(pts)
    out = unpack_points(data, step, 17, 1, fields)
    assert_close(out, pts, msg="pack/unpack 5-col")
    pts4 = pts[:, :4]
    fields4, data4, step4 = pack_points(pts4)
    out4 = unpack_points(data4, step4, 17, 1, fields4)
    assert_close(out4, pts4, msg="pack/unpack 4-col")


def test_load_nuscenes_bin_reshape5(tmp_path: Path):
    raw = np.arange(15, dtype=np.float32)  # 3 points x 5
    path = tmp_path / "demo.pcd.bin"
    raw.tofile(path)
    loaded = load_nuscenes_bin(str(path))
    if loaded.shape != (3, 5):
        raise AssertionError(f"expected (3,5), got {loaded.shape}")
    assert_close(loaded, raw.reshape(-1, 5), msg="reshape(-1,5)")
    bad = tmp_path / "bad.pcd.bin"
    np.arange(4, dtype=np.float32).tofile(bad)
    try:
        load_nuscenes_bin(str(bad))
    except ValueError:
        pass
    else:
        raise AssertionError("4-float file should be rejected")


def test_stub_api():
    pred = StubPredictor().predict(np.zeros((10, 5), dtype=np.float32))
    for key in ("boxes", "scores", "labels", "velocity"):
        if key not in pred:
            raise AssertionError(f"stub missing {key}")
    if pred["boxes"].shape[1] != 7:
        raise AssertionError(pred["boxes"].shape)
    if pred["velocity"].shape != (pred["boxes"].shape[0], 2):
        raise AssertionError(pred["velocity"].shape)


def main() -> int:
    tmp = Path("/tmp/cmpe249_ros2_tests")
    tmp.mkdir(parents=True, exist_ok=True)
    test_yaw_quaternion()
    test_line_list_count_and_extent()
    test_pack_unpack_roundtrip()
    test_load_nuscenes_bin_reshape5(tmp)
    test_stub_api()
    print("All ROS-free checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
