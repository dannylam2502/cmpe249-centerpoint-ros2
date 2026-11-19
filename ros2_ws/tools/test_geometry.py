#!/usr/bin/env python3
"""ROS-free checks for yaw, pack/unpack, bin load, stub, labels, and sweeps."""

from __future__ import annotations

import array
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "centerpoint_ros"))
sys.path.insert(0, str(ROOT / "src" / "nuscenes_publisher"))

from centerpoint_ros.backend import resolve_predictor_model  # noqa: E402
from centerpoint_ros.cloud import unpack_for_predictor, unpack_points  # noqa: E402
from centerpoint_ros.geometry import box_corners, box_line_list, yaw_to_quaternion  # noqa: E402
from centerpoint_ros.predictions import filter_by_score  # noqa: E402
from centerpoint_ros.stub_backend import StubPredictor  # noqa: E402
from nuscenes_publisher.catalog import NuScenesCatalog  # noqa: E402
from nuscenes_publisher.pointcloud import (  # noqa: E402
    load_nuscenes_bin,
    pack_points,
)
from nuscenes_publisher.sweeps import aggregate_sweeps, pad_prior_sweeps  # noqa: E402
from nuscenes_publisher.transforms import (  # noqa: E402
    apply_transform,
    lidar_to_lidar_transform,
    transform_matrix,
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
    corners = box_corners(0, 0, 0, 2.0, 2.0, 2.0, math.pi / 2)
    top_front_left = corners[0]
    assert_close(top_front_left, (-1.0, 1.0, 1.0), msg="corner after yaw pi/2")


def test_line_list_count_and_extent():
    pts = box_line_list(10.0, -3.0, 1.0, 4.0, 2.0, 2.0, 0.0)
    if pts.shape != (24, 3):
        raise AssertionError(f"expected 24 points, got {pts.shape}")
    if pts[:, 0].min() < 8 - 1e-9 or pts[:, 0].max() > 12 + 1e-9:
        raise AssertionError(f"x extent {pts[:, 0].min()}..{pts[:, 0].max()}")
    if pts[:, 1].min() < -4 - 1e-9 or pts[:, 1].max() > -2 + 1e-9:
        raise AssertionError(f"y extent {pts[:, 1].min()}..{pts[:, 1].max()}")


def test_pack_unpack_roundtrip():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(17, 5)).astype(np.float32)
    fields, data, step = pack_points(pts)
    if not (isinstance(data, array.array) and data.typecode == "B"):
        raise AssertionError(f"pack_points must return array.array('B'), got {type(data)}")
    if bytes(data) != np.ascontiguousarray(pts, dtype=np.float32).tobytes():
        raise AssertionError("packed bytes must match C-contiguous (N,5) float32")
    names = [name for name, *_ in fields]
    if names != ["x", "y", "z", "intensity", "time_lag"]:
        raise AssertionError(f"5-col fields must be time_lag, not ring: {names}")
    out = unpack_points(data, step, 17, 1, fields)
    assert_close(out, pts, msg="pack/unpack 5-col")
    pred, flags = unpack_for_predictor(data, step, 17, 1, fields)
    assert_close(pred, pts, msg="unpack_for_predictor 5-col")
    if flags["missing_time_lag"] or flags["ignored_ring"]:
        raise AssertionError(flags)
    pts4 = pts[:, :4]
    fields4, data4, step4 = pack_points(pts4)
    names4 = [name for name, *_ in fields4]
    if "ring" in names4 or "time_lag" in names4:
        raise AssertionError(names4)
    out4 = unpack_points(data4, step4, 17, 1, fields4)
    assert_close(out4, pts4, msg="pack/unpack 4-col")
    pred4, flags4 = unpack_for_predictor(data4, step4, 17, 1, fields4)
    if not flags4["missing_time_lag"]:
        raise AssertionError("4-col cloud should pad time_lag")
    assert_close(pred4[:, :4], pts4, msg="padded xyzi")
    assert_close(pred4[:, 4], np.zeros(17), msg="padded lag")


def test_unpack_ignores_ring():
    # Hand-built buffer with x,y,z,intensity,ring — ring must not become time_lag.
    n = 3
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("intensity", "<f4"),
            ("ring", "<f4"),
        ]
    )
    arr = np.zeros(n, dtype=dtype)
    arr["x"] = [1, 2, 3]
    arr["y"] = [4, 5, 6]
    arr["z"] = [7, 8, 9]
    arr["intensity"] = [0.1, 0.2, 0.3]
    arr["ring"] = [10, 20, 30]
    fields = (
        ("x", 0, 7, 1),
        ("y", 4, 7, 1),
        ("z", 8, 7, 1),
        ("intensity", 12, 7, 1),
        ("ring", 16, 7, 1),
    )
    pred, flags = unpack_for_predictor(arr.tobytes(), 20, n, 1, fields)
    if not flags["ignored_ring"] or not flags["missing_time_lag"]:
        raise AssertionError(flags)
    if np.any(pred[:, 4] == arr["ring"]):
        raise AssertionError("ring was fed to predict() as time_lag")
    assert_close(pred[:, 4], np.zeros(n), msg="ring dropped, lag=0")
    assert_close(pred[:, 0], arr["x"])


def test_load_nuscenes_bin_drops_ring(tmp_path: Path):
    raw = np.arange(15, dtype=np.float32)  # 3 points x 5 (ring is 4,9,14)
    path = tmp_path / "demo.pcd.bin"
    raw.tofile(path)
    loaded = load_nuscenes_bin(str(path))
    if loaded.shape != (3, 4):
        raise AssertionError(f"expected (3,4) after dropping ring, got {loaded.shape}")
    expected = raw.reshape(-1, 5)[:, :4]
    assert_close(loaded, expected, msg="drop ring")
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
    for key in ("boxes", "scores", "labels", "label_names"):
        if key not in pred:
            raise AssertionError(f"stub missing {key}")
    if pred["boxes"].shape[1] != 9:
        raise AssertionError(pred["boxes"].shape)
    boxes, scores, labels, velocity = filter_by_score(pred, 0.1)
    if labels != ["car", "pedestrian", "truck"]:
        raise AssertionError(labels)
    if any(lab.isdigit() for lab in labels):
        raise AssertionError(f"integer labels were stringified: {labels}")
    if velocity.shape != (3, 2):
        raise AssertionError(velocity.shape)


def test_filter_int_labels_and_m9():
    pred = {
        "boxes": np.array(
            [[1, 2, 3, 4, 5, 6, 0.1, 0.7, -0.2], [9, 8, 7, 1, 1, 1, 0, 0, 0]],
            dtype=np.float32,
        ),
        "scores": np.array([0.9, 0.05], dtype=np.float32),
        "labels": np.array([0, 8], dtype=np.int32),
        "label_names": [
            "car", "truck", "construction_vehicle", "bus", "trailer",
            "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
        ],
    }
    boxes, scores, labels, vel = filter_by_score(pred, 0.1)
    if boxes.shape != (1, 7):
        raise AssertionError(boxes.shape)
    if labels != ["car"]:
        raise AssertionError(labels)
    assert_close(vel[0], (0.7, -0.2), msg="vx,vy from col 7:9")


def test_resolve_predictor_model():
    if resolve_predictor_model("pillar", "") != "pillar":
        raise AssertionError("pillar")
    if resolve_predictor_model("voxel", "") != "voxel0075":
        raise AssertionError("ROS voxel must map to voxel0075")
    if resolve_predictor_model("voxel", "voxel0075") != "voxel0075":
        raise AssertionError("explicit voxel0075")
    try:
        resolve_predictor_model("voxel", "voxel")
    except ValueError as exc:
        if "voxel0075" not in str(exc):
            raise AssertionError(exc)
    else:
        raise AssertionError("bare voxel must raise")
    try:
        resolve_predictor_model("pillar", "voxel01")
    except NotImplementedError:
        pass
    else:
        raise AssertionError("voxel01 must stay hidden")
    if resolve_predictor_model("voxel", "", force_stub=True) != "stub":
        raise AssertionError("force_stub")


def test_sweep_transform_pure_translation():
    identity_q = (1.0, 0.0, 0.0, 0.0)
    # Ego at t0 = origin, at t1 = +1 m in x. Lidar coincides with ego.
    tm = lidar_to_lidar_transform(
        ref_cs_translation=(0, 0, 0),
        ref_cs_rotation=identity_q,
        ref_pose_translation=(1, 0, 0),
        ref_pose_rotation=identity_q,
        sweep_cs_translation=(0, 0, 0),
        sweep_cs_rotation=identity_q,
        sweep_pose_translation=(0, 0, 0),
        sweep_pose_rotation=identity_q,
    )
    # A point at the origin in the previous lidar frame should appear at (-1,0,0)
    # in the current lidar frame.
    out = apply_transform(np.array([[0.0, 0.0, 0.0]], dtype=np.float32), tm)
    assert_close(out[0], (-1.0, 0.0, 0.0), msg="ego +1m x")
    # Identity when ref == sweep
    ident = lidar_to_lidar_transform(
        (0, 0, 0), identity_q, (3, 4, 5), identity_q,
        (0, 0, 0), identity_q, (3, 4, 5), identity_q,
    )
    assert_close(ident, np.eye(4), msg="same pose is identity")


def test_transform_matrix_inverse_roundtrip():
    q = (math.cos(0.3), 0.0, 0.0, math.sin(0.3))  # rot about z, wxyz
    fwd = transform_matrix((1.5, -2.0, 0.25), q, inverse=False)
    inv = transform_matrix((1.5, -2.0, 0.25), q, inverse=True)
    assert_close(fwd @ inv, np.eye(4), tol=1e-9, msg="T @ Tinv")
    assert_close(inv @ fwd, np.eye(4), tol=1e-9, msg="Tinv @ T")


def test_aggregate_and_pad():
    current = np.array([[0, 0, 0, 1]], dtype=np.float32)
    prior = {
        "points": np.array([[10, 0, 0, 2], [0.1, 0.1, 0, 3]], dtype=np.float32),
        "transform_matrix": np.eye(4),
        "time_lag": 0.05,
    }
    stacked = aggregate_sweeps(current, [prior], max_sweeps=10)
    # ego-radius 1.0 drops the (0.1, 0.1) prior point; current is kept
    if stacked.shape[0] != 2:
        raise AssertionError(stacked.shape)
    assert_close(stacked[0], (0, 0, 0, 1, 0), msg="current lag 0")
    assert_close(stacked[1, 4], 0.05, msg="prior lag")

    padded, n_real = pad_prior_sweeps(["a", "b"], keyframe_pad="K", max_sweeps=10)
    if n_real != 2:
        raise AssertionError(n_real)
    if len(padded) != 9 or padded[0] != "a" or padded[1] != "b" or padded[-1] != "b":
        raise AssertionError(padded)
    padded0, n0 = pad_prior_sweeps([], keyframe_pad="K", max_sweeps=10)
    if n0 != 0 or padded0[0] != "K" or len(padded0) != 9:
        raise AssertionError((n0, padded0))
    padded1, n1 = pad_prior_sweeps(["a"], keyframe_pad="K", max_sweeps=1)
    if padded1 or n1 != 0:
        raise AssertionError((padded1, n1))


def test_catalog_prev_chain(tmp_path: Path):
    version = "v1.0-mini"
    meta = tmp_path / version
    meta.mkdir(parents=True, exist_ok=True)
    (tmp_path / "samples" / "LIDAR_TOP").mkdir(parents=True, exist_ok=True)
    (tmp_path / "sweeps" / "LIDAR_TOP").mkdir(parents=True, exist_ok=True)

    def write_bin(rel, n, offset):
        path = tmp_path / rel
        pts = np.zeros((n, 5), dtype=np.float32)
        pts[:, 0] = np.arange(n) + offset
        pts[:, 3] = 1.0
        pts.tofile(path)
        return rel

    # t0 sweep, t1 sweep, t2 keyframe. Ego moves +1 m x each step. lidar=ego.
    f0 = write_bin("sweeps/LIDAR_TOP/s0.pcd.bin", 2, 0.0)
    f1 = write_bin("sweeps/LIDAR_TOP/s1.pcd.bin", 2, 10.0)
    f2 = write_bin("samples/LIDAR_TOP/k.pcd.bin", 2, 20.0)
    sample_data = [
        {
            "token": "s0",
            "sample_token": "samp",
            "filename": f0,
            "timestamp": 0,
            "is_key_frame": False,
            "prev": "",
            "calibrated_sensor_token": "cs",
            "ego_pose_token": "p0",
        },
        {
            "token": "s1",
            "sample_token": "samp",
            "filename": f1,
            "timestamp": 50_000,  # 0.05 s
            "is_key_frame": False,
            "prev": "s0",
            "calibrated_sensor_token": "cs",
            "ego_pose_token": "p1",
        },
        {
            "token": "kf",
            "sample_token": "samp",
            "filename": f2,
            "timestamp": 100_000,  # 0.10 s
            "is_key_frame": True,
            "prev": "s1",
            "calibrated_sensor_token": "cs",
            "ego_pose_token": "p2",
        },
    ]
    import json
    (meta / "sample_data.json").write_text(json.dumps(sample_data))
    (meta / "calibrated_sensor.json").write_text(json.dumps([
        {"token": "cs", "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
    ]))
    (meta / "ego_pose.json").write_text(json.dumps([
        {"token": "p0", "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]},
        {"token": "p1", "translation": [1, 0, 0], "rotation": [1, 0, 0, 0]},
        {"token": "p2", "translation": [2, 0, 0], "rotation": [1, 0, 0, 0]},
    ]))
    cat = NuScenesCatalog(tmp_path, version=version)
    frames = cat.list_frames(keyframes_only=True)
    if len(frames) != 1:
        raise AssertionError(frames)
    stacked, n_real = cat.stacked_points(frames[0], nsweeps=10)
    if n_real != 2:
        raise AssertionError(n_real)
    # Current: 2 points. walk_prev nearest-first: s1, s0. Pad to 9: [s1]+8*s0.
    # Ego-radius 1.0 is applied in the *sweep* frame before the transform
    # (same as perception.sweeps): s0's point at the origin is dropped,
    # its point at x=1 is kept and then shifted by -2. s1's (10,11) stay
    # and shift by -1. Total: 2 + 2 + 8 = 12.
    if stacked.shape[0] != 12:
        raise AssertionError(f"expected 12 points, got {stacked.shape}")
    if not np.allclose(stacked[:2, 4], 0.0):
        raise AssertionError(stacked[:2, 4])
    if not np.allclose(stacked[2:4, 4], 0.05, atol=1e-6):
        raise AssertionError(stacked[2:4, 4])
    if not np.allclose(stacked[4:, 4], 0.10, atol=1e-6):
        raise AssertionError(stacked[4:, 4])
    if not np.allclose(stacked[2, 0], 9.0, atol=1e-5):
        raise AssertionError(stacked[2])
    if not np.allclose(stacked[4, 0], -1.0, atol=1e-5):
        raise AssertionError(stacked[4])


def test_create_predictor_kwargs_and_stub():
    import importlib
    from types import SimpleNamespace
    from centerpoint_ros.backend import load_predictor

    class Log:
        def info(self, m): print("INFO", m)
        def warn(self, m): print("WARN", m)
        def warning(self, m): print("WARN", m)
        def error(self, m): print("ERR", m)

    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        class P:
            def predict(self, points):
                return {"boxes": np.zeros((0, 9), dtype=np.float32),
                        "scores": np.zeros((0,), dtype=np.float32),
                        "labels": np.zeros((0,), dtype=np.int64),
                        "label_names": []}
        return P()

    fake = SimpleNamespace(create_predictor=factory)
    sys.modules["fake_perception_factory"] = fake
    pred, used = load_predictor(
        "fake_perception_factory",
        ros_model="voxel",
        eval_model="",
        precision="fp16",
        device="cuda",
        ckpt_voxel0075="/tmp/v.pth",
        cfg_voxel0075="/tmp/v.yaml",
        ckpt_pillar="/tmp/p.pth",
        allow_stub=False,
        logger=Log(),
    )
    if captured.get("model") != "voxel0075":
        raise AssertionError(f"expected voxel0075, got {captured}")
    if captured.get("ckpt_voxel0075") != "/tmp/v.pth":
        raise AssertionError(captured)
    if captured.get("cfg_voxel0075") != "/tmp/v.yaml":
        raise AssertionError(captured)
    if used:
        raise AssertionError("should not be stub")

    # Real Cap factory + StubDetector: prefer this repo's perception/ (monorepo
    # main), else the legacy box checkout.
    repo_perc = ROOT.parent / "perception"
    perc_root = repo_perc if (repo_perc / "perception" / "__init__.py").is_file() else Path("/workspace/cmpe249/perception")
    print(f"perception package under test: {perc_root}")
    try:
        sys.path.insert(0, str(perc_root))
        import perception  # noqa: F401
        pred, used = load_predictor(
            "perception",
            ros_model="pillar",
            force_stub=True,
            allow_stub=True,
            device="cpu",
            precision="fp32",
            logger=Log(),
        )
        if not used:
            raise AssertionError("create_predictor('stub') must be flagged used_stub")
        if type(pred).__name__ != "StubDetector":
            raise AssertionError(type(pred))
        sample = perc_root / "samples" / "sample_frame.npy"
        if sample.is_file():
            out = pred.predict(np.load(sample))
            if out["boxes"].shape[1] != 9:
                raise AssertionError(out["boxes"].shape)
    except ImportError as exc:
        print(f"perception not importable ({exc}); real-factory check SKIPPED")


def main() -> int:
    tmp = Path("/tmp/cmpe249_ros2_tests")
    tmp.mkdir(parents=True, exist_ok=True)
    test_yaw_quaternion()
    test_line_list_count_and_extent()
    test_pack_unpack_roundtrip()
    test_unpack_ignores_ring()
    test_load_nuscenes_bin_drops_ring(tmp)
    test_stub_api()
    test_filter_int_labels_and_m9()
    test_resolve_predictor_model()
    test_sweep_transform_pure_translation()
    test_transform_matrix_inverse_roundtrip()
    test_aggregate_and_pad()
    test_catalog_prev_chain(tmp / "mini")
    test_create_predictor_kwargs_and_stub()
    print("All ROS-free checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
