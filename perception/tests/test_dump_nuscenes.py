"""Transforms and official-submission schema tests (no nuScenes dataset)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from perception.constants import MAX_SWEEPS
from perception.dump_nuscenes import (
    ALLOWED_ATTRIBUTES,
    ATTRIBUTE_RULE,
    DEFAULT_SCORE_THRESH,
    DETECTION_NAMES,
    FAKE_TOKEN_FORMAT_CHECK_TOKEN,
    MAX_BOXES_PER_SAMPLE,
    MACHINE_BLOCK_KEYS,
    OFFICIAL_META,
    REQUIRED_MANIFEST_KEYS,
    REQUIRED_REAL_NONNULL,
    YAML_HEAD_SCORE_THRESH,
    SensorPose,
    apply_head_score_threshold_override,
    assert_valid_manifest,
    assert_valid_submission,
    attribute_for_box,
    boxes_lidar_to_global,
    build_manifest,
    build_submission,
    format_check_submission_from_stub,
    machine_info,
    openpcdet_lwh_to_nuscenes_wlh,
    pad_prior_sweeps,
    predict_boxes_to_nusc_annos,
    validate_manifest,
    validate_submission,
    yaw_to_quat_wxyz,
)
from perception.stub import STUB_BOXES, STUB_LABELS, STUB_SCORES, StubDetector

REPO = Path(__file__).resolve().parents[1]
SAMPLE_FRAME = REPO / "samples" / "sample_frame.npy"
FORMAT_JSON = REPO / "samples" / "format_check_submission.json"
FORMAT_MANIFEST = REPO / "samples" / "format_check_submission.manifest.json"


def test_lwh_to_wlh_swap():
    # OpenPCDet (dx, dy, dz) = (length, width, height)
    # nuScenes size = (width, length, height)
    assert openpcdet_lwh_to_nuscenes_wlh([4.4, 1.8, 1.6]) == [1.8, 4.4, 1.6]


def test_identity_pose_keeps_center_and_velocity_reorders_size():
    boxes = np.asarray(
        [[3.0, 4.0, 1.0, 5.0, 2.0, 1.5, 0.4, 0.7, -0.2]],
        dtype=np.float32,
    )
    trans, quats, vel = boxes_lidar_to_global(boxes, SensorPose.identity(), SensorPose.identity())
    np.testing.assert_allclose(trans[0], [3.0, 4.0, 1.0], atol=1e-7)
    np.testing.assert_allclose(vel[0], [0.7, -0.2], atol=1e-7)
    expected_q = yaw_to_quat_wxyz(0.4)
    # w may be flipped to be non-negative; 0.4/2 is positive so no flip
    np.testing.assert_allclose(quats[0], expected_q, atol=1e-7)
    annos = predict_boxes_to_nusc_annos(
        "tok",
        boxes,
        scores=np.array([0.9]),
        labels=np.array([0]),
        label_names=["car"] + ["truck"] * 9,
        lidar2ego=SensorPose.identity(),
        ego2global=SensorPose.identity(),
        score_thresh=0.0,
    )
    assert annos[0]["size"] == [2.0, 5.0, 1.5]
    assert annos[0]["detection_name"] == "car"
    assert annos[0]["sample_token"] == "tok"


def test_known_90deg_lidar_to_ego_then_translation():
    """90° about z (lidar -> ego), then translate [10, 20, 3]; ego->global identity.

    A point on +x should land on +y, then shift. Yaw 0 (facing +x) becomes +y
    (yaw = pi/2). Velocity (1, 0) becomes (0, 1). Size is unchanged by pose.
    """
    boxes = np.asarray(
        [[1.0, 0.0, 0.5, 4.0, 2.0, 1.6, 0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    half = 0.25 * math.pi  # 90° / 2
    lidar2ego = SensorPose(
        rotation_wxyz=(math.cos(half), 0.0, 0.0, math.sin(half)),
        translation=(10.0, 20.0, 3.0),
    )
    trans, quats, vel = boxes_lidar_to_global(boxes, lidar2ego, SensorPose.identity())
    np.testing.assert_allclose(trans[0], [10.0, 21.0, 3.5], atol=1e-9)
    np.testing.assert_allclose(vel[0], [0.0, 1.0], atol=1e-9)
    # Facing +y: quaternion for yaw = pi/2
    expected_q = yaw_to_quat_wxyz(math.pi / 2)
    # Allow q / -q
    align = 1.0 if np.dot(quats[0], expected_q) >= 0 else -1.0
    np.testing.assert_allclose(quats[0], align * expected_q, atol=1e-9)


def test_ego_to_global_translation_only_shifts_center_not_velocity():
    boxes = np.asarray(
        [[1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 0.5, 0.25]],
        dtype=np.float64,
    )
    ego2global = SensorPose(rotation_wxyz=(1.0, 0.0, 0.0, 0.0), translation=(100.0, -5.0, 2.0))
    trans, _, vel = boxes_lidar_to_global(boxes, SensorPose.identity(), ego2global)
    np.testing.assert_allclose(trans[0], [101.0, -3.0, 5.0], atol=1e-9)
    np.testing.assert_allclose(vel[0], [0.5, 0.25], atol=1e-9)


def test_chained_rotation_and_translation_both_frames():
    # lidar->ego: 90° z, trans (1, 0, 0); ego->global: 90° z, trans (0, 0, 2)
    # point (1, 0, 0):
    #   after lidar->ego: (0, 1, 0) + (1, 0, 0) = (1, 1, 0)
    #   after ego->global: (-1, 1, 0) + (0, 0, 2) = (-1, 1, 2)
    boxes = np.asarray(
        [[1.0, 0.0, 0.0, 3.0, 1.0, 1.0, 0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    half = 0.25 * math.pi
    q90 = (math.cos(half), 0.0, 0.0, math.sin(half))
    trans, _, vel = boxes_lidar_to_global(
        boxes,
        SensorPose(q90, (1.0, 0.0, 0.0)),
        SensorPose(q90, (0.0, 0.0, 2.0)),
    )
    np.testing.assert_allclose(trans[0], [-1.0, 1.0, 2.0], atol=1e-9)
    # vel (1,0,0) -> (0,1,0) -> (-1, 0, 0)
    np.testing.assert_allclose(vel[0], [-1.0, 0.0], atol=1e-9)


def test_empty_boxes_identity():
    trans, quats, vel = boxes_lidar_to_global(
        np.zeros((0, 9), dtype=np.float32), SensorPose.identity(), SensorPose.identity()
    )
    assert trans.shape == (0, 3)
    assert quats.shape == (0, 4)
    assert vel.shape == (0, 2)


def test_score_threshold_and_top_k_cap():
    n = 8
    boxes = np.zeros((n, 9), dtype=np.float32)
    boxes[:, 3:6] = [2.0, 1.0, 1.0]
    scores = np.linspace(0.01, 0.80, n, dtype=np.float32)  # 0.01 .. 0.80
    labels = np.zeros((n,), dtype=np.int32)
    names = ["car"] * 10
    # thresh 0.05 drops 0.01 (and maybe the next depending on linspace)
    annos = predict_boxes_to_nusc_annos(
        "t",
        boxes,
        scores,
        labels,
        names,
        SensorPose.identity(),
        SensorPose.identity(),
        score_thresh=0.05,
        max_boxes=3,
    )
    assert len(annos) == 3
    kept_scores = [a["detection_score"] for a in annos]
    assert kept_scores == sorted(kept_scores, reverse=True)
    assert min(kept_scores) >= 0.05


def test_attributes_match_openpcdet_rules():
    # speed > 0.2
    assert attribute_for_box("car", 0.5, 0.0) == "vehicle.moving"
    assert attribute_for_box("bicycle", 0.3, 0.0) == "cycle.with_rider"
    # speed <= 0.2
    assert attribute_for_box("pedestrian", 0.0, 0.0) == "pedestrian.standing"
    assert attribute_for_box("bus", 0.1, 0.0) == "vehicle.stopped"
    assert attribute_for_box("car", 0.0, 0.0) == "vehicle.parked"  # most common fallback
    # official: these classes have no attributes
    assert attribute_for_box("barrier", 0.0, 0.0) == ""
    assert attribute_for_box("traffic_cone", 9.0, 9.0) == ""


def test_validator_accepts_legal_submission_and_rejects_rule_breaks():
    good = build_submission(
        {
            "abc": [
                {
                    "sample_token": "abc",
                    "translation": [1.0, 2.0, 0.5],
                    "size": [1.8, 4.4, 1.6],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                    "velocity": [0.1, 0.0],
                    "detection_name": "car",
                    "detection_score": 0.9,
                    "attribute_name": "vehicle.parked",
                }
            ],
            "empty": [],
        }
    )
    assert validate_submission(good, required_tokens=["abc", "empty"]) == []
    assert_valid_submission(good, required_tokens=["abc", "empty"])

    missing_token = json.loads(json.dumps(good))
    del missing_token["results"]["empty"]
    errs = validate_submission(missing_token, required_tokens=["abc", "empty"])
    assert any("missing required sample tokens" in e for e in errs)

    bad_attr = json.loads(json.dumps(good))
    bad_attr["results"]["abc"][0]["attribute_name"] = "cycle.with_rider"
    errs = validate_submission(bad_attr)
    assert any("attribute_name" in e for e in errs)

    bad_wlh = json.loads(json.dumps(good))
    bad_wlh["results"]["abc"][0]["size"] = [4.4, 1.8]  # wrong length
    errs = validate_submission(bad_wlh)
    assert any("size" in e and "length 3" in e for e in errs)

    bad_meta = json.loads(json.dumps(good))
    bad_meta["meta"]["use_lidar"] = False
    errs = validate_submission(bad_meta)
    assert any("use_lidar" in e for e in errs)

    extra_meta = json.loads(json.dumps(good))
    extra_meta["meta"]["format_check_only"] = True
    errs = validate_submission(extra_meta)
    assert any("unexpected keys" in e for e in errs)

    too_many = build_submission({"abc": [{"sample_token": "abc",
                                          "translation": [0, 0, 0],
                                          "size": [1, 1, 1],
                                          "rotation": [1, 0, 0, 0],
                                          "velocity": [0, 0],
                                          "detection_name": "barrier",
                                          "detection_score": 0.1,
                                          "attribute_name": ""}] * (MAX_BOXES_PER_SAMPLE + 1)})
    errs = validate_submission(too_many)
    assert any("500" in e for e in errs)


def test_format_check_builder_and_checked_in_sample():
    points = np.load(SAMPLE_FRAME)
    submission, manifest = format_check_submission_from_stub(points)
    assert manifest["format_check_only"] is True
    assert manifest["fake"] is True
    assert manifest["dump_score_threshold"] == DEFAULT_SCORE_THRESH == 0.05
    assert manifest["head_score_threshold_override"] is None
    assert manifest["attribute_rule"] == ATTRIBUTE_RULE
    assert manifest["nsweeps"] == MAX_SWEEPS == 10
    assert manifest["n_real_sweeps"] == {FAKE_TOKEN_FORMAT_CHECK_TOKEN: 0}
    assert set(manifest["machine"]) >= set(MACHINE_BLOCK_KEYS)
    assert_valid_manifest(manifest, real=False)
    assert FAKE_TOKEN_FORMAT_CHECK_TOKEN in submission["results"]
    assert submission["meta"] == OFFICIAL_META
    assert set(submission.keys()) == {"meta", "results"}
    assert "format_check_only" not in submission["meta"]
    assert "harness" not in submission  # official object only; fake mark is in the sidecar
    assert_valid_submission(submission, required_tokens=[FAKE_TOKEN_FORMAT_CHECK_TOKEN])

    boxes = submission["results"][FAKE_TOKEN_FORMAT_CHECK_TOKEN]
    # Stub has 3 boxes, all scores well above 0.05
    assert len(boxes) == 3
    # First stub box is a car at (8, 0, -0.4), size dx=4.4 dy=1.8 dz=1.6, yaw=0.05, vel=(0.5, 0)
    car = boxes[0]
    assert car["detection_name"] == "car"
    np.testing.assert_allclose(car["translation"], STUB_BOXES[0, :3], atol=1e-5)
    np.testing.assert_allclose(car["size"], [1.8, 4.4, 1.6], atol=1e-5)
    np.testing.assert_allclose(car["velocity"], [0.5, 0.0], atol=1e-5)
    assert car["attribute_name"] == "vehicle.moving"  # speed 0.5 > 0.2
    assert boxes[1]["detection_name"] == "pedestrian"
    assert boxes[1]["attribute_name"] == "pedestrian.standing"
    assert boxes[2]["detection_name"] == "traffic_cone"
    assert boxes[2]["attribute_name"] == ""

    # Checked-in files must match this builder (and stay clearly fake).
    assert FORMAT_JSON.is_file() and FORMAT_MANIFEST.is_file()
    on_disk = json.loads(FORMAT_JSON.read_text())
    on_disk_man = json.loads(FORMAT_MANIFEST.read_text())
    assert on_disk["results"] == submission["results"]
    assert on_disk["meta"] == OFFICIAL_META
    assert on_disk_man["format_check_only"] is True
    assert on_disk_man["dump_score_threshold"] == 0.05
    assert on_disk_man["attribute_rule"] == ATTRIBUTE_RULE
    assert on_disk_man["nsweeps"] == 10
    assert on_disk_man["n_real_sweeps"] == {FAKE_TOKEN_FORMAT_CHECK_TOKEN: 0}
    assert on_disk_man["head_score_threshold_override"] is None
    assert isinstance(on_disk_man["machine"], dict)
    assert "FAKE_TOKEN" in on_disk_man["note"] or "not in any" in on_disk_man["note"]
    # Timestamp and git hash change when we regenerate; results must stay in sync.
    assert_valid_manifest(on_disk_man, real=False)


def test_detection_names_cover_official_set():
    assert set(DETECTION_NAMES) == set(
        ["car", "truck", "bus", "trailer", "construction_vehicle",
         "pedestrian", "motorcycle", "bicycle", "traffic_cone", "barrier"]
    )
    for name in DETECTION_NAMES:
        assert name in ALLOWED_ATTRIBUTES
    assert ALLOWED_ATTRIBUTES["barrier"] == frozenset({""})



# ---------------------------------------------------------------------------
# Sweep padding (OpenPCDet fill_trainval_infos) and manifest keys
# ---------------------------------------------------------------------------


def test_pad_prior_sweeps_no_real_copies_keyframe():
    """No prev frames: pad with the keyframe, then repeat it to MAX_SWEEPS-1."""
    key = {"id": "key", "time_lag": 0.0}
    padded, n_real = pad_prior_sweeps([], key, max_sweeps=10)
    assert n_real == 0
    assert len(padded) == 9
    assert padded == [key] * 9


def test_pad_prior_sweeps_repeats_last_real():
    real = [{"id": "s1"}, {"id": "s2"}]
    padded, n_real = pad_prior_sweeps(real, {"id": "key"}, max_sweeps=10)
    assert n_real == 2
    assert len(padded) == 9
    assert padded[:2] == real
    assert padded[2:] == [{"id": "s2"}] * 7


def test_pad_prior_sweeps_exactly_needed_is_a_no_op():
    real = [{"id": i} for i in range(9)]
    padded, n_real = pad_prior_sweeps(real, {"id": "key"}, max_sweeps=10)
    assert n_real == 9
    assert padded == real


def test_pad_prior_sweeps_truncates_to_needed():
    real = [{"id": i} for i in range(12)]
    padded, n_real = pad_prior_sweeps(real, {"id": "key"}, max_sweeps=10)
    assert n_real == 9
    assert padded == real[:9]


def test_pad_prior_sweeps_max_sweeps_one_is_empty():
    padded, n_real = pad_prior_sweeps([{"id": "s1"}], {"id": "key"}, max_sweeps=1)
    assert padded == []
    assert n_real == 0


def test_pad_prior_sweeps_rejects_invalid_max():
    with pytest.raises(ValueError, match="max_sweeps"):
        pad_prior_sweeps([], {"id": "key"}, max_sweeps=0)


def test_head_override_lowers_yaml_thresh_to_dump_thresh():
    class _Head:
        def __init__(self):
            self.model_cfg = {"POST_PROCESSING": {"SCORE_THRESH": YAML_HEAD_SCORE_THRESH}}

    class _Det:
        def __init__(self):
            self._net = type("N", (), {"dense_head": _Head()})()

    det = _Det()
    out = apply_head_score_threshold_override(det, DEFAULT_SCORE_THRESH)
    assert out == {"original": 0.1, "set_to": 0.05}
    assert det._net.dense_head.model_cfg["POST_PROCESSING"]["SCORE_THRESH"] == 0.05


def test_head_override_none_for_stub():
    assert apply_head_score_threshold_override(StubDetector(), 0.05) is None


def test_head_override_disabled_records_original():
    class _Head:
        def __init__(self):
            self.model_cfg = {"POST_PROCESSING": {"SCORE_THRESH": 0.1}}

    class _Det:
        def __init__(self):
            self._net = type("N", (), {"dense_head": _Head()})()

    det = _Det()
    out = apply_head_score_threshold_override(det, 0.05, enabled=False)
    assert out == {"original": 0.1, "set_to": 0.1}
    assert det._net.dense_head.model_cfg["POST_PROCESSING"]["SCORE_THRESH"] == 0.1


def _complete_real_manifest(**overrides):
    base = {
        "schema": "cmpe249-perception-dump-manifest/v1",
        "timestamp_america_los_angeles": "2026-11-12 12:00:00 PST",
        "format_check_only": False,
        "fake": False,
        "matrix_cell_id": "A1-mini",
        "model": "pillar",
        "precision": "fp32",
        "config_path": "cbgs_dyn_pp_centerpoint.yaml",
        "checkpoint_sha256": "a" * 64,
        "openpcdet_commit": "233f849829b6ac19afb8af8837a0246890908755",
        "inference_git_commit": "b" * 40,
        "dump_score_threshold": 0.05,
        "head_score_threshold_override": {"original": 0.1, "set_to": 0.05},
        "nsweeps": 10,
        "n_real_sweeps": {"tok-a": 3, "tok-b": 9},
        "attribute_rule": ATTRIBUTE_RULE,
        "POINT_CLOUD_RANGE": [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
        "voxel_or_pillar_size": [0.2, 0.2, 8.0],
        "dataset_version": "v1.0-mini",
        "eval_set": "mini_val",
        "machine": machine_info(hostname="test-host"),
    }
    base.update(overrides)
    return base


def test_validate_manifest_accepts_complete_real_and_rejects_gaps():
    good = _complete_real_manifest()
    assert validate_manifest(good, real=True) == []
    assert_valid_manifest(good, real=True)

    missing_cell = dict(good)
    missing_cell["matrix_cell_id"] = None
    errs = validate_manifest(missing_cell, real=True)
    assert any("matrix_cell_id" in e for e in errs)

    missing_key = dict(good)
    del missing_key["dump_score_threshold"]
    errs = validate_manifest(missing_key, real=True)
    assert any("dump_score_threshold" in e for e in errs)

    string_machine = dict(good)
    string_machine["machine"] = "just-a-hostname"
    errs = validate_manifest(string_machine, real=True)
    assert any("machine must be an object" in e for e in errs)

    bad_override = dict(good)
    bad_override["head_score_threshold_override"] = 0.1
    errs = validate_manifest(bad_override, real=True)
    assert any("head_score_threshold_override" in e for e in errs)

    null_override = dict(good)
    null_override["head_score_threshold_override"] = None
    errs = validate_manifest(null_override, real=True)
    assert any("head_score_threshold_override" in e for e in errs)

    bad_attr = dict(good)
    bad_attr["attribute_rule"] = "something_else"
    errs = validate_manifest(bad_attr, real=True)
    assert any("attribute_rule" in e for e in errs)

    # Format-check may leave cell / ckpt / range null, but must still have the keys.
    fmt = format_check_submission_from_stub()[1]
    assert set(REQUIRED_MANIFEST_KEYS) <= set(fmt)
    assert validate_manifest(fmt, real=False) == []
    # And must not pass as a real dump.
    assert validate_manifest(fmt, real=True)


def test_machine_info_has_required_keys():
    info = machine_info(hostname="box-test")
    assert set(info) >= set(MACHINE_BLOCK_KEYS)
    assert info["hostname"] == "box-test"


def test_required_real_keys_are_documented():
    # Sanity: the required-real set is a subset of the key list, plus
    # head_score_threshold_override is required-as-a-key everywhere (null OK
    # only on format-check).
    assert "head_score_threshold_override" in REQUIRED_MANIFEST_KEYS
    assert "dump_score_threshold" in REQUIRED_MANIFEST_KEYS
    assert "attribute_rule" in REQUIRED_MANIFEST_KEYS
    assert "n_real_sweeps" in REQUIRED_MANIFEST_KEYS
    assert "checkpoint_sha256" in REQUIRED_REAL_NONNULL
    assert "config_path" in REQUIRED_REAL_NONNULL
    assert "matrix_cell_id" in REQUIRED_REAL_NONNULL
