"""Convert predict() output into an official nuScenes detection submission.

The official evaluator (`DetectionEval`, config `detection_cvpr_2019`) wants
boxes already in the **global** frame, with nuScenes size order (w, l, h).
`CenterPointDetector.predict` / `StubDetector.predict` emit LiDAR-frame boxes
in OpenPCDet order (dx, dy, dz) = (l, w, h). This module does the conversion.

Attribute assignment follows OpenPCDet's `transform_det_annos_to_nusc_annos`
(velocity threshold 0.2 m/s, then the most common class attribute), with one
deliberate fix: `barrier` and `traffic_cone` always get `""`, because the
official eval (and Ricku's spec) reject any other attribute for those classes.
OpenPCDet's argmax over an all-zero `cls_attr_dist` would otherwise emit
`cycle.with_rider`.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from .constants import (
    BOX_DIM,
    LABEL_NAMES,
    MAX_SWEEPS,
    OPENPCDET_COMMIT,
    PILLAR_CFG_NAME,
    PILLAR_POINT_CLOUD_RANGE,
    PILLAR_VOXEL_SIZE,
    VOXEL_CFG_NAME,
    VOXEL_POINT_CLOUD_RANGE,
    VOXEL_VOXEL_SIZE,
    VOXEL01_CFG_NAME,
    VOXEL01_POINT_CLOUD_RANGE,
    VOXEL01_VOXEL_SIZE,
)
from .sweeps import load_nuscenes_lidar

# Official DetectionEval class set (same ten names as LABEL_NAMES, eval order).
DETECTION_NAMES: tuple[str, ...] = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
)

VEHICLE_CLASSES = frozenset(
    {"car", "truck", "bus", "trailer", "construction_vehicle"}
)
CYCLE_CLASSES = frozenset({"bicycle", "motorcycle"})
CLASSES_WITHOUT_ATTRIBUTES = frozenset({"barrier", "traffic_cone"})

# Official submission meta. Do not add extra keys to this object in a real dump.
OFFICIAL_META: dict[str, bool] = {
    "use_camera": False,
    "use_lidar": True,
    "use_radar": False,
    "use_map": False,
    "use_external": False,
}

MAX_BOXES_PER_SAMPLE = 500
DEFAULT_SCORE_THRESH = 0.05
# Official yaml SCORE_THRESH on CenterHead (both pillar and voxel configs).
YAML_HEAD_SCORE_THRESH = 0.1
ATTRIBUTE_RULE = "openpcdet_speed_0.2"
# OpenPCDet uses this speed (m/s, after the global transform) to pick attributes.
ATTR_SPEED_THRESH = 0.2

# Most common training-set attribute per class, from OpenPCDet cls_attr_dist.
# barrier / traffic_cone are "" (official: these classes have no attributes).
DEFAULT_ATTRIBUTE: dict[str, str] = {
    "car": "vehicle.parked",
    "truck": "vehicle.parked",
    "bus": "vehicle.moving",
    "trailer": "vehicle.parked",
    "construction_vehicle": "vehicle.parked",
    "pedestrian": "pedestrian.moving",
    "motorcycle": "cycle.without_rider",
    "bicycle": "cycle.without_rider",
    "traffic_cone": "",
    "barrier": "",
}

ALLOWED_ATTRIBUTES: dict[str, frozenset[str]] = {
    "car": frozenset({"vehicle.moving", "vehicle.parked", "vehicle.stopped"}),
    "truck": frozenset({"vehicle.moving", "vehicle.parked", "vehicle.stopped"}),
    "bus": frozenset({"vehicle.moving", "vehicle.parked", "vehicle.stopped"}),
    "trailer": frozenset({"vehicle.moving", "vehicle.parked", "vehicle.stopped"}),
    "construction_vehicle": frozenset({"vehicle.moving", "vehicle.parked", "vehicle.stopped"}),
    "pedestrian": frozenset(
        {"pedestrian.moving", "pedestrian.standing", "pedestrian.sitting_lying_down"}
    ),
    "motorcycle": frozenset({"cycle.with_rider", "cycle.without_rider"}),
    "bicycle": frozenset({"cycle.with_rider", "cycle.without_rider"}),
    "traffic_cone": frozenset({""}),
    "barrier": frozenset({""}),
}

FAKE_TOKEN_FORMAT_CHECK_TOKEN = "FAKE_TOKEN_FORMAT_CHECK_ONLY"
PACIFIC = ZoneInfo("America/Los_Angeles")

# Sidecar keys required on every dump (null is only OK on a format-check sidecar
# for fields that cannot be known without a real run).
REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "matrix_cell_id",
    "model",
    "precision",
    "config_path",
    "checkpoint_sha256",
    "openpcdet_commit",
    "inference_git_commit",
    "dump_score_threshold",
    "head_score_threshold_override",
    "nsweeps",
    "n_real_sweeps",
    "attribute_rule",
    "POINT_CLOUD_RANGE",
    "voxel_or_pillar_size",
    "dataset_version",
    "eval_set",
    "machine",
    "timestamp_america_los_angeles",
    "fake",
    "format_check_only",
)
# On a real matrix dump these must be non-null.
REQUIRED_REAL_NONNULL: tuple[str, ...] = (
    "matrix_cell_id",
    "model",
    "precision",
    "config_path",
    "checkpoint_sha256",
    "openpcdet_commit",
    "inference_git_commit",
    "dump_score_threshold",
    "nsweeps",
    "n_real_sweeps",
    "attribute_rule",
    "POINT_CLOUD_RANGE",
    "voxel_or_pillar_size",
    "dataset_version",
    "eval_set",
    "machine",
)
MACHINE_BLOCK_KEYS: tuple[str, ...] = ("hostname", "gpu_name", "driver", "cuda", "torch")


class SubmissionSchemaError(ValueError):
    """The JSON is not a legal official-style detection submission."""


# ---------------------------------------------------------------------------
# Geometry (LiDAR yaw box -> global nuScenes box)
# ---------------------------------------------------------------------------

def yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
    """OpenPCDet / nuScenes Box yaw about z -> unit quaternion [w, x, y, z].

    Matches `pyquaternion.Quaternion(axis=[0, 0, 1], radians=yaw)` used in
    OpenPCDet `boxes_lidar_to_nusenes`.
    """
    half = 0.5 * float(yaw)
    return np.asarray([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def quat_to_rotmat(q_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]))
    n = w * w + x * x + y * y + z * z
    if n <= 0.0:
        raise ValueError(f"zero-norm quaternion: {q_wxyz}")
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_multiply(q1: Sequence[float], q2: Sequence[float]) -> np.ndarray:
    """Hamilton product q1 ⊗ q2 (apply q2 first, then q1). [w, x, y, z]."""
    w1, x1, y1, z1 = (float(c) for c in q1)
    w2, x2, y2, z2 = (float(c) for c in q2)
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _normalize_quat(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n <= 0.0:
        raise ValueError("zero-norm quaternion")
    return q / n


def rotate_translate(points: np.ndarray, q_wxyz: Sequence[float], trans: Sequence[float]) -> np.ndarray:
    """Rotate then translate (N, 3) points. Matches nuScenes Box.rotate + translate."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    out = pts @ quat_to_rotmat(q_wxyz).T + np.asarray(trans, dtype=np.float64).reshape(1, 3)
    return out


def openpcdet_lwh_to_nuscenes_wlh(dx_dy_dz: Sequence[float]) -> list[float]:
    """OpenPCDet (dx, dy, dz)=(length, width, height) -> nuScenes (w, l, h).

    Verified against OpenPCDet `nuscenes_utils.py`:
    loading uses `wlh[:, [1, 0, 2]]` (w,l,h -> l,w,h);
    dumping uses `boxes3d[k, [4, 3, 5]]` (dy, dx, dz).
    """
    dx, dy, dz = (float(dx_dy_dz[0]), float(dx_dy_dz[1]), float(dx_dy_dz[2]))
    return [dy, dx, dz]


@dataclass(frozen=True)
class SensorPose:
    """calibrated_sensor (lidar -> ego) or ego_pose (ego -> global).

    `rotation` is a unit quaternion [w, x, y, z] in the nuScenes record order.
    `translation` is the origin of the source frame, expressed in the destination frame.
    """

    rotation_wxyz: tuple[float, float, float, float]
    translation: tuple[float, float, float]

    @classmethod
    def identity(cls) -> "SensorPose":
        return cls((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    @classmethod
    def from_nusc_record(cls, rec: dict[str, Any]) -> "SensorPose":
        rot = tuple(float(x) for x in rec["rotation"])
        trans = tuple(float(x) for x in rec["translation"])
        if len(rot) != 4 or len(trans) != 3:
            raise ValueError(f"unexpected pose record: rotation={rot}, translation={trans}")
        return cls(rot, trans)  # type: ignore[arg-type]


def attribute_for_box(detection_name: str, vx: float, vy: float) -> str:
    """OpenPCDet attribute rule, with barrier/traffic_cone forced to empty."""
    if detection_name in CLASSES_WITHOUT_ATTRIBUTES:
        return ""
    speed = float(np.hypot(vx, vy))
    attr: str | None
    if speed > ATTR_SPEED_THRESH:
        if detection_name in VEHICLE_CLASSES:
            attr = "vehicle.moving"
        elif detection_name in CYCLE_CLASSES:
            attr = "cycle.with_rider"
        else:
            attr = None
    else:
        if detection_name == "pedestrian":
            attr = "pedestrian.standing"
        elif detection_name == "bus":
            attr = "vehicle.stopped"
        else:
            attr = None
    if attr is None:
        attr = DEFAULT_ATTRIBUTE[detection_name]
    return attr


def boxes_lidar_to_global(
    boxes: np.ndarray,
    lidar2ego: SensorPose,
    ego2global: SensorPose,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform OpenPCDet LiDAR boxes to the global frame.

    Parameters
    ----------
    boxes:
        ``(M, 9)`` array ``(x, y, z, dx, dy, dz, yaw, vx, vy)`` in LIDAR_TOP.

    Returns
    -------
    translation : (M, 3) global centers
    rotation_wxyz : (M, 4) unit quaternions [w, x, y, z] in the global frame
    velocity_xy : (M, 2) global [vx, vy] (vz is set to 0, then rotated, then dropped)
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != BOX_DIM:
        raise ValueError(f"boxes must have shape (M, {BOX_DIM}), got {boxes.shape}")
    m = boxes.shape[0]
    if m == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
        )

    centers = boxes[:, :3]
    yaws = boxes[:, 6]
    vel = np.concatenate(
        [boxes[:, 7:9], np.zeros((m, 1), dtype=np.float64)], axis=1
    )  # vz = 0 per convention, then rotate

    # LiDAR -> ego (rotate about origin, then translate), then ego -> global.
    centers = rotate_translate(centers, lidar2ego.rotation_wxyz, lidar2ego.translation)
    vel = rotate_translate(vel, lidar2ego.rotation_wxyz, (0.0, 0.0, 0.0))
    quats = np.stack(
        [
            _normalize_quat(quat_multiply(lidar2ego.rotation_wxyz, yaw_to_quat_wxyz(yaw)))
            for yaw in yaws
        ],
        axis=0,
    )

    centers = rotate_translate(centers, ego2global.rotation_wxyz, ego2global.translation)
    vel = rotate_translate(vel, ego2global.rotation_wxyz, (0.0, 0.0, 0.0))
    quats = np.stack(
        [_normalize_quat(quat_multiply(ego2global.rotation_wxyz, q)) for q in quats],
        axis=0,
    )
    # Canonicalize: w >= 0 so q and -q don't flip between dumps.
    flip = quats[:, 0] < 0
    quats[flip] *= -1.0
    return centers, quats, vel[:, :2]


def predict_boxes_to_nusc_annos(
    sample_token: str,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    label_names: Sequence[str],
    lidar2ego: SensorPose,
    ego2global: SensorPose,
    score_thresh: float = DEFAULT_SCORE_THRESH,
    max_boxes: int = MAX_BOXES_PER_SAMPLE,
) -> list[dict[str, Any]]:
    """Filter, convert, and cap one frame of predict() output to submission boxes."""
    boxes = np.asarray(boxes)
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    if boxes.shape[0] != scores.shape[0] or boxes.shape[0] != labels.shape[0]:
        raise ValueError("boxes, scores, and labels must have the same length")

    keep = scores >= float(score_thresh)
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    if boxes.shape[0] == 0:
        return []

    order = np.argsort(-scores, kind="stable")
    if order.size > max_boxes:
        order = order[:max_boxes]
    boxes, scores, labels = boxes[order], scores[order], labels[order]

    trans, quats, vel_xy = boxes_lidar_to_global(boxes, lidar2ego, ego2global)
    annos: list[dict[str, Any]] = []
    for i in range(boxes.shape[0]):
        lab = int(labels[i])
        if lab < 0 or lab >= len(label_names):
            raise ValueError(f"label {lab} out of range for label_names")
        name = str(label_names[lab])
        if name not in DETECTION_NAMES:
            raise ValueError(f"detection_name {name!r} is not an official nuScenes class")
        vx, vy = float(vel_xy[i, 0]), float(vel_xy[i, 1])
        annos.append(
            {
                "sample_token": sample_token,
                "translation": [float(trans[i, 0]), float(trans[i, 1]), float(trans[i, 2])],
                "size": openpcdet_lwh_to_nuscenes_wlh(boxes[i, 3:6]),
                "rotation": [float(quats[i, j]) for j in range(4)],
                "velocity": [vx, vy],
                "detection_name": name,
                "detection_score": float(scores[i]),
                "attribute_name": attribute_for_box(name, vx, vy),
            }
        )
    return annos


def official_meta() -> dict[str, bool]:
    return dict(OFFICIAL_META)


def build_submission(results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Wrap a results map in the official meta block (no extra top-level keys)."""
    return {"meta": official_meta(), "results": results}


# ---------------------------------------------------------------------------
# Schema validator (Ricku's rules)
# ---------------------------------------------------------------------------

def _check_vec(prefix: str, field: str, value: Any, length: int, *, positive: bool) -> list[str]:
    errors: list[str] = []
    if not isinstance(value, list):
        return [f"{prefix}.{field} must be a list"]
    if len(value) != length:
        return [f"{prefix}.{field} must have length {length}"]
    for i, item in enumerate(value):
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            errors.append(f"{prefix}.{field}[{i}] must be numeric")
        elif not np.isfinite(float(item)):
            errors.append(f"{prefix}.{field}[{i}] must be finite")
        elif positive and float(item) <= 0:
            errors.append(f"{prefix}.{field}[{i}] must be > 0")
    return errors


def validate_submission(
    data: Any,
    *,
    required_tokens: Iterable[str] | None = None,
) -> list[str]:
    """Return a list of error strings (empty means OK). Does not raise."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["submission must be a JSON object"]

    meta = data.get("meta")
    if not isinstance(meta, dict):
        errors.append("missing or invalid 'meta' object")
    else:
        for key, expected in OFFICIAL_META.items():
            if key not in meta:
                errors.append(f"meta missing required key '{key}'")
            elif not isinstance(meta[key], bool):
                errors.append(f"meta['{key}'] must be a boolean")
            elif meta[key] is not expected:
                errors.append(
                    f"meta['{key}'] must be {expected} for this LiDAR-only dump (got {meta[key]})"
                )
        extra = set(meta) - set(OFFICIAL_META)
        if extra:
            errors.append(
                f"meta has unexpected keys {sorted(extra)}; official meta must contain only {list(OFFICIAL_META)}"
            )

    results = data.get("results")
    if not isinstance(results, dict):
        errors.append("missing or invalid 'results' object (sample_token -> list of boxes)")
        return errors

    if required_tokens is not None:
        required = list(required_tokens)
        missing = [t for t in required if t not in results]
        if missing:
            errors.append(f"results missing required sample tokens (first few): {missing[:5]}")
        # Extra tokens are allowed only if not checking a closed split; still note them
        extra_tokens = [t for t in results if t not in required]
        if extra_tokens and required:
            errors.append(f"results has unexpected sample tokens (first few): {extra_tokens[:5]}")

    for token, boxes in results.items():
        if not isinstance(token, str) or not token:
            errors.append("every results key must be a non-empty sample_token string")
            continue
        if not isinstance(boxes, list):
            errors.append(f"results[{token!r}] must be a list")
            continue
        if len(boxes) > MAX_BOXES_PER_SAMPLE:
            errors.append(
                f"sample {token} has {len(boxes)} boxes; max is {MAX_BOXES_PER_SAMPLE}"
            )
        for i, box in enumerate(boxes):
            errors.extend(_validate_box(token, i, box))
    return errors


def _validate_box(token: str, index: int, box: Any) -> list[str]:
    prefix = f"results[{token!r}][{index}]"
    if not isinstance(box, dict):
        return [f"{prefix} must be an object"]
    errors: list[str] = []
    required = {
        "sample_token": str,
        "translation": list,
        "size": list,
        "rotation": list,
        "velocity": list,
        "detection_name": str,
        "detection_score": (int, float),
        "attribute_name": str,
    }
    for key, typ in required.items():
        if key not in box:
            errors.append(f"{prefix} missing '{key}'")
        elif key == "detection_score" and isinstance(box[key], bool):
            errors.append(f"{prefix}.{key} has the wrong type")
        elif not isinstance(box[key], typ):
            errors.append(f"{prefix}.{key} has the wrong type")

    if isinstance(box.get("sample_token"), str) and box["sample_token"] != token:
        errors.append(f"{prefix}.sample_token does not match the results key")

    errors.extend(_check_vec(prefix, "translation", box.get("translation"), 3, positive=False))
    errors.extend(_check_vec(prefix, "size", box.get("size"), 3, positive=True))
    errors.extend(_check_vec(prefix, "rotation", box.get("rotation"), 4, positive=False))
    errors.extend(_check_vec(prefix, "velocity", box.get("velocity"), 2, positive=False))

    rot = box.get("rotation")
    if isinstance(rot, list) and len(rot) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in rot):
        norm = float(np.linalg.norm(np.asarray(rot, dtype=np.float64)))
        if not np.isfinite(norm) or abs(norm - 1.0) > 1e-3:
            errors.append(f"{prefix}.rotation must be a unit quaternion (norm={norm})")

    name = box.get("detection_name")
    if isinstance(name, str) and name not in DETECTION_NAMES:
        errors.append(f"{prefix}.detection_name {name!r} is not one of the 10 official classes")

    score = box.get("detection_score")
    if isinstance(score, (int, float)) and not isinstance(score, bool) and not (0.0 <= float(score) <= 1.0):
        errors.append(f"{prefix}.detection_score must be in [0, 1]")

    attr = box.get("attribute_name")
    if isinstance(attr, str) and isinstance(name, str) and name in ALLOWED_ATTRIBUTES:
        if attr not in ALLOWED_ATTRIBUTES[name]:
            errors.append(
                f"{prefix}.attribute_name {attr!r} is not valid for class {name!r}; "
                f"allowed: {sorted(ALLOWED_ATTRIBUTES[name])}"
            )
    return errors


def assert_valid_submission(data: Any, *, required_tokens: Iterable[str] | None = None) -> None:
    errors = validate_submission(data, required_tokens=required_tokens)
    if errors:
        raise SubmissionSchemaError(
            "invalid nuScenes submission:\n  - " + "\n  - ".join(errors)
        )


# ---------------------------------------------------------------------------
# Dataset iteration (nuscenes-devkit; optional)
# ---------------------------------------------------------------------------

def _require_nuscenes():
    try:
        from nuscenes.nuscenes import NuScenes
        from nuscenes.utils.splits import create_splits_scenes
    except ImportError as exc:
        raise ImportError(
            "nuscenes-devkit is required to iterate a real split. "
            "Install it in the eval/perception venv. The format-check sample "
            "and transform unit tests do not need it, and this package will "
            "not download nuScenes or accept dataset terms."
        ) from exc
    return NuScenes, create_splits_scenes


def sample_tokens_for_split(nusc: Any, eval_set: str) -> list[str]:
    """Return sample tokens for an official eval set (e.g. mini_val, val)."""
    _, create_splits_scenes = _require_nuscenes()
    splits = create_splits_scenes()
    if eval_set not in splits:
        raise KeyError(f"unknown eval_set {eval_set!r}; known: {sorted(splits)}")
    wanted = set(splits[eval_set])
    tokens = []
    for sample in nusc.sample:
        scene = nusc.get("scene", sample["scene_token"])
        if scene["name"] in wanted:
            tokens.append(sample["token"])
    if not tokens:
        raise RuntimeError(
            f"no samples for eval_set={eval_set!r} in this NuScenes version "
            f"({getattr(nusc, 'version', '?')}). Check dataroot / version."
        )
    return tokens



def pad_prior_sweeps(
    real_sweeps: Sequence[Any],
    keyframe_pad: Any,
    max_sweeps: int = MAX_SWEEPS,
) -> tuple[list[Any], int]:
    """Pad prior sweeps the way OpenPCDet ``fill_trainval_infos`` does.

    Always returns a list of length ``max_sweeps - 1``. If there are no real
    previous ``sample_data`` frames, the keyframe itself is copied into the
    first slot (``transform_matrix=None``, ``time_lag=0`` in OpenPCDet) and
    then repeated. Otherwise the last *real* prior sweep is repeated.
    ``n_real_sweeps`` is the number of real prior frames actually used (not
    counting pads, not counting the keyframe that is loaded separately).

    ``get_lidar_with_sweeps`` then does ``np.random.choice(len(sweeps),
    max_sweeps-1, replace=False)``. When the list is already length
    ``MAX_SWEEPS-1``, that is a permutation of *all* padded entries; we
    therefore consume the whole padded list (same multiset of points; dump
    stays deterministic).
    """
    if max_sweeps < 1:
        raise ValueError(f"max_sweeps must be >= 1, got {max_sweeps}")
    needed = max_sweeps - 1
    n_real = min(len(real_sweeps), needed)
    out: list[Any] = list(real_sweeps[:n_real])
    if needed == 0:
        return out, n_real
    if not out:
        out.append(keyframe_pad)
    while len(out) < needed:
        out.append(out[-1])
    if len(out) != needed:
        raise AssertionError(
            f"padded sweep list has length {len(out)}, expected {needed} "
            f"(MAX_SWEEPS-1={needed})"
        )
    return out, n_real


def _pose_chain_from_nusc(nusc: Any, sample_token: str) -> tuple[SensorPose, SensorPose, str]:
    sample = nusc.get("sample", sample_token)
    sd_token = sample["data"]["LIDAR_TOP"]
    sd = nusc.get("sample_data", sd_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return SensorPose.from_nusc_record(cs), SensorPose.from_nusc_record(pose), sd_token


def load_aggregated_lidar_for_sample(
    nusc: Any,
    sample_token: str,
    max_sweeps: int = MAX_SWEEPS,
) -> tuple[np.ndarray, SensorPose, SensorPose, int]:
    """Load LIDAR_TOP + previous sweeps in the keyframe LiDAR frame.

    Sweep *collection and padding* match OpenPCDet
    ``nuscenes_utils.fill_trainval_infos`` (always ``max_sweeps-1`` priors:
    walk ``sample_data['prev']``, then pad with the keyframe if none exist,
    else repeat the last real sweep; assert the length).

    Sweep *consumption* matches ``NuScenesDataset.get_lidar_with_sweeps``
    with ``MAX_SWEEPS``: that function draws ``max_sweeps-1`` entries
    without replacement from the already-padded list, i.e. it takes all of
    them (in random order). We take all in stored order so the dump is
    deterministic; the point multiset is the same.

    Returns ``(points, lidar2ego, ego2global, n_real_sweeps)``.
    ``n_real_sweeps`` does not include the keyframe or padded repeats.
    """
    from functools import reduce

    from nuscenes.utils.geometry_utils import transform_matrix
    from pyquaternion import Quaternion

    sample = nusc.get("sample", sample_token)
    sd_token = sample["data"]["LIDAR_TOP"]
    sd = nusc.get("sample_data", sd_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    lidar_path = nusc.get_sample_data_path(sd_token)

    ref_from_car = transform_matrix(cs["translation"], Quaternion(cs["rotation"]), inverse=True)
    car_from_global = transform_matrix(pose["translation"], Quaternion(pose["rotation"]), inverse=True)
    ref_time = 1e-6 * sd["timestamp"]

    keyframe_pad = {
        "path": lidar_path,
        "transform_matrix": None,
        "time_lag": 0.0,
    }

    real: list[dict[str, Any]] = []
    curr = sd
    # Walk prev at most needed times (same bound as the official while-loop).
    needed = max_sweeps - 1
    while curr.get("prev") and len(real) < needed:
        curr = nusc.get("sample_data", curr["prev"])
        curr_pose = nusc.get("ego_pose", curr["ego_pose_token"])
        curr_cs = nusc.get("calibrated_sensor", curr["calibrated_sensor_token"])
        global_from_car = transform_matrix(
            curr_pose["translation"], Quaternion(curr_pose["rotation"]), inverse=False
        )
        car_from_current = transform_matrix(
            curr_cs["translation"], Quaternion(curr_cs["rotation"]), inverse=False
        )
        tm = reduce(np.dot, [ref_from_car, car_from_global, global_from_car, car_from_current])
        real.append(
            {
                "path": nusc.get_sample_data_path(curr["token"]),
                "transform_matrix": tm,
                "time_lag": ref_time - 1e-6 * curr["timestamp"],
            }
        )

    padded, n_real = pad_prior_sweeps(real, keyframe_pad, max_sweeps=max_sweeps)
    sweep_paths = [s["path"] for s in padded]
    transforms = [s["transform_matrix"] for s in padded]
    lags = [s["time_lag"] for s in padded]

    points = load_nuscenes_lidar(
        lidar_path,
        sweep_paths=sweep_paths or None,
        sweep_transforms=transforms or None,
        sweep_time_lags=lags or None,
        max_sweeps=max_sweeps,
    )
    return points, SensorPose.from_nusc_record(cs), SensorPose.from_nusc_record(pose), n_real


def apply_head_score_threshold_override(
    detector: Any,
    dump_score_threshold: float,
    *,
    enabled: bool = True,
) -> dict[str, float] | None:
    """Lower the CenterPoint head thresh so a 0.05 dump is reachable.

    Returns ``{"original": <yaml/head value>, "set_to": <value after>}`` when
    a CenterPoint head is present, or ``None`` for StubDetector (no head).
    ``predict()``'s default constructor is unchanged; this only mutates an
    already-built network.
    """
    net = getattr(detector, "_net", None)
    if net is None or not hasattr(net, "dense_head"):
        return None
    cfg = getattr(net.dense_head, "model_cfg", None)
    if cfg is None or "POST_PROCESSING" not in cfg:
        return None
    original = float(cfg["POST_PROCESSING"].get("SCORE_THRESH", YAML_HEAD_SCORE_THRESH))
    set_to = original
    if enabled and dump_score_threshold < original:
        cfg["POST_PROCESSING"]["SCORE_THRESH"] = float(dump_score_threshold)
        set_to = float(dump_score_threshold)
    return {"original": original, "set_to": set_to}


def dump_split(
    detector: Any,
    nusc: Any,
    eval_set: str,
    *,
    score_thresh: float = DEFAULT_SCORE_THRESH,
    max_boxes: int = MAX_BOXES_PER_SAMPLE,
    max_sweeps: int = MAX_SWEEPS,
    try_lower_head_thresh: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run predict() on every sample in ``eval_set``.

    Returns ``(submission, dump_info)`` where ``dump_info`` has
    ``n_real_sweeps`` (token -> int) and ``head_score_threshold_override``.
    Neither belongs in the submission JSON.
    """
    tokens = sample_tokens_for_split(nusc, eval_set)
    override = apply_head_score_threshold_override(
        detector, score_thresh, enabled=try_lower_head_thresh
    )

    results: dict[str, list[dict[str, Any]]] = {}
    n_real_sweeps: dict[str, int] = {}
    for token in tokens:
        points, lidar2ego, ego2global, n_real = load_aggregated_lidar_for_sample(
            nusc, token, max_sweeps=max_sweeps
        )
        n_real_sweeps[token] = int(n_real)
        pred = detector.predict(points)
        results[token] = predict_boxes_to_nusc_annos(
            sample_token=token,
            boxes=pred["boxes"],
            scores=pred["scores"],
            labels=pred["labels"],
            label_names=pred.get("label_names", LABEL_NAMES),
            lidar2ego=lidar2ego,
            ego2global=ego2global,
            score_thresh=score_thresh,
            max_boxes=max_boxes,
        )
    submission = build_submission(results)
    assert_valid_submission(submission, required_tokens=tokens)
    return submission, {
        "n_real_sweeps": n_real_sweeps,
        "head_score_threshold_override": override,
    }


# ---------------------------------------------------------------------------
# Manifest + format-check sample
# ---------------------------------------------------------------------------

def sha256_file(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inference_git_commit(repo_dir: str | Path | None = None) -> str | None:
    root = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[1]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def inference_git_dirty(repo_dir: str | Path | None = None) -> bool | None:
    """True if tracked files differ from HEAD (so the commit hash alone is not the code that ran)."""
    root = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[1]
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, text=True, stderr=subprocess.DEVNULL,
        )
        return bool(out.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def now_pacific() -> str:
    return datetime.now(PACIFIC).strftime("%Y-%m-%d %H:%M:%S %Z")


def model_slug(model: str) -> str:
    mapping = {
        "pillar": "pillar",
        "voxel": "voxel0075",
        "voxel0075": "voxel0075",
        "voxel01": "voxel01",
        "stub": "stub",
    }
    if model not in mapping:
        raise ValueError(f"unknown model {model!r}")
    return mapping[model]


def config_defaults_for_model(model: str) -> dict[str, Any]:
    slug = model_slug(model) if model != "stub" else "stub"
    if slug == "pillar":
        return {
            "config_name": PILLAR_CFG_NAME,
            "POINT_CLOUD_RANGE": list(PILLAR_POINT_CLOUD_RANGE),
            "voxel_or_pillar_size": list(PILLAR_VOXEL_SIZE),
        }
    if slug == "voxel0075":
        return {
            "config_name": VOXEL_CFG_NAME,
            "POINT_CLOUD_RANGE": list(VOXEL_POINT_CLOUD_RANGE),
            "voxel_or_pillar_size": list(VOXEL_VOXEL_SIZE),
        }
    if slug == "voxel01":
        return {
            "config_name": VOXEL01_CFG_NAME,
            "POINT_CLOUD_RANGE": list(VOXEL01_POINT_CLOUD_RANGE),
            "voxel_or_pillar_size": list(VOXEL01_VOXEL_SIZE),
        }
    return {"config_name": None, "POINT_CLOUD_RANGE": None, "voxel_or_pillar_size": None}


def machine_info(*, hostname: str | None = None) -> dict[str, Any]:
    """Structured machine block for the sidecar (never the submission JSON)."""
    info: dict[str, Any] = {
        "hostname": hostname or platform.node(),
        "gpu_name": None,
        "driver": None,
        "cuda": None,
        "torch": None,
    }
    try:
        import torch

        info["torch"] = str(torch.__version__)
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda"] = getattr(torch.version, "cuda", None)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        if out:
            parts = [p.strip() for p in out[0].split(",")]
            if parts and not info["gpu_name"]:
                info["gpu_name"] = parts[0] or None
            if len(parts) >= 2:
                info["driver"] = parts[1] or None
    except Exception:
        pass
    return info


def build_manifest(**fields: Any) -> dict[str, Any]:
    """Sidecar for eval. Official `meta` stays in the submission JSON only."""
    return {
        "schema": "cmpe249-perception-dump-manifest/v1",
        "timestamp_america_los_angeles": now_pacific(),
        **fields,
    }


def validate_manifest(manifest: Any, *, real: bool = False) -> list[str]:
    """Return a list of problems; empty means the sidecar has the required keys."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest is not an object"]
    missing = [k for k in REQUIRED_MANIFEST_KEYS if k not in manifest]
    if missing:
        errors.append(f"manifest missing keys: {missing}")

    machine = manifest.get("machine")
    if not isinstance(machine, dict):
        errors.append(
            "machine must be an object {hostname, gpu_name, driver, cuda, torch}"
        )
    else:
        for k in MACHINE_BLOCK_KEYS:
            if k not in machine:
                errors.append(f"machine missing key {k!r}")

    nrs = manifest.get("n_real_sweeps")
    if nrs is not None and not isinstance(nrs, dict):
        errors.append("n_real_sweeps must be a map of sample_token -> int")
    elif isinstance(nrs, dict):
        for tok, count in nrs.items():
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                errors.append(
                    f"n_real_sweeps[{tok!r}] must be a non-negative int, got {count!r}"
                )

    override = manifest.get("head_score_threshold_override")
    if override is not None:
        if (
            not isinstance(override, dict)
            or "original" not in override
            or "set_to" not in override
        ):
            errors.append(
                "head_score_threshold_override must be {original, set_to} or null"
            )

    if "attribute_rule" in manifest and manifest["attribute_rule"] not in (
        ATTRIBUTE_RULE,
        None,
    ):
        errors.append(
            f"attribute_rule must be {ATTRIBUTE_RULE!r} or null, "
            f"got {manifest['attribute_rule']!r}"
        )

    if real:
        for k in REQUIRED_REAL_NONNULL:
            if manifest.get(k) is None:
                errors.append(f"real dump manifest {k} must be non-null")
        if manifest.get("fake") or manifest.get("format_check_only"):
            errors.append("real dump must have fake and format_check_only false")
        if manifest.get("model") not in ("pillar", "voxel0075", "voxel01"):
            errors.append(
                "real dump model must be pillar, voxel0075, or voxel01, "
                f"got {manifest.get('model')!r}"
            )
        if manifest.get("precision") not in ("fp32", "fp16"):
            errors.append(
                f"real dump precision must be fp32 or fp16, got {manifest.get('precision')!r}"
            )
        if manifest.get("attribute_rule") != ATTRIBUTE_RULE:
            errors.append(f"real dump attribute_rule must be {ATTRIBUTE_RULE!r}")
        if isinstance(machine, dict) and not machine.get("hostname"):
            errors.append("real dump machine.hostname must be set")
        override = manifest.get("head_score_threshold_override")
        if override is None:
            errors.append(
                "real dump head_score_threshold_override must be "
                "{original, set_to} (not null) when a CenterPoint head exists"
            )
    return errors


def assert_valid_manifest(manifest: Any, *, real: bool = False) -> None:
    errors = validate_manifest(manifest, real=real)
    if errors:
        raise ValueError("invalid dump manifest:\n  " + "\n  ".join(errors))


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return path


def format_check_submission_from_stub(
    points: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a schema-valid but unevaluable dump from StubDetector + identity poses.

    The official `meta` block is exact (no extra keys). Fake-ness is recorded
    in the sidecar manifest and in the sample token name. DetectionEval will
    reject the token because it is not in any split; that is expected.
    """
    from .stub import StubDetector

    if points is None:
        sample = Path(__file__).resolve().parents[1] / "samples" / "sample_frame.npy"
        if sample.is_file():
            points = np.load(sample)
        else:
            points = np.zeros((8, 5), dtype=np.float32)
            points[:, 0] = np.arange(8, dtype=np.float32)

    pred = StubDetector().predict(points)
    token = FAKE_TOKEN_FORMAT_CHECK_TOKEN
    ident = SensorPose.identity()
    boxes = predict_boxes_to_nusc_annos(
        sample_token=token,
        boxes=pred["boxes"],
        scores=pred["scores"],
        labels=pred["labels"],
        label_names=pred["label_names"],
        lidar2ego=ident,
        ego2global=ident,
        score_thresh=DEFAULT_SCORE_THRESH,
    )
    submission = build_submission({token: boxes})
    assert_valid_submission(submission, required_tokens=[token])

    manifest = build_manifest(
        format_check_only=True,
        fake=True,
        note=(
            "FORMAT-ONLY sample. Token FAKE_TOKEN_FORMAT_CHECK_ONLY is not in any "
            "official nuScenes split. Boxes come from StubDetector with identity "
            "lidar-to-ego and ego-to-global poses. Official DetectionEval will "
            "reject this token; that is expected. Not a measured result. "
            "nuScenes-mini was not on disk and was not downloaded. "
            "No lidar sweeps were loaded; n_real_sweeps is 0. nsweeps records "
            "the configured MAX_SWEEPS (10), not a sweep actually applied."
        ),
        matrix_cell_id=None,
        detector="stub",
        model="stub",
        precision="fp32",
        config_path=None,
        checkpoint_path=None,
        checkpoint_sha256=None,
        openpcdet_commit=OPENPCDET_COMMIT,
        inference_git_commit=inference_git_commit(),
        dump_score_threshold=DEFAULT_SCORE_THRESH,
        head_score_threshold_override=None,
        nsweeps=MAX_SWEEPS,
        n_real_sweeps={token: 0},
        attribute_rule=ATTRIBUTE_RULE,
        max_boxes_per_sample=MAX_BOXES_PER_SAMPLE,
        dataset_version=None,
        eval_set=None,
        split=None,
        machine=machine_info(),
        POINT_CLOUD_RANGE=None,
        voxel_or_pillar_size=None,
        poses="identity",
        sample_tokens=[token],
    )
    assert_valid_manifest(manifest, real=False)
    return submission, manifest


def default_manifest_path(submission_path: str | Path) -> Path:
    p = Path(submission_path)
    return p.with_name(p.stem + ".manifest.json")
