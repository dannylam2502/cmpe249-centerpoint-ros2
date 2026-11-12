"""Validation for nuScenes submission JSON and ROS profiler logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from experiments.constants import (
    ATTRIBUTE_NAMES,
    CLASSES_WITHOUT_ATTRIBUTES,
    CYCLE_CLASSES,
    DETECTION_NAMES,
    HARNESS_META_KEY,
    MAX_BOXES_PER_SAMPLE,
    OFFICIAL_META_KEYS,
    VEHICLE_CLASSES,
)


class SchemaError(ValueError):
    """A submission or profiler log failed structural validation."""


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def is_dummy_submission(data: dict[str, Any]) -> bool:
    harness = data.get(HARNESS_META_KEY) or {}
    if isinstance(harness, dict) and (harness.get("dummy") or harness.get("label")):
        return True
    meta = data.get("meta") or {}
    return bool(isinstance(meta, dict) and meta.get("harness_dummy"))


def dummy_mode(data: dict[str, Any]) -> str | None:
    harness = data.get(HARNESS_META_KEY) or {}
    if isinstance(harness, dict):
        return harness.get("mode")
    return None


def validate_submission(data: Any, *, require_samples: bool = True) -> list[str]:
    """Return a list of error strings (empty means OK)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["submission must be a JSON object"]

    meta = data.get("meta")
    if not isinstance(meta, dict):
        errors.append("missing or invalid 'meta' object")
    else:
        for key in OFFICIAL_META_KEYS:
            if key not in meta:
                errors.append(f"meta missing required key '{key}'")
            elif not isinstance(meta[key], bool):
                errors.append(f"meta['{key}'] must be a boolean")

    results = data.get("results")
    if not isinstance(results, dict):
        errors.append("missing or invalid 'results' object (sample_token -> list of boxes)")
        return errors

    if require_samples and len(results) == 0:
        errors.append("results is empty (no sample tokens)")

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


def validate_submission_file(path: str | Path) -> list[str]:
    try:
        data = load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read submission JSON: {exc}"]
    return validate_submission(data)


def assert_valid_submission(data: Any) -> None:
    errors = validate_submission(data)
    if errors:
        raise SchemaError("invalid nuScenes submission:\n  - " + "\n  - ".join(errors))


def _validate_box(token: str, index: int, box: Any) -> list[str]:
    prefix = f"results[{token!r}][{index}]"
    errors: list[str] = []
    if not isinstance(box, dict):
        return [f"{prefix} must be an object"]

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
        elif not isinstance(box[key], typ):
            errors.append(f"{prefix}.{key} has the wrong type")

    if isinstance(box.get("sample_token"), str) and box["sample_token"] != token:
        errors.append(f"{prefix}.sample_token does not match the results key")

    errors.extend(_check_vec(prefix, "translation", box.get("translation"), 3, positive=False))
    errors.extend(_check_vec(prefix, "size", box.get("size"), 3, positive=True))
    errors.extend(_check_vec(prefix, "rotation", box.get("rotation"), 4, positive=False))
    errors.extend(_check_vec(prefix, "velocity", box.get("velocity"), 2, positive=False))

    name = box.get("detection_name")
    if isinstance(name, str) and name not in DETECTION_NAMES:
        errors.append(f"{prefix}.detection_name {name!r} is not one of the 10 official classes")

    score = box.get("detection_score")
    if isinstance(score, (int, float)) and not (0.0 <= float(score) <= 1.0):
        errors.append(f"{prefix}.detection_score must be in [0, 1]")

    attr = box.get("attribute_name")
    if isinstance(attr, str) and isinstance(name, str):
        allowed = _allowed_attributes(name)
        if attr not in allowed:
            errors.append(
                f"{prefix}.attribute_name {attr!r} is not valid for class {name!r}; "
                f"allowed: {sorted(allowed)}"
            )
    return errors


def _allowed_attributes(name: str) -> set[str]:
    # Empty string is accepted by DetectionBox but penalizes mAAE for classes
    # that have attributes. We allow it and warn at a higher level.
    allowed = {""}
    if name in CLASSES_WITHOUT_ATTRIBUTES:
        return {""}
    if name in VEHICLE_CLASSES:
        allowed.update({"vehicle.moving", "vehicle.parked", "vehicle.stopped"})
    elif name in CYCLE_CLASSES:
        allowed.update({"cycle.with_rider", "cycle.without_rider"})
    elif name == "pedestrian":
        allowed.update(
            {
                "pedestrian.moving",
                "pedestrian.sitting_lying_down",
                "pedestrian.standing",
            }
        )
    else:
        allowed.update(ATTRIBUTE_NAMES)
    return allowed


def _check_vec(
    prefix: str, field: str, value: Any, length: int, *, positive: bool
) -> list[str]:
    if not isinstance(value, list):
        return []
    errors: list[str] = []
    if len(value) != length:
        errors.append(f"{prefix}.{field} must have length {length}")
        return errors
    for i, item in enumerate(value):
        if not isinstance(item, (int, float)):
            errors.append(f"{prefix}.{field}[{i}] must be numeric")
        elif positive and float(item) <= 0:
            errors.append(f"{prefix}.{field}[{i}] must be > 0")
    return errors


# --- ROS profiler log -------------------------------------------------------

REQUIRED_SUMMARY_FIELDS = (
    "n_frames",
    "e2e_mean_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "inference_mean_ms",
    "inference_p50_ms",
    "inference_p95_ms",
    "cpu_percent_mean",
    "gpu_util_percent_mean",
    "gpu_mem_mib_peak",
    "host_ram_mib_peak",
)

REQUIRED_FRAME_FIELDS = (
    "e2e_latency_ms",
    "inference_latency_ms",
)


def validate_profiler_log(data: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["profiler log must be a JSON object"]

    if "schema_version" not in data:
        errors.append("missing schema_version")

    machine = data.get("machine")
    if not isinstance(machine, dict):
        errors.append("missing machine object")
    else:
        for key in ("hostname", "gpu_name"):
            if not machine.get(key):
                errors.append(f"machine.{key} is missing")

    config = data.get("config")
    if not isinstance(config, dict):
        errors.append("missing config object")
    else:
        for key in ("model", "precision"):
            if not config.get(key):
                errors.append(f"config.{key} is missing")

    frames = data.get("frames")
    if not isinstance(frames, list) or len(frames) == 0:
        errors.append("frames must be a non-empty list")
    else:
        for i, frame in enumerate(frames):
            if not isinstance(frame, dict):
                errors.append(f"frames[{i}] must be an object")
                continue
            for key in REQUIRED_FRAME_FIELDS:
                if key not in frame or not isinstance(frame[key], (int, float)):
                    errors.append(f"frames[{i}].{key} must be numeric")

    summary = data.get("summary")
    if not isinstance(summary, dict):
        errors.append("missing summary object")
    else:
        for key in REQUIRED_SUMMARY_FIELDS:
            if key not in summary:
                errors.append(f"summary.{key} is missing")
    return errors


def validate_profiler_file(path: str | Path) -> list[str]:
    try:
        data = load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read profiler JSON: {exc}"]
    return validate_profiler_log(data)


def format_errors(errors: Iterable[str]) -> str:
    return "\n".join(f"  - {e}" for e in errors)


# --- DRAFT profiler run schema (see LOGGING_SCHEMA.md, for Horse review) -----

DRAFT_SCHEMA_VERSION = "1.0-draft"
DRAFT_MODELS = {"pillar", "voxel0075", "voxel01"}
DRAFT_PRECISIONS = {"fp32", "fp16"}
FRAME_TIME_FIELDS = (
    "t_receive_ns",
    "t_preprocess_start_ns",
    "t_preprocess_end_ns",
    "t_inference_start_ns",
    "t_inference_end_ns",
    "t_postprocess_start_ns",
    "t_postprocess_end_ns",
    "t_publish_ns",
)
RESOURCE_NULLABLE = (
    "cpu_percent",
    "gpu_util_percent",
    "gpu_mem_mb",
    "host_ram_mb",
)


def validate_profiler_run(
    data: Any, *, allow_empty: bool = False
) -> list[str]:
    """Validate a bundled run document against the Horse-review draft schema.

    Set allow_empty=True for the checked-in placeholder template (no frames).
    A completed run must have at least one non-warmup frame unless allow_empty.
    """
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["profiler run must be a JSON object"]
    if data.get("schema_version") != DRAFT_SCHEMA_VERSION:
        errors.append(
            f"schema_version must be {DRAFT_SCHEMA_VERSION!r} until the draft is frozen"
        )
    if data.get("record_type") != "run":
        errors.append("record_type must be 'run'")
    if not data.get("run_id"):
        errors.append("run_id is missing")
    if data.get("model") not in DRAFT_MODELS:
        errors.append(f"model must be one of {sorted(DRAFT_MODELS)}")
    if data.get("precision") not in DRAFT_PRECISIONS:
        errors.append(f"precision must be one of {sorted(DRAFT_PRECISIONS)}")
    if data.get("batch_size") != 1:
        errors.append("batch_size must be 1")
    if "warmup_frames_excluded" not in data or not isinstance(
        data.get("warmup_frames_excluded"), int
    ):
        errors.append("warmup_frames_excluded must be an integer")
    machine = data.get("machine")
    if not isinstance(machine, dict):
        errors.append("missing machine object")
    else:
        for key in ("id", "hostname", "gpu_name"):
            if key not in machine:
                errors.append(f"machine.{key} is missing")
    for key in ("git_commit", "checkpoint_sha256", "ros_rate_hz"):
        if key not in data:
            errors.append(f"{key} is missing (null is allowed, the key is not)")

    frames = data.get("frames")
    if not isinstance(frames, list):
        errors.append("frames must be a list")
        frames = []
    elif not frames and not allow_empty:
        errors.append("frames is empty (set allow_empty for templates)")
    for i, frame in enumerate(frames):
        errors.extend(_validate_frame_record(i, frame))

    samples = data.get("resource_samples")
    if not isinstance(samples, list):
        errors.append("resource_samples must be a list")
        samples = []
    for i, sample in enumerate(samples):
        errors.extend(_validate_resource_record(i, sample))
    return errors


def _validate_frame_record(index: int, frame: Any) -> list[str]:
    prefix = f"frames[{index}]"
    if not isinstance(frame, dict):
        return [f"{prefix} must be an object"]
    errors: list[str] = []
    if frame.get("record_type") != "frame":
        errors.append(f"{prefix}.record_type must be 'frame'")
    if not isinstance(frame.get("frame_index"), int):
        errors.append(f"{prefix}.frame_index must be an integer")
    if not isinstance(frame.get("warmup"), bool):
        errors.append(f"{prefix}.warmup must be a boolean")
    for key in FRAME_TIME_FIELDS:
        if not isinstance(frame.get(key), int):
            errors.append(f"{prefix}.{key} must be an integer nanosecond stamp")
    for key in ("e2e_ms", "inference_ms"):
        if not isinstance(frame.get(key), (int, float)):
            errors.append(f"{prefix}.{key} must be numeric")
    times = [frame.get(k) for k in FRAME_TIME_FIELDS]
    if all(isinstance(t, int) for t in times):
        for a, b, na, nb in zip(
            times, times[1:], FRAME_TIME_FIELDS, FRAME_TIME_FIELDS[1:]
        ):
            if b < a:
                errors.append(f"{prefix}: {nb} < {na} (timestamps must be non-decreasing)")
        recv, pub = frame.get("t_receive_ns"), frame.get("t_publish_ns")
        e2e = frame.get("e2e_ms")
        if isinstance(e2e, (int, float)) and isinstance(recv, int) and isinstance(pub, int):
            expected = (pub - recv) / 1e6
            if abs(expected - float(e2e)) > 0.01:
                errors.append(
                    f"{prefix}.e2e_ms={e2e} does not match (t_publish_ns - t_receive_ns)/1e6={expected}"
                )
    return errors


def _validate_resource_record(index: int, sample: Any) -> list[str]:
    prefix = f"resource_samples[{index}]"
    if not isinstance(sample, dict):
        return [f"{prefix} must be an object"]
    errors: list[str] = []
    if sample.get("record_type") != "resource":
        errors.append(f"{prefix}.record_type must be 'resource'")
    if not sample.get("t_wall"):
        errors.append(f"{prefix}.t_wall is missing")
    if not isinstance(sample.get("t_mono_ns"), int):
        errors.append(f"{prefix}.t_mono_ns must be an integer")
    if not sample.get("tool"):
        errors.append(f"{prefix}.tool is missing (e.g. pynvml, nvidia-smi, psutil)")
    for key in RESOURCE_NULLABLE:
        val = sample.get(key)
        if val is not None and not isinstance(val, (int, float)):
            errors.append(f"{prefix}.{key} must be numeric or null")
    return errors
