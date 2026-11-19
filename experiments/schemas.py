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


ALLOWED_SUBMISSION_TOP_KEYS = frozenset({"meta", "results"})

# Perception sidecar flags that mean "do not run DetectionEval".
UNSCORABLE_MANIFEST_FLAGS = ("fake", "format_check_only", "format_check")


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

    extra_top = sorted(set(data) - ALLOWED_SUBMISSION_TOP_KEYS)
    if extra_top:
        errors.append(
            "submission has extra top-level keys "
            + str(extra_top)
            + "; only 'meta' and 'results' are allowed. "
            "Fake/test flags belong in the sidecar manifest, not the submission JSON."
        )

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


# --- ROS profiler log (v1, agreed with Horse, pending freeze) -------------

SCHEMA_VERSION = "1.0"
DEPRECATED_FIELD_FRAGMENTS = (
    "gpu_mem_mb",
    "host_ram_mb",
    "gpu_mem_total_mb",
    "host_ram_total_mb",
    "host_ram_mib_peak",  # ambiguous; use process/system names
    "cpu_percent",  # ambiguous; use cpu_process_percent / cpu_system_percent
)

REQUIRED_SUMMARY_FIELDS = (
    "n_frames",
    "dropped_frames",
    "e2e_mean_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "inference_mean_ms",
    "inference_p50_ms",
    "inference_p95_ms",
    "cpu_process_percent_mean",
    "cpu_system_percent_mean",
    "gpu_util_percent_mean",
    "gpu_mem_baseline_mib",
    "gpu_mem_mib_peak",
    "gpu_mem_mib_peak_minus_baseline",
    "host_ram_process_mib_peak",
    "host_ram_system_used_mib_peak",
)

ALLOWED_MODELS = {"pillar", "voxel0075", "voxel01"}
# Backward-compatible alias.
DRAFT_MODELS = ALLOWED_MODELS
ROS_MODEL_PARAMS = {"pillar", "voxel"}
RESOURCE_TOOL_NONE = "none"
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
    "cpu_process_percent",
    "cpu_system_percent",
    "gpu_util_percent",
    "gpu_mem_mib",
    "host_ram_process_mib",
    "host_ram_system_used_mib",
    "gpu_temp_c",
    "gpu_clock_mhz",
)
RESOURCE_REQUIRED_KEYS = (
    "cpu_process_percent",
    "cpu_system_percent",
    "gpu_util_percent",
    "gpu_mem_mib",
    "host_ram_process_mib",
    "host_ram_system_used_mib",
)


def _deprecated_fields(obj: Any, prefix: str = "") -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return errors
    for key, val in obj.items():
        path = f"{prefix}.{key}" if prefix else key
        # Exact old names, and _mb memory suffixes.
        if key in {
            "gpu_mem_mb",
            "host_ram_mb",
            "gpu_mem_total_mb",
            "host_ram_total_mb",
            "gpu_mem_mb_peak",
            "host_ram_mb_peak",
            "cpu_percent",
            "cpu_percent_mean",
        } or key.endswith("_mb") or key.endswith("_mb_peak"):
            errors.append(
                f"{path} uses a retired name; memory is *_mib and CPU is "
                "cpu_process_percent / cpu_system_percent (see LOGGING_SCHEMA.md v1)"
            )
        if isinstance(val, dict):
            errors.extend(_deprecated_fields(val, path))
        elif isinstance(val, list):
            for i, item in enumerate(val):
                if isinstance(item, dict):
                    errors.extend(_deprecated_fields(item, f"{path}[{i}]"))
    return errors


def validate_profiler_log(data: Any, *, allow_empty: bool = False) -> list[str]:
    """Compatibility wrapper; the v1 contract is validate_profiler_run."""
    return validate_profiler_run(data, allow_empty=allow_empty)


def validate_profiler_file(path: str | Path) -> list[str]:
    try:
        data = load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read profiler JSON: {exc}"]
    return validate_profiler_run(data)


def format_errors(errors: Iterable[str]) -> str:
    return "\n".join(f"  - {e}" for e in errors)


def validate_run_model(model: Any, ros_model_param: Any = None) -> list[str]:
    """Run metadata model must be a specific variant, not the bare ROS param 'voxel'."""
    errors: list[str] = []
    if model == "voxel":
        errors.append(
            "model must not be the bare ROS param 'voxel'; "
            "run metadata model must be a specific variant "
            "'voxel0075' or 'voxel01' (filled from launch eval_model). "
            "The ROS launch param may be recorded separately as ros_model_param='voxel'."
        )
        return errors
    if model not in ALLOWED_MODELS:
        errors.append(
            f"model must be one of {sorted(ALLOWED_MODELS)}, not {model!r}. "
            "The ROS param is pillar|voxel; run metadata must use the specific variant."
        )
        return errors
    if ros_model_param is None:
        return errors
    if ros_model_param not in ROS_MODEL_PARAMS:
        errors.append("ros_model_param must be 'pillar' or 'voxel' when present")
        return errors
    if model == "pillar" and ros_model_param != "pillar":
        errors.append(
            f"ros_model_param={ros_model_param!r} is inconsistent with model='pillar'"
        )
    if model in {"voxel0075", "voxel01"} and ros_model_param != "voxel":
        errors.append(
            f"ros_model_param={ros_model_param!r} is inconsistent with model={model!r}; "
            "expected ros_model_param='voxel'"
        )
    return errors


def token_map_run_id_matches(token_map_run_id: Any, frame_run_id: Any) -> bool:
    """True if the token-map run_id equals the frame run_id or is a prefix at an '_' boundary.

    With model:=both, detectors log to {launch_run_id}_pillar and {launch_run_id}_voxel
    and share one token map whose run_id is the launch run_id.
    """
    if not isinstance(token_map_run_id, str) or not isinstance(frame_run_id, str):
        return False
    if not token_map_run_id or not frame_run_id:
        return False
    if token_map_run_id == frame_run_id:
        return True
    return frame_run_id.startswith(token_map_run_id + "_")


def token_map_joins_frame(token_record: Any, frame: Any) -> bool:
    """True when the token-map line belongs to this frame.

    run_id may equal the frame run_id or be a prefix of it at an '_' boundary.
    The join itself is exact (header_stamp_sec, header_stamp_nsec). Missing stamps
    never match.
    """
    if not isinstance(token_record, dict) or not isinstance(frame, dict):
        return False
    if not token_map_run_id_matches(token_record.get("run_id"), frame.get("run_id")):
        return False
    sec = token_record.get("header_stamp_sec")
    nsec = token_record.get("header_stamp_nsec")
    if not isinstance(sec, int) or not isinstance(nsec, int):
        return False
    return sec == frame.get("header_stamp_sec") and nsec == frame.get("header_stamp_nsec")


def validate_profiler_run(
    data: Any, *, allow_empty: bool = False
) -> list[str]:
    """Validate a bundled run document against the v1 agreed schema.

    Set allow_empty=True for the checked-in placeholder template (no frames).
    A completed run must have at least one non-warmup frame unless allow_empty.
    """
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["profiler run must be a JSON object"]
    errors.extend(_deprecated_fields(data))
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version must be {SCHEMA_VERSION!r} (v1, agreed with Horse, pending freeze)"
        )
    if data.get("record_type") != "run":
        errors.append("record_type must be 'run'")
    if not data.get("run_id"):
        errors.append("run_id is missing")
    errors.extend(validate_run_model(data.get("model"), data.get("ros_model_param")))
    if data.get("precision") not in DRAFT_PRECISIONS:
        errors.append(f"precision must be one of {sorted(DRAFT_PRECISIONS)}")
    if data.get("batch_size") != 1:
        errors.append("batch_size must be 1")
    if "warmup_frames_excluded" not in data or not isinstance(
        data.get("warmup_frames_excluded"), int
    ):
        errors.append("warmup_frames_excluded must be an integer")
    for key in ("dropped_frames", "gpu_mem_baseline_mib"):
        if key not in data:
            errors.append(f"{key} is missing (null is allowed, the key is not)")
        elif data[key] is not None and not isinstance(data[key], (int, float)):
            errors.append(f"{key} must be numeric or null")
    machine = data.get("machine")
    if not isinstance(machine, dict):
        errors.append("missing machine object")
    else:
        for key in ("id", "hostname", "gpu_name"):
            if key not in machine:
                errors.append(f"machine.{key} is missing")
        if "gpu_mem_total_mib" not in machine and "gpu_mem_total_mb" not in machine:
            # baseline templates include the _mib key (value may be null)
            pass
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
    if "dropped_frames" in frame:
        errors.append(
            f"{prefix}.dropped_frames is not allowed on a frame record; "
            "dropped_frames is cumulative and belongs only on the run and summary records. "
            "Use per-frame input_seq to audit gaps."
        )
    for key in FRAME_TIME_FIELDS:
        if not isinstance(frame.get(key), int):
            errors.append(f"{prefix}.{key} must be an integer steady-clock nanosecond stamp")
    for key in ("e2e_ms", "inference_ms"):
        if not isinstance(frame.get(key), (int, float)):
            errors.append(f"{prefix}.{key} must be numeric")
    for key in ("sensor_to_publish_ms", "input_seq", "header_stamp_sec", "header_stamp_nsec"):
        val = frame.get(key, None)
        if val is not None and not isinstance(val, (int, float)):
            errors.append(f"{prefix}.{key} must be numeric or null")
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
        errors.append(f"{prefix}.t_mono_ns must be an integer steady-clock stamp")
    tool = sample.get("tool")
    if tool is None or tool == "":
        errors.append(f"{prefix}.tool is missing (e.g. 'pynvml,psutil', or 'none')")
    for key in RESOURCE_REQUIRED_KEYS:
        if key not in sample:
            errors.append(f"{prefix}.{key} is missing (null is allowed, the key is not)")
    for key in RESOURCE_NULLABLE:
        val = sample.get(key)
        if val is not None and not isinstance(val, (int, float)):
            errors.append(f"{prefix}.{key} must be numeric or null")
    if tool == RESOURCE_TOOL_NONE:
        nonzero = [
            key for key in RESOURCE_NULLABLE
            if sample.get(key) is not None
        ]
        if nonzero:
            errors.append(
                f"{prefix}.tool is 'none' (neither psutil nor pynvml/nvidia-smi was available), "
                f"so every resource metric must be null; non-null: {nonzero}"
            )
    return errors


def validate_token_map_record(data: Any) -> list[str]:
    """Validate one line of <run_id>_tokens.jsonl."""
    if not isinstance(data, dict):
        return ["token map record must be a JSON object"]
    errors: list[str] = []
    if data.get("record_type") != "token_map":
        errors.append("record_type must be 'token_map'")
    if not data.get("run_id"):
        errors.append("run_id is missing")
    for key in ("header_stamp_sec", "header_stamp_nsec"):
        if key not in data:
            errors.append(f"{key} is missing (null is allowed on templates, the key is not)")
        elif data[key] is not None and not isinstance(data[key], int):
            errors.append(f"{key} must be an integer or null")
    if "sample_token" not in data:
        errors.append("sample_token is missing (null is allowed, the key is not)")
    elif data["sample_token"] is not None and not isinstance(data["sample_token"], str):
        errors.append("sample_token must be a string or null")
    return errors


def dump_manifest_path(result_path: str | Path) -> Path:
    """Sidecar path: foo.json -> foo.manifest.json."""
    path = Path(result_path)
    return path.with_suffix(".manifest.json")


def load_dump_manifest(result_path: str | Path, explicit: str | Path | None = None) -> dict[str, Any] | None:
    """Load the perception sidecar manifest if it exists. Returns None if absent."""
    candidate = Path(explicit) if explicit else dump_manifest_path(result_path)
    if not candidate.is_file():
        return None
    data = load_json(candidate)
    if not isinstance(data, dict):
        raise SchemaError(f"dump manifest is not a JSON object: {candidate}")
    return data


def unscorable_manifest_reason(manifest: dict[str, Any] | None) -> str | None:
    """Return a refusal reason if the sidecar is marked fake or format-check."""
    if not isinstance(manifest, dict):
        return None
    hit = [key for key in UNSCORABLE_MANIFEST_FLAGS if manifest.get(key) is True]
    if not hit:
        return None
    flags = ", ".join(hit)
    return (
        "refusing to score: dump manifest is marked "
        f"{flags}. Format-check / fake submissions are not results; "
        "DetectionEval will not be run and metrics are null."
    )


def validate_token_map_file(path: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load and validate every line of a <run_id>_tokens.jsonl file."""
    errors: list[str] = []
    records: list[dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError as exc:
        return [], [f"cannot read token map: {exc}"]
    for lineno, line in enumerate(lines, 1):
        text = line.strip()
        if not text:
            continue
        try:
            rec = json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(f"token map line {lineno}: invalid JSON: {exc}")
            continue
        rec_errors = validate_token_map_record(rec)
        if rec_errors:
            errors.extend(f"token map line {lineno}: {e}" for e in rec_errors)
        if isinstance(rec, dict):
            records.append(rec)
    return records, errors


def token_map_join_counts(
    frames: Iterable[Any], tokens: Iterable[Any]
) -> tuple[int, list[int]]:
    """Return (n_joined, unmatched frame indices). Join is exact stamp + run_id rule."""
    token_list = list(tokens)
    unmatched: list[int] = []
    joined = 0
    for i, frame in enumerate(frames):
        if any(token_map_joins_frame(token, frame) for token in token_list):
            joined += 1
        else:
            unmatched.append(i)
    return joined, unmatched


def validate_profiler_jsonl_file(path: str | Path) -> list[str]:
    """Validate a v1 JSONL stream (run + frames + resources, optional summary)."""
    errors: list[str] = []
    records: list[dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError as exc:
        return [f"cannot read profiler JSONL: {exc}"]
    for lineno, line in enumerate(lines, 1):
        text = line.strip()
        if not text:
            continue
        try:
            rec = json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(f"line {lineno}: invalid JSON: {exc}")
            continue
        if not isinstance(rec, dict):
            errors.append(f"line {lineno}: record must be a JSON object")
            continue
        kind = rec.get("record_type")
        if kind not in {"run", "frame", "resource", "summary"}:
            errors.append(f"line {lineno}: unknown record_type {kind!r}")
        records.append(rec)

    runs = [r for r in records if r.get("record_type") == "run"]
    frames = [r for r in records if r.get("record_type") == "frame"]
    resources = [r for r in records if r.get("record_type") == "resource"]
    if len(runs) != 1:
        errors.append(f"JSONL must contain exactly one run record, found {len(runs)}")
        return errors
    bundled = dict(runs[0])
    bundled["frames"] = frames
    bundled["resource_samples"] = resources
    errors.extend(validate_profiler_run(bundled, allow_empty=False))
    return errors


def validate_run_log_bundle(
    json_path: str | Path,
    *,
    jsonl_path: str | Path | None = None,
    tokens_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the v1 validator on a bundled JSON, optional JSONL, and optional token map."""
    json_errors = validate_profiler_file(json_path)
    result: dict[str, Any] = {
        "json_path": str(json_path),
        "json_errors": json_errors,
        "json_status": "PASS" if not json_errors else "FAIL",
        "jsonl_path": None,
        "jsonl_errors": [],
        "jsonl_status": None,
        "tokens_path": None,
        "token_errors": [],
        "token_status": None,
        "frames_total": None,
        "frames_joined": None,
        "frames_unmatched": [],
        "status": "PASS" if not json_errors else "FAIL",
    }
    if jsonl_path is not None:
        jsonl_errors = validate_profiler_jsonl_file(jsonl_path)
        result["jsonl_path"] = str(jsonl_path)
        result["jsonl_errors"] = jsonl_errors
        result["jsonl_status"] = "PASS" if not jsonl_errors else "FAIL"
        if jsonl_errors:
            result["status"] = "FAIL"
    if tokens_path is not None:
        tokens, token_errors = validate_token_map_file(tokens_path)
        result["tokens_path"] = str(tokens_path)
        result["token_errors"] = token_errors
        result["n_token_lines"] = len(tokens)
        frames: list[Any] = []
        try:
            bundled = load_json(json_path)
            if isinstance(bundled, dict) and isinstance(bundled.get("frames"), list):
                frames = bundled["frames"]
        except (OSError, json.JSONDecodeError):
            frames = []
        joined, unmatched = token_map_join_counts(frames, tokens)
        result["frames_total"] = len(frames)
        result["frames_joined"] = joined
        result["frames_unmatched"] = unmatched
        join_fail = bool(token_errors) or (frames and joined != len(frames))
        result["token_status"] = "FAIL" if join_fail else "PASS"
        if join_fail:
            result["status"] = "FAIL"
            if frames and joined != len(frames):
                result["token_errors"] = list(token_errors) + [
                    f"{len(unmatched)} of {len(frames)} frames did not join the token map"
                ]
    return result
