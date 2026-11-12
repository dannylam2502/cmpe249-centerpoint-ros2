"""Enumerate LIDAR_TOP sample_data records without requiring a ROS import.

Prefers nuscenes-devkit when it is installed; otherwise reads sample_data.json
directly from the metadata folder.

nuScenes LIDAR_TOP is 20 Hz. Annotated 3D boxes exist only on 2 Hz keyframes
(`samples/LIDAR_TOP`, `is_key_frame=true`). `keyframes_only=True` (default)
returns those annotated frames for eval and marker alignment.
`keyframes_only=False` also includes `sweeps/LIDAR_TOP` (the full 20 Hz stream).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LidarFrame:
    path: Path
    # nuScenes timestamp, microseconds since the Unix epoch
    timestamp_us: int
    sample_data_token: str
    sample_token: str
    is_key_frame: bool


def list_lidar_top_frames(
    data_root: Path,
    version: str = "v1.0-mini",
    channel: str = "LIDAR_TOP",
    keyframes_only: bool = True,
) -> list[LidarFrame]:
    if not data_root.is_dir():
        raise FileNotFoundError(f"nuScenes data_root does not exist: {data_root}")

    try:
        frames = _from_devkit(data_root, version, channel, keyframes_only)
        if frames:
            return frames
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001 — fall back to JSON if the devkit misbehaves
        # The caller logs; we just try the JSON path next.
        _ = exc

    return _from_sample_data_json(data_root, version, channel, keyframes_only)


def _from_devkit(
    data_root: Path,
    version: str,
    channel: str,
    keyframes_only: bool,
) -> list[LidarFrame]:
    from nuscenes.nuscenes import NuScenes  # type: ignore

    nusc = NuScenes(version=version, dataroot=str(data_root), verbose=False)
    frames: list[LidarFrame] = []
    # Iterate samples so we stay in keyframe order when requested; also walk
    # sample_data when the caller wants every sweep.
    if keyframes_only:
        for sample in nusc.sample:
            if channel not in sample["data"]:
                continue
            rec = nusc.get("sample_data", sample["data"][channel])
            frames.append(_record_to_frame(data_root, rec))
    else:
        for rec in nusc.sample_data:
            if rec.get("channel") == channel or channel in rec.get("filename", ""):
                frames.append(_record_to_frame(data_root, rec))
    frames.sort(key=lambda f: f.timestamp_us)
    return frames


def _from_sample_data_json(
    data_root: Path,
    version: str,
    channel: str,
    keyframes_only: bool,
) -> list[LidarFrame]:
    meta = data_root / version / "sample_data.json"
    if not meta.is_file():
        raise FileNotFoundError(
            f"Could not find {meta} and nuscenes-devkit is not available. "
            "Pass the nuScenes root that contains '{version}/sample_data.json'."
        )
    records = json.loads(meta.read_text())
    frames: list[LidarFrame] = []
    for rec in records:
        filename = rec.get("filename") or ""
        if channel not in filename:
            continue
        if keyframes_only and not rec.get("is_key_frame", False):
            continue
        frames.append(_record_to_frame(data_root, rec))
    frames.sort(key=lambda f: f.timestamp_us)
    if not frames:
        raise FileNotFoundError(
            f"No {channel} frames found in {meta} "
            f"(keyframes_only={keyframes_only})."
        )
    return frames


def _record_to_frame(data_root: Path, rec: dict) -> LidarFrame:
    return LidarFrame(
        path=data_root / rec["filename"],
        timestamp_us=int(rec["timestamp"]),
        sample_data_token=str(rec.get("token", "")),
        sample_token=str(rec.get("sample_token", "")),
        is_key_frame=bool(rec.get("is_key_frame", False)),
    )
