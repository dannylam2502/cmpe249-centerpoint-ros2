"""Enumerate LIDAR_TOP sample_data records and the prev-chain needed to stack sweeps.

Prefers nuscenes-devkit when it is installed; otherwise reads the metadata
JSON files directly. Always indexes every LIDAR_TOP sample_data record so
a keyframe can walk its `prev` chain into `sweeps/LIDAR_TOP`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nuscenes_publisher.pointcloud import load_nuscenes_bin
from nuscenes_publisher.sweeps import aggregate_sweeps, pad_prior_sweeps
from nuscenes_publisher.transforms import lidar_to_lidar_transform


@dataclass(frozen=True)
class PoseRecord:
    translation: tuple[float, float, float]
    rotation: tuple[float, float, float, float]  # (w, x, y, z)


@dataclass(frozen=True)
class LidarFrame:
    path: Path
    # nuScenes timestamp, microseconds since the Unix epoch
    timestamp_us: int
    sample_data_token: str
    sample_token: str
    is_key_frame: bool
    prev_token: str = ""
    calibrated_sensor_token: str = ""
    ego_pose_token: str = ""


def list_lidar_top_frames(
    data_root: Path,
    version: str = "v1.0-mini",
    channel: str = "LIDAR_TOP",
    keyframes_only: bool = True,
) -> list[LidarFrame]:
    catalog = NuScenesCatalog(data_root, version=version, channel=channel)
    return catalog.list_frames(keyframes_only=keyframes_only)


class NuScenesCatalog:
    """Full LIDAR_TOP index plus calibrated_sensor and ego_pose lookups."""

    def __init__(
        self,
        data_root: Path | str,
        version: str = "v1.0-mini",
        channel: str = "LIDAR_TOP",
    ) -> None:
        self.data_root = Path(data_root)
        self.version = version
        self.channel = channel
        self.frames_by_token: dict[str, LidarFrame] = {}
        self.calibrated_sensors: dict[str, PoseRecord] = {}
        self.ego_poses: dict[str, PoseRecord] = {}
        if not self.data_root.is_dir():
            raise FileNotFoundError(f"nuScenes data_root does not exist: {self.data_root}")
        loaded = False
        try:
            self._load_devkit()
            loaded = bool(self.frames_by_token)
        except ImportError:
            loaded = False
        except Exception:
            loaded = False
        if not loaded:
            self._load_json()

    def list_frames(self, keyframes_only: bool = True) -> list[LidarFrame]:
        frames = list(self.frames_by_token.values())
        if keyframes_only:
            frames = [f for f in frames if f.is_key_frame]
        frames.sort(key=lambda f: f.timestamp_us)
        if not frames:
            raise FileNotFoundError(
                f"No {self.channel} frames found in {self.data_root}/{self.version} "
                f"(keyframes_only={keyframes_only})."
            )
        return frames

    def walk_prev(self, token: str, max_priors: int) -> list[LidarFrame]:
        """Return up to ``max_priors`` previous LIDAR_TOP frames, nearest first."""
        if max_priors <= 0:
            return []
        current = self.frames_by_token.get(token)
        if current is None:
            return []
        out: list[LidarFrame] = []
        seen = {token}
        prev = current.prev_token
        while prev and len(out) < max_priors:
            if prev in seen:
                break
            seen.add(prev)
            rec = self.frames_by_token.get(prev)
            if rec is None or not rec.path.is_file():
                break
            out.append(rec)
            prev = rec.prev_token
        return out

    def transform_to_ref(self, ref: LidarFrame, sweep: LidarFrame) -> np.ndarray:
        if sweep.sample_data_token == ref.sample_data_token:
            return np.eye(4, dtype=np.float64)
        ref_cs = self.calibrated_sensors.get(ref.calibrated_sensor_token)
        ref_pose = self.ego_poses.get(ref.ego_pose_token)
        sw_cs = self.calibrated_sensors.get(sweep.calibrated_sensor_token)
        sw_pose = self.ego_poses.get(sweep.ego_pose_token)
        if ref_cs is None or ref_pose is None or sw_cs is None or sw_pose is None:
            raise KeyError(
                "Missing calibrated_sensor or ego_pose for sweep "
                f"{sweep.sample_data_token} -> {ref.sample_data_token}"
            )
        return lidar_to_lidar_transform(
            ref_cs.translation,
            ref_cs.rotation,
            ref_pose.translation,
            ref_pose.rotation,
            sw_cs.translation,
            sw_cs.rotation,
            sw_pose.translation,
            sw_pose.rotation,
        )

    def stacked_points(
        self,
        frame: LidarFrame,
        nsweeps: int,
        ego_radius: float = 1.0,
    ) -> tuple[np.ndarray, int]:
        """Return ((N, 5) xyz i time_lag in the current frame, n_real_sweeps).

        ``n_real_sweeps`` is the number of real previous frames used, not
        including the current frame and not including OpenPCDet-style pads.
        """
        if nsweeps < 1:
            raise ValueError(f"nsweeps must be >= 1, got {nsweeps}")
        current = load_nuscenes_bin(str(frame.path))
        if nsweeps == 1:
            lag = np.zeros((current.shape[0], 1), dtype=np.float32)
            return np.concatenate([current, lag], axis=1), 0
        priors = self.walk_prev(frame.sample_data_token, nsweeps - 1)
        padded, n_real = pad_prior_sweeps(priors, keyframe_pad=frame, max_sweeps=nsweeps)
        sweeps: list[dict[str, Any]] = []
        ref_t = frame.timestamp_us * 1e-6
        for rec in padded:
            pts = load_nuscenes_bin(str(rec.path))
            tm = self.transform_to_ref(frame, rec)
            sweeps.append(
                {
                    "points": pts,
                    "transform_matrix": tm,
                    "time_lag": ref_t - rec.timestamp_us * 1e-6,
                }
            )
        stacked = aggregate_sweeps(
            current, sweeps, max_sweeps=nsweeps, ego_radius=ego_radius
        )
        return stacked, n_real

    def _add_frame(self, rec: dict) -> None:
        token = str(rec.get("token", ""))
        if not token:
            return
        self.frames_by_token[token] = _record_to_frame(self.data_root, rec)

    def _add_pose(self, dest: dict[str, PoseRecord], rec: dict) -> None:
        token = str(rec.get("token", ""))
        if not token:
            return
        trans = rec.get("translation") or [0.0, 0.0, 0.0]
        rot = rec.get("rotation") or [1.0, 0.0, 0.0, 0.0]
        dest[token] = PoseRecord(
            translation=(float(trans[0]), float(trans[1]), float(trans[2])),
            rotation=(float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])),
        )

    def _load_devkit(self) -> None:
        from nuscenes.nuscenes import NuScenes  # type: ignore

        nusc = NuScenes(version=self.version, dataroot=str(self.data_root), verbose=False)
        for rec in nusc.sample_data:
            filename = rec.get("filename") or ""
            channel = rec.get("channel") or ""
            if self.channel not in filename and channel != self.channel:
                continue
            self._add_frame(rec)
        for rec in nusc.calibrated_sensor:
            self._add_pose(self.calibrated_sensors, rec)
        for rec in nusc.ego_pose:
            self._add_pose(self.ego_poses, rec)

    def _load_json(self) -> None:
        meta_dir = self.data_root / self.version
        sd_path = meta_dir / "sample_data.json"
        if not sd_path.is_file():
            raise FileNotFoundError(
                f"Could not find {sd_path} and nuscenes-devkit is not available. "
                "Pass the nuScenes root that contains "
                f"'{self.version}/sample_data.json'."
            )
        for rec in json.loads(sd_path.read_text()):
            filename = rec.get("filename") or ""
            if self.channel not in filename:
                continue
            self._add_frame(rec)
        cs_path = meta_dir / "calibrated_sensor.json"
        if cs_path.is_file():
            for rec in json.loads(cs_path.read_text()):
                self._add_pose(self.calibrated_sensors, rec)
        ep_path = meta_dir / "ego_pose.json"
        if ep_path.is_file():
            for rec in json.loads(ep_path.read_text()):
                self._add_pose(self.ego_poses, rec)


def _record_to_frame(data_root: Path, rec: dict) -> LidarFrame:
    return LidarFrame(
        path=data_root / rec["filename"],
        timestamp_us=int(rec["timestamp"]),
        sample_data_token=str(rec.get("token", "")),
        sample_token=str(rec.get("sample_token", "")),
        is_key_frame=bool(rec.get("is_key_frame", False)),
        prev_token=str(rec.get("prev") or ""),
        calibrated_sensor_token=str(rec.get("calibrated_sensor_token") or ""),
        ego_pose_token=str(rec.get("ego_pose_token") or ""),
    )
