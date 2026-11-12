"""Enumerate LIDAR_TOP sample_data records and the prev-chain needed to stack sweeps.

Prefers nuscenes-devkit when it is installed; otherwise reads the metadata
JSON files directly. Always indexes every LIDAR_TOP sample_data record so
a keyframe can walk its `prev` chain into `sweeps/LIDAR_TOP`.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, Thread
from typing import Any, Sequence

import numpy as np

from nuscenes_publisher.pointcloud import load_nuscenes_bin
from nuscenes_publisher.sweeps import aggregate_sweeps, pad_prior_sweeps
from nuscenes_publisher.transforms import lidar_to_lidar_transform



class SweepBinCache:
    """Process-local LRU of loaded LIDAR_TOP (N, 4) arrays.

    Adjacent 2 Hz keyframes typically do not share sweep files, but a
    20 Hz sliding window shares 9/10, and OpenPCDet padding reuses the
    same prior (or the keyframe) several times in one stack. The cache
    avoids those repeated ``fromfile`` calls.
    """

    def __init__(self, maxsize: int = 48) -> None:
        self.maxsize = int(maxsize)
        self._d: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = Lock()

    def get(self, path: str | Path) -> np.ndarray:
        key = os.fspath(path)
        with self._lock:
            hit = self._d.get(key)
            if hit is not None:
                self._d.move_to_end(key)
                return hit
        pts = load_nuscenes_bin(key)
        with self._lock:
            self._d[key] = pts
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)
        return pts

    def warmup(self, paths: Sequence[str | Path]) -> None:
        for path in paths:
            self.get(path)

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
        self._bin_cache = SweepBinCache(maxsize=48)
        self._prefetch_lock = Lock()
        self._prefetch_thread: Thread | None = None
        self._prefetch_paths: list[str] | None = None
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
        current = self._bin_cache.get(frame.path)
        if nsweeps == 1:
            lag = np.zeros((current.shape[0], 1), dtype=np.float32)
            return np.concatenate([current, lag], axis=1), 0
        priors = self.walk_prev(frame.sample_data_token, nsweeps - 1)
        padded, n_real = pad_prior_sweeps(priors, keyframe_pad=frame, max_sweeps=nsweeps)
        sweeps: list[dict[str, Any]] = []
        ref_t = frame.timestamp_us * 1e-6
        # Dedup pad repeats: OpenPCDet padding may list the same file many times.
        loaded: dict[str, np.ndarray] = {str(frame.path): current}
        for rec in padded:
            key = str(rec.path)
            if key not in loaded:
                loaded[key] = self._bin_cache.get(key)
            tm = self.transform_to_ref(frame, rec)
            sweeps.append(
                {
                    "points": loaded[key],
                    "transform_matrix": tm,
                    "time_lag": ref_t - rec.timestamp_us * 1e-6,
                }
            )
        stacked = aggregate_sweeps(
            current, sweeps, max_sweeps=nsweeps, ego_radius=ego_radius
        )
        return stacked, n_real

    def paths_for_stack(self, frame: LidarFrame, nsweeps: int) -> list[str]:
        """Unique bin paths for the current frame plus its real priors."""
        paths = [str(frame.path)]
        if nsweeps > 1:
            for rec in self.walk_prev(frame.sample_data_token, nsweeps - 1):
                key = str(rec.path)
                if key not in paths:
                    paths.append(key)
        return paths

    def prefetch_frame(self, frame: LidarFrame, nsweeps: int) -> None:
        """Load the next frame's bins on a daemon thread (latest-request wins)."""
        paths = self.paths_for_stack(frame, nsweeps)

        def _run() -> None:
            while True:
                with self._prefetch_lock:
                    todo = self._prefetch_paths
                    self._prefetch_paths = None
                if not todo:
                    return
                self._bin_cache.warmup(todo)

        with self._prefetch_lock:
            self._prefetch_paths = paths
            if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
                return
            thread = Thread(target=_run, name="sweep-prefetch", daemon=True)
            self._prefetch_thread = thread
            thread.start()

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
