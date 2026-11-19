"""Load a nuScenes LIDAR_TOP frame plus optional previous sweeps.

The official OpenPCDet nuScenes CenterPoint configs set MAX_SWEEPS: 10.
The checkpoints were trained and reported on 10-sweep inputs, so a single
current sweep (time_lag=0 only) will under-populate the timestamp feature
and typically lose accuracy, especially on velocity.

This helper is numpy-only. It does not depend on the nuScenes devkit.
The caller is responsible for supplying a 4x4 transform that maps each
sweep's points into the keyframe LiDAR frame, plus the time lag in seconds.

How OpenPCDet builds those transforms (from
pcdet/datasets/nuscenes/nuscenes_utils.py at the pinned commit):

    ref_from_car     = transform_matrix(ref_cs.translation, ref_cs.rotation, inverse=True)
    car_from_global  = transform_matrix(ref_pose.translation, ref_pose.rotation, inverse=True)
    global_from_car  = transform_matrix(sweep_pose.translation, sweep_pose.rotation, inverse=False)
    car_from_current = transform_matrix(sweep_cs.translation, sweep_cs.rotation, inverse=False)
    tm = ref_from_car @ car_from_global @ global_from_car @ car_from_current
    time_lag = ref_timestamp_s - sweep_timestamp_s

where timestamps are nuScenes microseconds converted with 1e-6.

OpenPCDet's dataset loader then *randomly samples* (max_sweeps - 1) entries
from the pre-built sweep list at both train and eval time. That is not
deterministic. This helper instead takes the provided sweeps in order,
truncated to max_sweeps - 1. For a zoo-comparable eval, pass the same
previous LIDAR_TOP sample_data that OpenPCDet would have listed (up to 9,
walking sample_data['prev']), in that order. For a live ROS node, pass
the most recent up-to-9 previous clouds, already transformed into the
current LiDAR frame, closest last or closest first — order only matters
in that we truncate from the front of the list; put the sweeps you want
to keep first (typically nearest in time first).

Keyframe ego-points are kept; sweep ego-points inside ``ego_radius``
meters of the origin are dropped, matching OpenPCDet's get_sweep().
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .constants import MAX_SWEEPS, POINT_FEATURE_DIM


def load_nuscenes_bin(path: str | Path) -> np.ndarray:
    """Load a nuScenes LIDAR_TOP ``*.pcd.bin`` file as (N, 4) float32.

    Official files are float32, packed as (x, y, z, intensity, ring_index).
    OpenPCDet keeps the first four columns and drops the ring index.
    """
    path = Path(path)
    raw = np.fromfile(path, dtype=np.float32, count=-1)
    if raw.size % 5 != 0:
        raise ValueError(
            f"{path} has {raw.size} float32 values, not a multiple of 5 "
            "(expected nuScenes LIDAR_TOP packed as x,y,z,intensity,ring)"
        )
    return raw.reshape(-1, 5)[:, :4].copy()


def _remove_ego_points(points: np.ndarray, ego_radius: float) -> np.ndarray:
    mask = ~((np.abs(points[:, 0]) < ego_radius) & (np.abs(points[:, 1]) < ego_radius))
    return points[mask]


def _apply_transform(points_xyz: np.ndarray, transform_matrix: np.ndarray) -> np.ndarray:
    tm = np.asarray(transform_matrix, dtype=np.float64)
    if tm.shape != (4, 4):
        raise ValueError(f"transform_matrix must be (4, 4), got {tm.shape}")
    xyz = np.asarray(points_xyz, dtype=np.float64)
    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    homo = np.concatenate([xyz, ones], axis=1)
    out = (tm @ homo.T).T[:, :3]
    return out.astype(np.float32)


def aggregate_sweeps(
    keyframe_xyz_i: np.ndarray,
    sweeps: Sequence[dict[str, Any]] | None = None,
    max_sweeps: int = MAX_SWEEPS,
    ego_radius: float = 1.0,
) -> np.ndarray:
    """Compose a (N, 5) array (x, y, z, intensity, time_lag) from a keyframe and sweeps.

    Each sweep dict must have:
      - ``points``: (M, 4) array already loaded, or use :func:`load_nuscenes_lidar`.
      - ``transform_matrix``: (4, 4) mapping sweep LiDAR -> keyframe LiDAR.
        Use None (or omit) if the points are already in the keyframe frame.
      - ``time_lag``: float, seconds (keyframe time minus sweep time). Must be
        >= 0 for past sweeps.

    The keyframe itself is assigned time_lag 0 and is not ego-filtered.
    """
    key = np.asarray(keyframe_xyz_i, dtype=np.float32)
    if key.ndim != 2 or key.shape[1] < 4:
        raise ValueError(f"keyframe points must be (N, 4+), got {key.shape}")
    key_xyz_i = key[:, :4]

    parts = [np.concatenate([key_xyz_i, np.zeros((key_xyz_i.shape[0], 1), dtype=np.float32)], axis=1)]

    if not sweeps:
        return parts[0]

    keep = list(sweeps)[: max(0, max_sweeps - 1)]
    for i, sweep in enumerate(keep):
        if "points" not in sweep:
            raise ValueError(f"sweeps[{i}] is missing 'points'")
        if "time_lag" not in sweep:
            raise ValueError(f"sweeps[{i}] is missing 'time_lag'")
        pts = np.asarray(sweep["points"], dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 4:
            raise ValueError(f"sweeps[{i}].points must be (M, 4+), got {pts.shape}")
        pts = pts[:, :4].copy()
        pts = _remove_ego_points(pts, ego_radius)
        tm = sweep.get("transform_matrix", None)
        if tm is not None:
            pts[:, :3] = _apply_transform(pts[:, :3], tm)
        lag = np.full((pts.shape[0], 1), float(sweep["time_lag"]), dtype=np.float32)
        parts.append(np.concatenate([pts, lag], axis=1))

    return np.concatenate(parts, axis=0)


def load_nuscenes_lidar(
    lidar_path: str | Path,
    sweep_paths: Sequence[str | Path] | None = None,
    sweep_transforms: Sequence[np.ndarray | None] | None = None,
    sweep_time_lags: Sequence[float] | None = None,
    max_sweeps: int = MAX_SWEEPS,
    ego_radius: float = 1.0,
) -> np.ndarray:
    """Load a keyframe ``*.pcd.bin`` and optional sweep files into (N, 5).

    Parameters
    ----------
    lidar_path:
        Path to the keyframe nuScenes LIDAR_TOP ``.pcd.bin``.
    sweep_paths:
        Optional previous sweep files, already in time order as described in
        the module docstring. At most ``max_sweeps - 1`` are used.
    sweep_transforms:
        Optional 4x4 matrices, one per sweep, mapping that sweep into the
        keyframe LiDAR frame. If omitted, points are used as-is (only valid
        if you already transformed them, or if the vehicle did not move).
    sweep_time_lags:
        Seconds behind the keyframe, one per sweep. Required when
        ``sweep_paths`` is given.
    max_sweeps:
        Total frames including the keyframe. Official configs use 10.
    ego_radius:
        Sweep points with |x|<r and |y|<r are dropped (OpenPCDet default 1.0 m).

    Returns
    -------
    points : np.ndarray, shape (N, 5), dtype float32
        Columns (x, y, z, intensity, time_lag) in the keyframe LiDAR frame.
    """
    key = load_nuscenes_bin(lidar_path)
    if not sweep_paths:
        return aggregate_sweeps(key, sweeps=None, max_sweeps=max_sweeps, ego_radius=ego_radius)

    if sweep_time_lags is None:
        raise ValueError("sweep_time_lags is required when sweep_paths is given")
    if len(sweep_time_lags) != len(sweep_paths):
        raise ValueError("sweep_time_lags and sweep_paths must have the same length")
    if sweep_transforms is None:
        sweep_transforms = [None] * len(sweep_paths)
    if len(sweep_transforms) != len(sweep_paths):
        raise ValueError("sweep_transforms and sweep_paths must have the same length")

    sweeps = []
    for path, tm, lag in zip(sweep_paths, sweep_transforms, sweep_time_lags):
        sweeps.append(
            {
                "points": load_nuscenes_bin(path),
                "transform_matrix": tm,
                "time_lag": lag,
            }
        )
    out = aggregate_sweeps(key, sweeps=sweeps, max_sweeps=max_sweeps, ego_radius=ego_radius)
    assert out.shape[1] == POINT_FEATURE_DIM
    return out
