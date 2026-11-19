"""Stack current + previous LIDAR_TOP sweeps into (N, 5) x,y,z,intensity,time_lag."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from nuscenes_publisher.pointcloud import load_nuscenes_bin
from nuscenes_publisher.transforms import apply_transform

DEFAULT_NSWEEPS = 10
EGO_RADIUS = 1.0


def remove_ego_points(points: np.ndarray, ego_radius: float = EGO_RADIUS) -> np.ndarray:
    """Drop prior-sweep points with |x|<r and |y|<r (OpenPCDet get_sweep)."""
    mask = ~((np.abs(points[:, 0]) < ego_radius) & (np.abs(points[:, 1]) < ego_radius))
    return points[mask]


def pad_prior_sweeps(
    real_sweeps: Sequence[Any],
    keyframe_pad: Any,
    max_sweeps: int = DEFAULT_NSWEEPS,
) -> tuple[list[Any], int]:
    """Pad priors the way OpenPCDet fill_trainval_infos does.

    Returns a list of length max(max_sweeps-1, 0) and n_real_sweeps (real
    priors only, not the current frame, not repeated pads). If the prev
    chain is short, the last real prior (or the current frame if there are
    no priors) is repeated so the list is long enough.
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
    return out, n_real


def aggregate_sweeps(
    current_xyzi: np.ndarray,
    sweeps: Sequence[dict[str, Any]] | None = None,
    max_sweeps: int = DEFAULT_NSWEEPS,
    ego_radius: float = EGO_RADIUS,
) -> np.ndarray:
    """Compose (N, 5) in the *current* LIDAR_TOP frame.

    Current points get time_lag=0 and are not ego-filtered. Each sweep dict
    has ``points`` (M, 4), optional ``transform_matrix`` (4x4, sweep lidar
    -> current lidar), and ``time_lag`` seconds (t_current - t_sweep).
    """
    key = np.asarray(current_xyzi, dtype=np.float32)
    if key.ndim != 2 or key.shape[1] < 4:
        raise ValueError(f"current points must be (N, 4+), got {key.shape}")
    key = np.ascontiguousarray(key[:, :4], dtype=np.float32)
    if not sweeps or max_sweeps <= 1:
        out = np.empty((key.shape[0], 5), dtype=np.float32)
        out[:, :4] = key
        out[:, 4] = 0.0
        return out
    keep = list(sweeps)[: max(0, max_sweeps - 1)]
    n_est = key.shape[0]
    prepared: list[np.ndarray] = []
    for i, sweep in enumerate(keep):
        pts = np.asarray(sweep["points"], dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 4:
            raise ValueError(f"sweeps[{i}].points must be (M, 4+), got {pts.shape}")
        pts = pts[:, :4]
        pts = remove_ego_points(pts, ego_radius)
        tm = sweep.get("transform_matrix")
        if tm is not None and pts.shape[0]:
            xyz = apply_transform(pts[:, :3], tm)
            pts = np.concatenate([xyz, pts[:, 3:4]], axis=1)
        prepared.append(pts)
        n_est += pts.shape[0]
    out = np.empty((n_est, 5), dtype=np.float32)
    n = key.shape[0]
    out[:n, :4] = key
    out[:n, 4] = 0.0
    for sweep, pts in zip(keep, prepared):
        m = pts.shape[0]
        if m:
            out[n : n + m, :4] = pts
            out[n : n + m, 4] = float(sweep["time_lag"])
        n += m
    return out[:n]


def stack_from_paths(
    current_path: str,
    sweep_paths: Sequence[str],
    transforms: Sequence[np.ndarray | None],
    time_lags: Sequence[float],
    max_sweeps: int = DEFAULT_NSWEEPS,
    ego_radius: float = EGO_RADIUS,
) -> np.ndarray:
    current = load_nuscenes_bin(current_path)
    sweeps = [
        {"points": load_nuscenes_bin(path), "transform_matrix": tm, "time_lag": lag}
        for path, tm, lag in zip(sweep_paths, transforms, time_lags)
    ]
    return aggregate_sweeps(current, sweeps, max_sweeps=max_sweeps, ego_radius=ego_radius)
