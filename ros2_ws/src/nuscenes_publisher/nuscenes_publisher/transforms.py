"""Ego-motion compensation math (nuScenes / OpenPCDet style). ROS-free."""

from __future__ import annotations

import numpy as np

# nuScenes stores quaternions as (w, x, y, z).


def quaternion_to_rotation_matrix(rotation: np.ndarray) -> np.ndarray:
    """Map a (w, x, y, z) unit quaternion to a 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in np.asarray(rotation, dtype=np.float64).reshape(-1)[:4])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def transform_matrix(
    translation,
    rotation,
    inverse: bool = False,
) -> np.ndarray:
    """Build a 4x4 pose matrix, matching nuscenes.utils.geometry_utils.transform_matrix."""
    trans = np.asarray(translation, dtype=np.float64).reshape(3)
    rot = quaternion_to_rotation_matrix(rotation)
    tm = np.eye(4, dtype=np.float64)
    if inverse:
        rot_inv = rot.T
        tm[0:3, 0:3] = rot_inv
        tm[0:3, 3] = rot_inv @ (-trans)
    else:
        tm[0:3, 0:3] = rot
        tm[0:3, 3] = trans
    return tm


def lidar_to_lidar_transform(
    ref_cs_translation,
    ref_cs_rotation,
    ref_pose_translation,
    ref_pose_rotation,
    sweep_cs_translation,
    sweep_cs_rotation,
    sweep_pose_translation,
    sweep_pose_rotation,
) -> np.ndarray:
    """4x4 matrix mapping a previous LIDAR_TOP sweep into the current LIDAR_TOP frame.

    OpenPCDet / nuScenes composition:
        ref_from_car     = T(ref_cs, inverse=True)
        car_from_global  = T(ref_ego_pose, inverse=True)
        global_from_car  = T(sweep_ego_pose, inverse=False)
        car_from_current = T(sweep_cs, inverse=False)
        tm = ref_from_car @ car_from_global @ global_from_car @ car_from_current
    """
    ref_from_car = transform_matrix(ref_cs_translation, ref_cs_rotation, inverse=True)
    car_from_global = transform_matrix(ref_pose_translation, ref_pose_rotation, inverse=True)
    global_from_car = transform_matrix(
        sweep_pose_translation, sweep_pose_rotation, inverse=False
    )
    car_from_current = transform_matrix(
        sweep_cs_translation, sweep_cs_rotation, inverse=False
    )
    return ref_from_car @ car_from_global @ global_from_car @ car_from_current


def apply_transform(points_xyz: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to (N, 3) points (one 3x3 matmul + translation)."""
    tm = np.asarray(matrix, dtype=np.float64)
    if tm.shape != (4, 4):
        raise ValueError(f"transform must be (4, 4), got {tm.shape}")
    xyz = np.asarray(points_xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"points must be (N, 3), got {xyz.shape}")
    out = xyz @ tm[:3, :3].T + tm[:3, 3]
    return out.astype(np.float32)
