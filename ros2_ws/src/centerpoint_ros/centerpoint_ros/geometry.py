"""Pure geometry helpers for box yaw and wireframe corners. No ROS imports."""

from __future__ import annotations

import math

import numpy as np

# Official nuScenes detection names → RGB in [0, 1]. Unknown classes are white.
CLASS_COLORS: dict[str, tuple[float, float, float]] = {
    "car": (0.20, 0.45, 0.95),
    "truck": (0.10, 0.75, 0.85),
    "bus": (0.10, 0.60, 0.50),
    "trailer": (0.60, 0.30, 0.85),
    "construction_vehicle": (0.95, 0.50, 0.10),
    "pedestrian": (0.95, 0.15, 0.15),
    "motorcycle": (0.95, 0.85, 0.10),
    "bicycle": (0.40, 0.90, 0.20),
    "traffic_cone": (0.95, 0.75, 0.20),
    "barrier": (0.55, 0.55, 0.55),
}
DEFAULT_COLOR = (0.90, 0.90, 0.90)

# 12 edges of a box given the corner indexing in box_corners().
_BOX_EDGES = (
    (0, 2), (2, 6), (6, 4), (4, 0),  # top (+z)
    (1, 3), (3, 7), (7, 5), (5, 1),  # bottom (-z)
    (0, 1), (2, 3), (6, 7), (4, 5),  # vertical
)


def yaw_to_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """Return (qx, qy, qz, qw) for a rotation of `yaw` radians about +z."""
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def box_corners(
    x: float, y: float, z: float, length: float, width: float, height: float, yaw: float
) -> np.ndarray:
    """Eight geometric-center corners of a box, shape [8, 3], in lidar_top.

    Indexing: 0:+l +w +h, 1:+l +w -h, 2:+l -w +h, 3:+l -w -h,
              4:-l +w +h, 5:-l +w -h, 6:-l -w +h, 7:-l -w -h,
    with l,w,h halves, then rotated by yaw about +z and translated.
    """
    dx, dy, dz = length * 0.5, width * 0.5, height * 0.5
    local = np.array(
        [
            [dx, dy, dz],
            [dx, dy, -dz],
            [dx, -dy, dz],
            [dx, -dy, -dz],
            [-dx, dy, dz],
            [-dx, dy, -dz],
            [-dx, -dy, dz],
            [-dx, -dy, -dz],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return local @ rotation.T + np.array([x, y, z], dtype=np.float64)


def box_line_list(
    x: float, y: float, z: float, length: float, width: float, height: float, yaw: float
) -> np.ndarray:
    """24 points (12 line segments) for a LINE_LIST marker, shape [24, 3]."""
    corners = box_corners(x, y, z, length, width, height, yaw)
    pts = np.empty((24, 3), dtype=np.float64)
    for i, (a, b) in enumerate(_BOX_EDGES):
        pts[2 * i] = corners[a]
        pts[2 * i + 1] = corners[b]
    return pts


def class_color(class_id: str) -> tuple[float, float, float]:
    return CLASS_COLORS.get(class_id, DEFAULT_COLOR)


def xy_to_quaternion(vx: float, vy: float) -> tuple[float, float, float, float]:
    """Quaternion whose +x axis points along (vx, vy, 0) in the lidar frame."""
    return yaw_to_quaternion(math.atan2(vy, vx))
