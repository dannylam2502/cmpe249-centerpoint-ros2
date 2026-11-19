"""Dependency-light detector with the same predict() contract as CenterPointDetector.

Only requires numpy. Intended for ROS 2 integration before the WSL GPU stack
exists. Predictions are a frozen, deterministic set of fake boxes — they are
not computed from the point cloud.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .constants import BOX_DIM, LABEL_NAMES, POINT_FEATURE_DIM

# Frozen stub detections used by tests and the ROS handoff JSON.
# boxes: (x, y, z, dx, dy, dz, yaw, vx, vy) in the LiDAR frame.
STUB_BOXES = np.asarray(
    [
        [8.0, 0.0, -0.40, 4.40, 1.80, 1.60, 0.05, 0.50, 0.0],
        [6.0, 4.0, -0.30, 0.70, 0.70, 1.70, 1.57, 0.00, 0.0],
        [5.0, -3.0, -0.90, 0.40, 0.40, 0.80, 0.00, 0.00, 0.0],
    ],
    dtype=np.float32,
)
STUB_SCORES = np.asarray([0.92, 0.81, 0.74], dtype=np.float32)
STUB_LABELS = np.asarray([0, 8, 9], dtype=np.int32)  # car, pedestrian, traffic_cone


def _empty_result() -> dict[str, Any]:
    return {
        "boxes": np.zeros((0, BOX_DIM), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "labels": np.zeros((0,), dtype=np.int32),
        "label_names": list(LABEL_NAMES),
    }


class StubDetector:
    """Drop-in stand-in for CenterPointDetector.

    Constructor kwargs match the real detector so the ROS node can swap
    implementations without changing call sites. They are otherwise ignored.
    """

    def __init__(
        self,
        model: str = "pillar",
        ckpt: str | None = None,
        precision: str = "fp32",
        device: str = "cpu",
        **_: Any,
    ) -> None:
        if model not in ("pillar", "voxel"):
            raise ValueError(f"model must be 'pillar' or 'voxel', got {model!r}")
        if precision not in ("fp32", "fp16"):
            raise ValueError(f"precision must be 'fp32' or 'fp16', got {precision!r}")
        self.model = model
        self.ckpt = ckpt
        self.precision = precision
        self.device = device
        self.label_names = list(LABEL_NAMES)

    def predict(self, points: np.ndarray) -> dict[str, Any]:
        """Return the frozen stub boxes.

        Parameters
        ----------
        points:
            Array of shape (N, 5) with columns (x, y, z, intensity, time_lag)
            in the LiDAR frame. Validated for shape/dtype only; values are
            not used. An empty cloud (N=0) returns zero detections so a
            missing LiDAR frame is obvious downstream.
        """
        pts = np.asarray(points)
        if pts.ndim != 2 or pts.shape[1] != POINT_FEATURE_DIM:
            raise ValueError(
                f"points must have shape (N, {POINT_FEATURE_DIM}) "
                f"(x, y, z, intensity, time_lag); got {pts.shape}"
            )
        if pts.shape[0] == 0:
            return _empty_result()
        return {
            "boxes": STUB_BOXES.copy(),
            "scores": STUB_SCORES.copy(),
            "labels": STUB_LABELS.copy(),
            "label_names": list(LABEL_NAMES),
        }
