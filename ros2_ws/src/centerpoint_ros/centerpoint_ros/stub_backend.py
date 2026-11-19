"""Synthetic boxes used only when allow_stub is true and Cap's stub is unavailable.

These are not CenterPoint outputs and must not be used in an evaluation table.
"""

from __future__ import annotations

import numpy as np

from centerpoint_ros.labels import LABEL_NAMES


class EmptyPredictor:
    """Publish no boxes. Used for fail_soft without allow_stub."""

    is_stub = False

    def predict(self, points: np.ndarray) -> dict:
        del points
        return {
            "boxes": np.zeros((0, 9), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int64),
            "label_names": list(LABEL_NAMES),
        }


class StubPredictor:
    """A handful of fixed boxes in the current lidar frame, flagged as stub."""

    is_stub = True

    def predict(self, points: np.ndarray) -> dict:
        del points
        # (M, 9): x,y,z,dx,dy,dz,yaw,vx,vy — Cap StubDetector layout.
        boxes = np.array(
            [
                [8.0, 1.5, 0.80, 4.20, 1.80, 1.60, 0.10, 0.0, 0.0],
                [12.0, -4.0, 0.70, 0.40, 0.60, 1.60, 1.50, 0.0, 0.0],
                [18.0, 2.0, 1.20, 5.00, 2.00, 2.00, 0.00, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.91, 0.82, 0.74], dtype=np.float32)
        # 0=car, 8=pedestrian, 1=truck in Cap LABEL_NAMES
        labels = np.array([0, 8, 1], dtype=np.int64)
        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "label_names": list(LABEL_NAMES),
        }
