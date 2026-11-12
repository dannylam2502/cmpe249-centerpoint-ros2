"""Synthetic boxes used only when the perception module is not importable.

These are not CenterPoint outputs and must not be used in an evaluation table.
"""

from __future__ import annotations

import numpy as np


class StubPredictor:
    """A handful of fixed boxes in lidar_top, with zero velocity."""

    def predict(self, points: np.ndarray) -> dict:
        del points  # the stub is independent of the cloud contents
        boxes = np.array(
            [
                [8.0, 1.5, 0.80, 4.20, 1.80, 1.60, 0.10],
                [12.0, -4.0, 0.70, 0.40, 0.60, 1.60, 1.50],
                [18.0, 2.0, 1.20, 5.00, 2.00, 2.00, 0.00],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.91, 0.82, 0.74], dtype=np.float32)
        labels = np.array(["car", "pedestrian", "truck"])
        velocity = np.zeros((boxes.shape[0], 2), dtype=np.float32)
        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "velocity": velocity,
        }
