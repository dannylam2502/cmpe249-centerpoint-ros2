"""nuScenes detection class names, matching perception/constants.py LABEL_NAMES.

Color LUTs and hypothesis class_id strings are keyed by these names, never by
a local index order that might drift from Cap's list.
"""

from __future__ import annotations

# 0-based integer labels from predict() index into this list.
LABEL_NAMES: tuple[str, ...] = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
