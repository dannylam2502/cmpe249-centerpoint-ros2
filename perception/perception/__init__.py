"""CMPE-249 perception inference API (CenterPoint + a numpy-only stub)."""

from .constants import (
    BOX_COLUMNS,
    BOX_DIM,
    LABEL_NAMES,
    MAX_SWEEPS,
    OPENPCDET_COMMIT,
    POINT_COLUMNS,
    POINT_FEATURE_DIM,
)
from .stub import StubDetector
from .sweeps import aggregate_sweeps, load_nuscenes_bin, load_nuscenes_lidar

# CenterPointDetector is imported lazily via __getattr__ so that
# `from perception import StubDetector` stays numpy-only.

__all__ = [
    "BOX_COLUMNS",
    "BOX_DIM",
    "CenterPointDetector",
    "LABEL_NAMES",
    "MAX_SWEEPS",
    "OPENPCDET_COMMIT",
    "POINT_COLUMNS",
    "POINT_FEATURE_DIM",
    "StubDetector",
    "aggregate_sweeps",
    "load_nuscenes_bin",
    "load_nuscenes_lidar",
]


def __getattr__(name: str):
    if name == "CenterPointDetector":
        from .detector import CenterPointDetector

        return CenterPointDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
