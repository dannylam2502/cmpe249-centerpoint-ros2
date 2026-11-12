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
from .factory import SUPPORTED_MODELS, create_predictor
from .sweeps import aggregate_sweeps, load_nuscenes_bin, load_nuscenes_lidar
from .dump_nuscenes import (
    FAKE_TOKEN_FORMAT_CHECK_TOKEN,
    SensorPose,
    assert_valid_submission,
    boxes_lidar_to_global,
    validate_submission,
)

# CenterPointDetector is imported lazily via __getattr__ so that
# `from perception import StubDetector` stays numpy-only.

__all__ = [
    "BOX_COLUMNS",
    "BOX_DIM",
    "CenterPointDetector",
    "SUPPORTED_MODELS",
    "create_predictor",
    "LABEL_NAMES",
    "MAX_SWEEPS",
    "OPENPCDET_COMMIT",
    "POINT_COLUMNS",
    "POINT_FEATURE_DIM",
    "StubDetector",
    "aggregate_sweeps",
    "load_nuscenes_bin",
    "load_nuscenes_lidar",
    "SensorPose",
    "assert_valid_submission",
    "boxes_lidar_to_global",
    "validate_submission",
    "FAKE_TOKEN_FORMAT_CHECK_TOKEN",
]


def __getattr__(name: str):
    if name == "CenterPointDetector":
        from .detector import CenterPointDetector

        return CenterPointDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
