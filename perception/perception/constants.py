"""Frozen conventions for the perception inference API.

These match the official OpenPCDet nuScenes CenterPoint configs (commit
233f849829b6ac19afb8af8837a0246890908755) and the OpenPCDet unified box
definition. Do not change them without a team decision and a ROS / eval
handoff note.
"""

from __future__ import annotations

# Official nuScenes detection classes, in OpenPCDet CLASS_NAMES order.
# OpenPCDet's network emits 1-based labels (car=1, ..., traffic_cone=10).
# This API converts to 0-based indices into LABEL_NAMES.
LABEL_NAMES: list[str] = [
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
]

# CenterHead groups from both official yaml files (identical across pillar and voxel).
CLASS_NAMES_EACH_HEAD: list[list[str]] = [
    ["car"],
    ["truck", "construction_vehicle"],
    ["bus", "trailer"],
    ["barrier"],
    ["motorcycle", "bicycle"],
    ["pedestrian", "traffic_cone"],
]

# Point input: (x, y, z, intensity, time_lag) in the LiDAR frame.
# time_lag is seconds behind the keyframe (0.0 for the keyframe itself),
# which is what OpenPCDet writes as the "timestamp" feature.
POINT_COLUMNS: tuple[str, ...] = ("x", "y", "z", "intensity", "time_lag")
POINT_FEATURE_DIM = 5

# Output boxes: (x, y, z, dx, dy, dz, yaw, vx, vy)
# - Frame: LIDAR_TOP / OpenPCDet unified normative frame (x forward, y left, z up).
# - Position (x, y, z): box center, meters.
# - Size (dx, dy, dz): full extents (not half-sizes), meters.
# - yaw: heading about z, radians, OpenPCDet convention (angle of the box
#   x-axis from the LiDAR x-axis).
# - (vx, vy): velocity in the LiDAR frame, m/s. vz is not predicted.
BOX_COLUMNS: tuple[str, ...] = ("x", "y", "z", "dx", "dy", "dz", "yaw", "vx", "vy")
BOX_DIM = 9

# Official configs use 10 sweeps (the keyframe plus 9 previous sample_data).
MAX_SWEEPS = 10

# Official OpenPCDet git pin used when this package was brought up.
OPENPCDET_COMMIT = "233f849829b6ac19afb8af8837a0246890908755"
OPENPCDET_COMMIT_SUBJECT = (
    "Merge pull request #1675 from dmund95/fix_multi_gpu_training"
)
OPENPCDET_COMMIT_DATE = "2025-10-08 18:56:40 +0800"

# Config filenames shipped under perception/configs/ (copied from OpenPCDet).
PILLAR_CFG_NAME = "cbgs_dyn_pp_centerpoint.yaml"
VOXEL_CFG_NAME = "cbgs_voxel0075_res3d_centerpoint.yaml"
VOXEL01_CFG_NAME = "cbgs_voxel01_res3d_centerpoint.yaml"

# Model yaml facts, verified against the copied configs (voxel01 inherits
# range and voxel size from tools/cfgs/dataset_configs/nuscenes_dataset.yaml).
PILLAR_VOXEL_SIZE = (0.2, 0.2, 8.0)
PILLAR_POINT_CLOUD_RANGE = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)
VOXEL_VOXEL_SIZE = (0.075, 0.075, 0.2)
VOXEL_POINT_CLOUD_RANGE = (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)
VOXEL01_VOXEL_SIZE = (0.1, 0.1, 0.2)
VOXEL01_POINT_CLOUD_RANGE = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)
VOXEL_MAX_POINTS_PER_VOXEL = 10
VOXEL_MAX_NUMBER_OF_VOXELS_TEST = 160000
VOXEL_MAX_NUMBER_OF_VOXELS_TRAIN = 120000

# Zoo numbers copied from the OpenPCDet README NuScenes table at the pin above.
# These are official val-set figures, not mini-split numbers.
ZOO_PILLAR_MAP = 50.03
ZOO_PILLAR_NDS = 60.70
ZOO_VOXEL0075_MAP = 59.22
ZOO_VOXEL0075_NDS = 66.48
ZOO_VOXEL01_MAP = 56.03
ZOO_VOXEL01_NDS = 64.54
