"""Shared constants for the eval harness.

Official class names and the detection_cvpr_2019 knobs are duplicated here so
table/plot code can run without importing nuscenes-devkit. The evaluator itself
always loads the config from the devkit via config_factory("detection_cvpr_2019").
"""

from __future__ import annotations

DETECTION_NAMES = [
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
]

# mini_val has zero ground-truth boxes of these classes (see FAILURE_NOTES.md).
# Official 10-class mAP still averages them in; the supplementary 7-class mAP does not.
ZERO_GT_MINI_VAL_CLASSES = ("trailer", "construction_vehicle", "barrier")
SEVEN_CLASS_MINI_VAL = tuple(n for n in DETECTION_NAMES if n not in ZERO_GT_MINI_VAL_CLASSES)

CLASS_RANGE_M = {
    "car": 50,
    "truck": 50,
    "bus": 50,
    "trailer": 50,
    "construction_vehicle": 50,
    "pedestrian": 40,
    "motorcycle": 40,
    "bicycle": 40,
    "traffic_cone": 30,
    "barrier": 30,
}

ATTRIBUTE_NAMES = [
    "pedestrian.moving",
    "pedestrian.sitting_lying_down",
    "pedestrian.standing",
    "cycle.with_rider",
    "cycle.without_rider",
    "vehicle.moving",
    "vehicle.parked",
    "vehicle.stopped",
]

# Official TP keys and the names used in the paper / tables.
TP_ERROR_KEYS = ("trans_err", "scale_err", "orient_err", "vel_err", "attr_err")
TP_ERROR_PAPER_NAMES = {
    "trans_err": "mATE",
    "scale_err": "mASE",
    "orient_err": "mAOE",
    "vel_err": "mAVE",
    "attr_err": "mAAE",
}

EVAL_CONFIG_NAME = "detection_cvpr_2019"
MAX_BOXES_PER_SAMPLE = 500
DIST_THRESHOLDS_M = (0.5, 1.0, 2.0, 4.0)
DIST_TH_TP_M = 2.0
MEAN_AP_WEIGHT = 5

DEFAULT_EVAL_SET = {
    "v1.0-mini": "mini_val",
    "v1.0-trainval": "val",
    "v1.0-test": "test",
}

# Official split scene lists from nuscenes.utils.splits (devkit 1.2.0).
MINI_VAL_SCENES = ("scene-0103", "scene-0916")
MINI_TRAIN_SCENES = (
    "scene-0061",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-1077",
    "scene-1094",
    "scene-1100",
)

COMPATIBLE_SPLITS = {
    "v1.0-mini": {"mini_train", "mini_val", "mini_trainval"},
    "v1.0-trainval": {
        "train",
        "val",
        "train_detect",
        "train_track",
        "trainval",
    },
    "v1.0-test": {"test"},
}

# Official-val zoo numbers from the OpenPCDet README. Reference only — not ours.
PUBLISHED_OPENPCDET_ZOO = {
    "pillar": {
        "config": "cbgs_dyn_pp_centerpoint.yaml",
        "mAP": 50.03,
        "NDS": 60.70,
        "source": "OpenPCDet README (official nuScenes val)",
    },
    "voxel01": {
        "config": "cbgs_voxel01_res3d_centerpoint.yaml",
        "mAP": 56.03,
        "NDS": 64.54,
        "source": "OpenPCDet README (official nuScenes val)",
    },
    "voxel0075": {
        "config": "cbgs_voxel0075_res3d_centerpoint.yaml",
        "mAP": 59.22,
        "NDS": 66.48,
        "source": "OpenPCDet README (official nuScenes val)",
    },
}

PLACEHOLDER = "—"
DUMMY_LABEL = "DUMMY/harness test"
DUMMY_CAPTION = "DUMMY/harness test — not a result"
HARNESS_META_KEY = "harness"

OFFICIAL_META_KEYS = ("use_camera", "use_lidar", "use_radar", "use_map", "use_external")

CLASSES_WITHOUT_ATTRIBUTES = frozenset({"barrier", "traffic_cone"})
VEHICLE_CLASSES = frozenset(
    {"car", "truck", "bus", "trailer", "construction_vehicle"}
)
CYCLE_CLASSES = frozenset({"bicycle", "motorcycle"})
