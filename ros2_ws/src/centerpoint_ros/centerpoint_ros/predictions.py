"""Normalize Cap's predict() dict. ROS-free."""

from __future__ import annotations

import numpy as np

from centerpoint_ros.labels import LABEL_NAMES


def _as_numpy(array, dtype, shape_tail: tuple[int, ...] | None = None) -> np.ndarray:
    out = np.asarray(array, dtype=dtype)
    if shape_tail is not None and out.size == 0:
        return out.reshape((0, *shape_tail))
    return out


def label_to_name(label, label_names: list[str]) -> str:
    """Map a 0-based int (or numeric string) through label_names; leave names as-is."""
    if isinstance(label, (int, np.integer)):
        idx = int(label)
        if 0 <= idx < len(label_names):
            return label_names[idx]
        return f"unknown_{idx}"
    if isinstance(label, (np.floating, float)) and float(label).is_integer():
        return label_to_name(int(label), label_names)
    text = str(label)
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return label_to_name(int(text), label_names)
    return text


def filter_by_score(
    prediction: dict, score_threshold: float
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Return (boxes_m7, scores, label_names, velocity_m2) after the score cut.

    Accepts Cap's dict: ``boxes`` (M, 9) as x,y,z,dx,dy,dz,yaw,vx,vy, or
    (M, 7) plus a separate ``velocity`` (M, 2). Integer labels are resolved
    through ``prediction['label_names']`` when present, else the local
    LABEL_NAMES copy of Cap's list. Integer labels are never stringified
    as ``'0'``.
    """
    boxes = _as_numpy(prediction.get("boxes", np.zeros((0, 9))), np.float32)
    if boxes.ndim == 1 and boxes.size == 0:
        boxes = boxes.reshape((0, 9))
    if boxes.ndim != 2 or boxes.shape[1] not in (7, 9):
        raise ValueError(f"boxes must have shape [M, 7] or [M, 9], got {boxes.shape}")
    n = boxes.shape[0]
    if boxes.shape[1] == 9:
        xyzlwhyaw = boxes[:, :7]
        velocity = boxes[:, 7:9].copy()
    else:
        xyzlwhyaw = boxes
        velocity = _as_numpy(
            prediction.get("velocity", np.zeros((n, 2))), np.float32, (2,)
        )
        if velocity.shape != (n, 2):
            raise ValueError(f"velocity must have shape [{n}, 2], got {velocity.shape}")

    scores = _as_numpy(prediction.get("scores", np.zeros((0,))), np.float32).reshape(-1)
    if scores.shape[0] != n:
        raise ValueError(f"scores length {scores.shape[0]} != boxes {n}")

    names_src = prediction.get("label_names")
    if names_src is None:
        label_names = list(LABEL_NAMES)
    else:
        label_names = [str(x) for x in list(names_src)]

    labels_raw = list(prediction.get("labels", []))
    if len(labels_raw) != n:
        raise ValueError(f"labels length {len(labels_raw)} != boxes {n}")
    labels = [label_to_name(lab, label_names) for lab in labels_raw]

    keep = scores >= score_threshold
    return (
        xyzlwhyaw[keep],
        scores[keep],
        [lab for lab, k in zip(labels, keep) if k],
        velocity[keep],
    )
