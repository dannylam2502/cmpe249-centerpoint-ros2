"""Build ROS detection, marker, velocity, and metrics messages."""

from __future__ import annotations

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray
from vision_msgs.msg import BoundingBox3D, Detection3D, Detection3DArray, ObjectHypothesisWithPose

from cmpe249_msgs.msg import ObjectVelocityArray, PerceptionMetrics
from centerpoint_ros.geometry import box_line_list, class_color, yaw_to_quaternion


def _as_numpy(array, dtype, shape_tail: tuple[int, ...] | None = None) -> np.ndarray:
    out = np.asarray(array, dtype=dtype)
    if shape_tail is not None and out.size == 0:
        return out.reshape((0, *shape_tail))
    return out


def filter_by_score(
    prediction: dict, score_threshold: float
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    boxes = _as_numpy(prediction.get("boxes", np.zeros((0, 7))), np.float32, (7,))
    scores = _as_numpy(prediction.get("scores", np.zeros((0,))), np.float32)
    labels_raw = prediction.get("labels", [])
    labels = [str(x) for x in list(labels_raw)]
    velocity = _as_numpy(prediction.get("velocity", np.zeros((0, 2))), np.float32, (2,))

    n = boxes.shape[0]
    if boxes.ndim != 2 or boxes.shape[1] != 7:
        raise ValueError(f"boxes must have shape [M, 7], got {boxes.shape}")
    if scores.shape[0] != n:
        raise ValueError(f"scores length {scores.shape[0]} != boxes {n}")
    if len(labels) != n:
        raise ValueError(f"labels length {len(labels)} != boxes {n}")
    if velocity.ndim != 2 or velocity.shape != (n, 2):
        if velocity.size == 0 and n == 0:
            velocity = np.zeros((0, 2), dtype=np.float32)
        else:
            raise ValueError(f"velocity must have shape [{n}, 2], got {velocity.shape}")

    keep = scores >= score_threshold
    return boxes[keep], scores[keep], [lab for lab, k in zip(labels, keep) if k], velocity[keep]


def detections_msg(
    header: Header,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: list[str],
) -> Detection3DArray:
    array = Detection3DArray()
    array.header = header
    for i in range(boxes.shape[0]):
        x, y, z, length, width, height, yaw = (float(v) for v in boxes[i])
        qx, qy, qz, qw = yaw_to_quaternion(yaw)
        det = Detection3D()
        det.header = header
        det.id = ""
        det.bbox = BoundingBox3D()
        det.bbox.center = Pose(
            position=Point(x=x, y=y, z=z),
            orientation=Quaternion(x=qx, y=qy, z=qz, w=qw),
        )
        det.bbox.size = Vector3(x=length, y=width, z=height)
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = labels[i]
        hyp.hypothesis.score = float(scores[i])
        # pose left at identity / zero covariance on purpose; see the contract.
        det.results.append(hyp)
        array.detections.append(det)
    return array


def velocity_msg(header: Header, velocity: np.ndarray) -> ObjectVelocityArray:
    msg = ObjectVelocityArray()
    msg.header = header
    if velocity.size:
        msg.vx = [float(v) for v in velocity[:, 0]]
        msg.vy = [float(v) for v in velocity[:, 1]]
    return msg


def markers_msg(
    header: Header,
    boxes: np.ndarray,
    labels: list[str],
    style: str = "line_list",
    line_width: float = 0.08,
) -> MarkerArray:
    array = MarkerArray()
    clear = Marker()
    clear.header = header
    clear.ns = "centerpoint_boxes"
    clear.id = 0
    clear.action = Marker.DELETEALL
    array.markers.append(clear)

    use_cube = style == "cube"
    for i in range(boxes.shape[0]):
        x, y, z, length, width, height, yaw = (float(v) for v in boxes[i])
        r, g, b = class_color(labels[i])
        marker = Marker()
        marker.header = header
        marker.ns = "centerpoint_boxes"
        marker.id = i + 1
        marker.action = Marker.ADD
        marker.lifetime.sec = 0
        marker.color = ColorRGBA(r=r, g=g, b=b, a=0.9 if use_cube else 1.0)
        if use_cube:
            qx, qy, qz, qw = yaw_to_quaternion(yaw)
            marker.type = Marker.CUBE
            marker.pose.position = Point(x=x, y=y, z=z)
            marker.pose.orientation = Quaternion(x=qx, y=qy, z=qz, w=qw)
            marker.scale = Vector3(x=length, y=width, z=height)
        else:
            marker.type = Marker.LINE_LIST
            marker.pose.orientation.w = 1.0
            marker.scale.x = float(line_width)
            for px, py, pz in box_line_list(x, y, z, length, width, height, yaw):
                marker.points.append(Point(x=float(px), y=float(py), z=float(pz)))
        array.markers.append(marker)
    return array


def metrics_msg(
    header: Header,
    published_at: Time,
    preprocess_ms: float,
    inference_ms: float,
    postprocess_ms: float,
    end_to_end_ms: float,
    model: str,
    precision: str,
) -> PerceptionMetrics:
    msg = PerceptionMetrics()
    msg.header = header
    msg.published_at = published_at
    msg.preprocess_ms = float(preprocess_ms)
    msg.inference_ms = float(inference_ms)
    msg.postprocess_ms = float(postprocess_ms)
    msg.end_to_end_ms = float(end_to_end_ms)
    msg.model = model
    msg.precision = precision
    return msg
