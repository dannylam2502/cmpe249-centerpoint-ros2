"""Build ROS detection, marker, velocity, and metrics messages."""

from __future__ import annotations

import math

import numpy as np
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray
from vision_msgs.msg import BoundingBox3D, Detection3D, Detection3DArray, ObjectHypothesisWithPose

from cmpe249_msgs.msg import ObjectVelocityArray, PerceptionMetrics
from centerpoint_ros.geometry import box_line_list, class_color, xy_to_quaternion, yaw_to_quaternion
from centerpoint_ros.predictions import filter_by_score  # noqa: F401  — re-export

BOX_NS = "centerpoint/boxes"
VEL_NS = "centerpoint/velocity"
MIN_ARROW_SPEED = 0.05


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
        pose = Pose(
            position=Point(x=x, y=y, z=z),
            orientation=Quaternion(x=qx, y=qy, z=qz, w=qw),
        )
        det = Detection3D()
        det.header = header
        det.id = str(i)
        det.bbox = BoundingBox3D()
        det.bbox.center = pose
        det.bbox.size = Vector3(x=length, y=width, z=height)
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = labels[i]
        hyp.hypothesis.score = float(scores[i])
        # Keep hypothesis pose identical to bbox.center (IO_SPEC).
        hyp.pose.pose = pose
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


def _delete_all(header: Header, ns: str) -> Marker:
    clear = Marker()
    clear.header = header
    clear.ns = ns
    clear.id = 0
    clear.action = Marker.DELETEALL
    return clear


def markers_msg(
    header: Header,
    boxes: np.ndarray,
    labels: list[str],
    style: str = "line_list",
    line_width: float = 0.08,
    velocity: np.ndarray | None = None,
    min_speed: float = MIN_ARROW_SPEED,
) -> MarkerArray:
    """Box markers plus velocity ARROWs (IO_SPEC namespaces)."""
    array = MarkerArray()
    array.markers.append(_delete_all(header, BOX_NS))
    array.markers.append(_delete_all(header, VEL_NS))

    use_cube = style == "cube"
    if velocity is None:
        velocity = np.zeros((boxes.shape[0], 2), dtype=np.float32)
    for i in range(boxes.shape[0]):
        x, y, z, length, width, height, yaw = (float(v) for v in boxes[i])
        r, g, b = class_color(labels[i])
        marker = Marker()
        marker.header = header
        marker.ns = BOX_NS
        marker.id = i
        marker.action = Marker.ADD
        marker.lifetime.sec = 0
        marker.color = ColorRGBA(r=r, g=g, b=b, a=0.4 if use_cube else 1.0)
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

        vx, vy = float(velocity[i, 0]), float(velocity[i, 1])
        speed = math.hypot(vx, vy)
        arrow = Marker()
        arrow.header = header
        arrow.ns = VEL_NS
        arrow.id = i
        arrow.action = Marker.ADD
        arrow.type = Marker.ARROW
        arrow.lifetime.sec = 0
        arrow.pose.position = Point(x=x, y=y, z=z)
        qax, qay, qaz, qaw = xy_to_quaternion(vx, vy)
        arrow.pose.orientation = Quaternion(x=qax, y=qay, z=qaz, w=qaw)
        # scale.x is shaft length. Skip a meaningful arrow under the floor.
        shaft = speed if speed >= min_speed else 1e-3
        arrow.scale = Vector3(x=shaft, y=0.15, z=0.15)
        arrow.color = ColorRGBA(r=0.15, g=0.85, b=0.95, a=0.0 if speed < min_speed else 0.95)
        array.markers.append(arrow)
    return array


def metrics_msg(
    *,
    header: Header,
    t_receive_ns: int,
    t_preprocess_start_ns: int,
    t_preprocess_end_ns: int,
    t_inference_start_ns: int,
    t_inference_end_ns: int,
    t_postprocess_start_ns: int,
    t_postprocess_end_ns: int,
    t_publish_ns: int,
    preprocess_ms: float,
    inference_ms: float,
    postprocess_ms: float,
    e2e_ms: float,
    sensor_to_publish_ms: float,
    input_seq: int,
    input_seq_valid: bool,
    dropped_frames: int,
    n_points: int,
    n_detections: int,
    model: str,
    precision: str,
    used_stub: bool = False,
) -> PerceptionMetrics:
    msg = PerceptionMetrics()
    msg.header = header
    msg.t_receive_ns = int(t_receive_ns)
    msg.t_preprocess_start_ns = int(t_preprocess_start_ns)
    msg.t_preprocess_end_ns = int(t_preprocess_end_ns)
    msg.t_inference_start_ns = int(t_inference_start_ns)
    msg.t_inference_end_ns = int(t_inference_end_ns)
    msg.t_postprocess_start_ns = int(t_postprocess_start_ns)
    msg.t_postprocess_end_ns = int(t_postprocess_end_ns)
    msg.t_publish_ns = int(t_publish_ns)
    msg.preprocess_ms = float(preprocess_ms)
    msg.inference_ms = float(inference_ms)
    msg.postprocess_ms = float(postprocess_ms)
    msg.e2e_ms = float(e2e_ms)
    msg.sensor_to_publish_ms = float(sensor_to_publish_ms)
    msg.input_seq = int(input_seq)
    msg.input_seq_valid = bool(input_seq_valid)
    msg.dropped_frames = int(dropped_frames)
    msg.n_points = int(n_points)
    msg.n_detections = int(n_detections)
    msg.model = model
    msg.precision = precision
    msg.used_stub = bool(used_stub)
    return msg
