"""Subscribe to /lidar/points, run predict(), publish detections, markers, metrics."""

from __future__ import annotations

import time

from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header
import numpy as np
import rclpy

from centerpoint_ros.backend import load_predictor
from centerpoint_ros.cloud import unpack_points
from centerpoint_ros.conversions import (
    detections_msg,
    filter_by_score,
    markers_msg,
    metrics_msg,
    velocity_msg,
)
from centerpoint_ros.qos import DETECTIONS_QOS, LIDAR_QOS, METRICS_QOS
from cmpe249_msgs.msg import ObjectVelocityArray, PerceptionMetrics
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import MarkerArray


class CenterPointNode(Node):
    def __init__(self) -> None:
        super().__init__("centerpoint_node")
        self.declare_parameter("model", "pillar")
        self.declare_parameter("precision", "fp32")
        self.declare_parameter("score_threshold", 0.3)
        self.declare_parameter("perception_module", "centerpoint_perception")
        self.declare_parameter("points_topic", "/lidar/points")
        self.declare_parameter("marker_style", "line_list")
        self.declare_parameter("marker_line_width", 0.08)
        self.declare_parameter("fail_soft", True)

        self._model = self.get_parameter("model").get_parameter_value().string_value
        self._precision = self.get_parameter("precision").get_parameter_value().string_value
        if self._model not in {"pillar", "voxel"}:
            raise ValueError(f"model must be pillar or voxel, got {self._model}")
        if self._precision not in {"fp32", "fp16"}:
            raise ValueError(f"precision must be fp32 or fp16, got {self._precision}")

        self._score_threshold = (
            self.get_parameter("score_threshold").get_parameter_value().double_value
        )
        self._marker_style = (
            self.get_parameter("marker_style").get_parameter_value().string_value
        )
        self._line_width = (
            self.get_parameter("marker_line_width").get_parameter_value().double_value
        )
        self._fail_soft = self.get_parameter("fail_soft").get_parameter_value().bool_value
        points_topic = self.get_parameter("points_topic").get_parameter_value().string_value
        module_name = (
            self.get_parameter("perception_module").get_parameter_value().string_value
        )

        self._predictor, self._used_stub = load_predictor(
            module_name, self._model, self._precision, self.get_logger()
        )

        self._det_pub = self.create_publisher(Detection3DArray, "detections", DETECTIONS_QOS)
        self._vel_pub = self.create_publisher(
            ObjectVelocityArray, "detections/velocity", DETECTIONS_QOS
        )
        self._marker_pub = self.create_publisher(
            MarkerArray, "detections/markers", DETECTIONS_QOS
        )
        self._metrics_pub = self.create_publisher(
            PerceptionMetrics, "perception/metrics", METRICS_QOS
        )
        self.create_subscription(
            PointCloud2, points_topic, self._on_cloud, LIDAR_QOS
        )
        self.get_logger().info(
            f"centerpoint_node ready (model={self._model}, precision={self._precision}, "
            f"score_threshold={self._score_threshold}, stub={self._used_stub}, "
            f"listening on {points_topic} with best-effort KEEP_LAST depth 1)."
        )

    def _on_cloud(self, cloud: PointCloud2) -> None:
        t0 = time.perf_counter()
        try:
            points = self._unpack(cloud)
        except ValueError as exc:
            self.get_logger().error(f"Could not unpack PointCloud2: {exc}")
            return
        t1 = time.perf_counter()

        try:
            prediction = self._predictor.predict(points)
        except Exception as exc:  # noqa: BLE001 — fail soft around the model
            if not self._fail_soft:
                raise
            self.get_logger().error(f"predict() failed ({exc}); publishing empty detections.")
            prediction = {
                "boxes": np.zeros((0, 7), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "labels": [],
                "velocity": np.zeros((0, 2), dtype=np.float32),
            }
        t2 = time.perf_counter()

        header = Header(stamp=cloud.header.stamp, frame_id="lidar_top")
        try:
            boxes, scores, labels, velocity = filter_by_score(
                prediction, self._score_threshold
            )
        except ValueError as exc:
            self.get_logger().error(f"predict() returned a malformed dict: {exc}")
            if not self._fail_soft:
                raise
            boxes = np.zeros((0, 7), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            labels = []
            velocity = np.zeros((0, 2), dtype=np.float32)

        detections = detections_msg(header, boxes, scores, labels)
        velocity_out = velocity_msg(header, velocity)
        markers = markers_msg(
            header, boxes, labels, style=self._marker_style, line_width=self._line_width
        )
        t3 = time.perf_counter()

        now = self.get_clock().now()
        end_to_end_ms = (now - Time.from_msg(cloud.header.stamp)).nanoseconds / 1.0e6
        metrics = metrics_msg(
            header=header,
            published_at=now.to_msg(),
            preprocess_ms=(t1 - t0) * 1.0e3,
            inference_ms=(t2 - t1) * 1.0e3,
            postprocess_ms=(t3 - t2) * 1.0e3,
            end_to_end_ms=end_to_end_ms,
            model=self._model,
            precision=self._precision,
        )

        self._det_pub.publish(detections)
        self._vel_pub.publish(velocity_out)
        self._marker_pub.publish(markers)
        self._metrics_pub.publish(metrics)

    def _unpack(self, cloud: PointCloud2) -> np.ndarray:
        fields = [
            (f.name, int(f.offset), int(f.datatype), int(f.count)) for f in cloud.fields
        ]
        # PointCloud2.data is already a bytes/array of uint8.
        data = bytes(cloud.data)
        return unpack_points(data, cloud.point_step, cloud.width, cloud.height, fields)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CenterPointNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
