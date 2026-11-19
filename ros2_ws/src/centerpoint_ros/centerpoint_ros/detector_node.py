"""Subscribe to /lidar/points, run predict(), publish detections, markers, metrics."""

from __future__ import annotations

import time
from collections import OrderedDict

from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header
import numpy as np
import rclpy

from centerpoint_ros.backend import (
    PredictorLoadError,
    load_predictor,
    resolve_predictor_model,
)
from centerpoint_ros.stub_backend import EmptyPredictor
from centerpoint_ros.cloud import unpack_for_predictor
from centerpoint_ros.conversions import (
    detections_msg,
    filter_by_score,
    markers_msg,
    metrics_msg,
    velocity_msg,
)
from centerpoint_ros.qos import DETECTIONS_QOS, FRAME_INFO_QOS, LIDAR_QOS, METRICS_QOS
from centerpoint_ros.timing import ms_from_ns_span, sensor_to_publish_ms, update_dropped_frames
from cmpe249_msgs.msg import LidarFrameInfo, ObjectVelocityArray, PerceptionMetrics
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import MarkerArray

_FRAME_INFO_CACHE = 512


class CenterPointNode(Node):
    def __init__(self) -> None:
        super().__init__("centerpoint_node")
        self.declare_parameter("model", "pillar")
        self.declare_parameter("eval_model", "")
        self.declare_parameter("precision", "fp32")
        self.declare_parameter("device", "cuda")
        self.declare_parameter("score_threshold", 0.1)
        self.declare_parameter("perception_module", "perception")
        self.declare_parameter("points_topic", "/lidar/points")
        self.declare_parameter("frame_info_topic", "/lidar/frame_info")
        self.declare_parameter("marker_style", "line_list")
        self.declare_parameter("marker_line_width", 0.08)
        self.declare_parameter("fail_soft", True)
        self.declare_parameter("allow_stub", False)
        self.declare_parameter("force_stub", False)
        self.declare_parameter("ckpt", "")
        self.declare_parameter("cfg", "")
        self.declare_parameter("ckpt_pillar", "")
        self.declare_parameter("cfg_pillar", "")
        self.declare_parameter("ckpt_voxel0075", "")
        self.declare_parameter("cfg_voxel0075", "")

        self._model = self.get_parameter("model").get_parameter_value().string_value
        self._eval_model = self.get_parameter("eval_model").get_parameter_value().string_value
        self._precision = self.get_parameter("precision").get_parameter_value().string_value
        self._device = self.get_parameter("device").get_parameter_value().string_value or "cuda"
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
        self._allow_stub = self.get_parameter("allow_stub").get_parameter_value().bool_value
        self._force_stub = self.get_parameter("force_stub").get_parameter_value().bool_value
        points_topic = self.get_parameter("points_topic").get_parameter_value().string_value
        frame_info_topic = (
            self.get_parameter("frame_info_topic").get_parameter_value().string_value
        )
        module_name = (
            self.get_parameter("perception_module").get_parameter_value().string_value
        )

        def _path(name: str) -> str | None:
            value = self.get_parameter(name).get_parameter_value().string_value.strip()
            return value or None

        self._predictor_model = resolve_predictor_model(
            self._model, self._eval_model, force_stub=self._force_stub
        )
        # Public model string on metrics: factory name (pillar|voxel0075|stub).
        self._metrics_model = self._predictor_model

        try:
            self._predictor, self._used_stub = load_predictor(
                module_name,
                ros_model=self._model,
                eval_model=self._eval_model,
                precision=self._precision,
                device=self._device,
                ckpt=_path("ckpt"),
                cfg=_path("cfg"),
                ckpt_pillar=_path("ckpt_pillar"),
                cfg_pillar=_path("cfg_pillar"),
                ckpt_voxel0075=_path("ckpt_voxel0075"),
                cfg_voxel0075=_path("cfg_voxel0075"),
                allow_stub=self._allow_stub,
                force_stub=self._force_stub,
                logger=self.get_logger(),
            )
        except PredictorLoadError as exc:
            if not self._fail_soft:
                raise
            self.get_logger().error(
                f"{exc} fail_soft:=true: publishing empty detections, not stub boxes."
            )
            self._predictor, self._used_stub = EmptyPredictor(), False

        self._warned_cloud_flags: set[str] = set()
        self._frame_info: OrderedDict[tuple[int, int], LidarFrameInfo] = OrderedDict()
        self._last_seq: int | None = None
        self._dropped_frames = 0
        self._n_cloud = 0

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
            LidarFrameInfo, frame_info_topic, self._on_frame_info, FRAME_INFO_QOS
        )
        self.create_subscription(
            PointCloud2, points_topic, self._on_cloud, LIDAR_QOS
        )
        self.get_logger().info(
            f"centerpoint_node ready (ros_model={self._model}, "
            f"predictor_model={self._predictor_model}, precision={self._precision}, "
            f"device={self._device}, score_threshold={self._score_threshold}, "
            f"allow_stub={self._allow_stub}, used_stub={self._used_stub}, "
            f"listening on {points_topic} with best-effort KEEP_LAST depth 1)."
        )

    def _on_frame_info(self, msg: LidarFrameInfo) -> None:
        key = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
        self._frame_info[key] = msg
        while len(self._frame_info) > _FRAME_INFO_CACHE:
            self._frame_info.popitem(last=False)

    def _lookup_frame_info(self, stamp) -> LidarFrameInfo | None:
        key = (int(stamp.sec), int(stamp.nanosec))
        return self._frame_info.get(key)

    def _on_cloud(self, cloud: PointCloud2) -> None:
        t_receive = time.monotonic_ns()

        t_pre_start = time.monotonic_ns()
        try:
            points = self._unpack(cloud)
        except ValueError as exc:
            self.get_logger().error(f"Could not unpack PointCloud2: {exc}")
            return
        t_pre_end = time.monotonic_ns()
        if self._n_cloud < 12:
            unpack_ms = (t_pre_end - t_pre_start) / 1e6
            self.get_logger().info(
                f"detector unpack_ms={unpack_ms:.2f} n_points={points.shape[0]} "
                f"data_type={type(cloud.data).__name__}"
            )
        self._n_cloud += 1

        t_inf_start = time.monotonic_ns()
        try:
            prediction = self._predictor.predict(points)
        except Exception as exc:  # noqa: BLE001 — fail soft around the model
            if not self._fail_soft:
                raise
            self.get_logger().error(f"predict() failed ({exc}); publishing empty detections.")
            prediction = {
                "boxes": np.zeros((0, 9), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
                "label_names": [],
            }
        t_inf_end = time.monotonic_ns()

        t_post_start = time.monotonic_ns()
        # Copy stamp and frame_id from the triggering cloud (do not hardcode).
        header = Header(stamp=cloud.header.stamp, frame_id=cloud.header.frame_id)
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
            header,
            boxes,
            labels,
            style=self._marker_style,
            line_width=self._line_width,
            velocity=velocity,
        )
        t_post_end = time.monotonic_ns()

        self._det_pub.publish(detections)
        self._vel_pub.publish(velocity_out)
        self._marker_pub.publish(markers)
        t_publish = time.monotonic_ns()

        info = self._lookup_frame_info(cloud.header.stamp)
        if info is None:
            input_seq = 0
            input_seq_valid = False
        else:
            input_seq = int(info.seq)
            input_seq_valid = True
            self._dropped_frames, self._last_seq = update_dropped_frames(
                self._last_seq, input_seq, self._dropped_frames
            )

        now = self.get_clock().now().to_msg()
        metrics = metrics_msg(
            header=header,
            t_receive_ns=t_receive,
            t_preprocess_start_ns=t_pre_start,
            t_preprocess_end_ns=t_pre_end,
            t_inference_start_ns=t_inf_start,
            t_inference_end_ns=t_inf_end,
            t_postprocess_start_ns=t_post_start,
            t_postprocess_end_ns=t_post_end,
            t_publish_ns=t_publish,
            preprocess_ms=ms_from_ns_span(t_pre_start, t_pre_end),
            inference_ms=ms_from_ns_span(t_inf_start, t_inf_end),
            postprocess_ms=ms_from_ns_span(t_post_start, t_post_end),
            e2e_ms=ms_from_ns_span(t_receive, t_publish),
            sensor_to_publish_ms=sensor_to_publish_ms(
                cloud.header.stamp.sec,
                cloud.header.stamp.nanosec,
                now.sec,
                now.nanosec,
            ),
            input_seq=input_seq,
            input_seq_valid=input_seq_valid,
            dropped_frames=self._dropped_frames,
            n_points=int(points.shape[0]),
            n_detections=int(boxes.shape[0]),
            model=self._metrics_model,
            precision=self._precision,
            used_stub=self._used_stub,
        )
        self._metrics_pub.publish(metrics)

    def _unpack(self, cloud: PointCloud2) -> np.ndarray:
        fields = [
            (f.name, int(f.offset), int(f.datatype), int(f.count)) for f in cloud.fields
        ]
        # Prefer the original buffer (typically array.array('B')); bytes()
        # would copy a multi-megabyte cloud for no benefit.
        data = cloud.data
        points, flags = unpack_for_predictor(
            data, cloud.point_step, cloud.width, cloud.height, fields
        )
        if flags["missing_intensity"] and "missing_intensity" not in self._warned_cloud_flags:
            self.get_logger().warning(
                "PointCloud2 has no intensity field; padding intensity=0."
            )
            self._warned_cloud_flags.add("missing_intensity")
        if flags["missing_time_lag"] and "missing_time_lag" not in self._warned_cloud_flags:
            self.get_logger().warning(
                "PointCloud2 has no time_lag field; padding time_lag=0. "
                "ring is never used as time_lag."
            )
            self._warned_cloud_flags.add("missing_time_lag")
        if flags["ignored_ring"] and "ignored_ring" not in self._warned_cloud_flags:
            self.get_logger().warning(
                "PointCloud2 has a ring field; it is ignored and is never "
                "passed to predict() as column 4."
            )
            self._warned_cloud_flags.add("ignored_ring")
        return points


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
