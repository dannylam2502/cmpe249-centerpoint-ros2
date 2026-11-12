"""ROS 2 node: nuScenes-mini LIDAR_TOP → /lidar/points, plus a static TF."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster

from nuscenes_publisher.catalog import LidarFrame, list_lidar_top_frames
from nuscenes_publisher.pointcloud import (
    load_nuscenes_bin,
    make_synthetic_cloud,
    pack_points,
)

# Matches the detector subscription. Depth 1 so a slow subscriber drops
# stale clouds rather than queuing them (see TOPIC_CONTRACT.md §5).
LIDAR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)


class NuScenesPublisher(Node):
    def __init__(self) -> None:
        super().__init__("nuscenes_publisher")
        self.declare_parameter("data_root", "")
        self.declare_parameter("version", "v1.0-mini")
        self.declare_parameter("rate", 2.0)
        self.declare_parameter("loop", True)
        self.declare_parameter("keyframes_only", True)
        self.declare_parameter("stamp_mode", "publish_time")
        self.declare_parameter("frame_id", "lidar_top")
        self.declare_parameter("publish_static_tf", True)
        self.declare_parameter("tf_parent_frame", "map")
        self.declare_parameter("allow_synthetic", True)
        self.declare_parameter("channel", "LIDAR_TOP")

        self._frame_id = self.get_parameter("frame_id").get_parameter_value().string_value
        self._stamp_mode = self.get_parameter("stamp_mode").get_parameter_value().string_value
        self._loop = self.get_parameter("loop").get_parameter_value().bool_value
        self._allow_synthetic = (
            self.get_parameter("allow_synthetic").get_parameter_value().bool_value
        )
        self._index = 0
        self._tick = 0
        self._synthetic = False
        self._frames: list[LidarFrame] = []
        self._first_dataset_us: int | None = None
        self._first_ros_stamp = None

        if self.get_parameter("publish_static_tf").get_parameter_value().bool_value:
            self._tf = StaticTransformBroadcaster(self)
            self._tf.sendTransform(self._static_tf())

        self._pub = self.create_publisher(PointCloud2, "/lidar/points", LIDAR_QOS)

        data_root = self.get_parameter("data_root").get_parameter_value().string_value
        version = self.get_parameter("version").get_parameter_value().string_value
        channel = self.get_parameter("channel").get_parameter_value().string_value
        keyframes_only = self.get_parameter("keyframes_only").get_parameter_value().bool_value

        if data_root:
            try:
                self._frames = list_lidar_top_frames(
                    Path(data_root),
                    version=version,
                    channel=channel,
                    keyframes_only=keyframes_only,
                )
                self.get_logger().info(
                    f"Loaded {len(self._frames)} {channel} frames from {data_root} "
                    f"(version={version}, keyframes_only={keyframes_only})."
                )
            except (FileNotFoundError, ValueError, OSError) as exc:
                if not self._allow_synthetic:
                    raise
                self.get_logger().warning(
                    f"Could not load nuScenes data ({exc}). "
                    "Publishing a labeled SYNTHETIC cloud. "
                    "This is not nuScenes-mini."
                )
                self._synthetic = True
        elif self._allow_synthetic:
            self.get_logger().warning(
                "data_root is empty. Publishing a labeled SYNTHETIC cloud. "
                "This is not nuScenes-mini."
            )
            self._synthetic = True
        else:
            raise RuntimeError("data_root is empty and allow_synthetic is false.")

        if self._stamp_mode not in {"publish_time", "shifted", "dataset"}:
            raise ValueError(
                f"stamp_mode must be publish_time, shifted, or dataset; got {self._stamp_mode}"
            )
        if self._stamp_mode == "dataset" and self._synthetic:
            self.get_logger().warning(
                "stamp_mode=dataset is ignored for the synthetic cloud; using publish_time."
            )

        rate = self.get_parameter("rate").get_parameter_value().double_value
        if rate <= 0.0:
            raise ValueError(f"rate must be positive, got {rate}")
        period = 1.0 / rate
        self._timer = self.create_timer(period, self._on_timer)
        if self._synthetic:
            mode_note = "synthetic cloud (not nuScenes)"
        elif self.get_parameter("keyframes_only").get_parameter_value().bool_value:
            mode_note = (
                "keyframes_only=true: 2 Hz annotated LIDAR_TOP samples "
                "(default, for eval / marker alignment)"
            )
        else:
            mode_note = (
                "keyframes_only=false: all 20 Hz LIDAR_TOP sweeps "
                "(non-keyframes have no sample-level boxes)"
            )
        self.get_logger().info(
            f"Publishing /lidar/points at {rate} Hz "
            f"({mode_note}; stamp_mode={self._stamp_mode})."
        )

    def _static_tf(self) -> TransformStamped:
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = (
            self.get_parameter("tf_parent_frame").get_parameter_value().string_value
        )
        msg.child_frame_id = self._frame_id
        msg.transform.rotation.w = 1.0
        return msg

    def _on_timer(self) -> None:
        if self._synthetic:
            points = make_synthetic_cloud(self._tick)
            dataset_us = None
            source = "synthetic"
        else:
            if not self._frames:
                return
            if self._index >= len(self._frames):
                if not self._loop:
                    self.get_logger().info("Finished the last LIDAR_TOP frame; stopping.")
                    self._timer.cancel()
                    return
                self._index = 0
            frame = self._frames[self._index]
            self._index += 1
            try:
                points = load_nuscenes_bin(str(frame.path))
            except (OSError, ValueError) as exc:
                self.get_logger().error(f"Failed to read {frame.path}: {exc}")
                return
            dataset_us = frame.timestamp_us
            source = str(frame.path)

        stamp = self._make_stamp(dataset_us)
        msg = self._to_pointcloud2(points, stamp)
        self._pub.publish(msg)
        if self._tick % 25 == 0:
            self.get_logger().info(
                f"Published {points.shape[0]} points ({source}), tick={self._tick}."
            )
        self._tick += 1

    def _make_stamp(self, dataset_us: int | None):
        now = self.get_clock().now()
        mode = self._stamp_mode
        if mode == "dataset" and dataset_us is not None:
            return Time(nanoseconds=int(dataset_us) * 1000).to_msg()
        if mode == "shifted" and dataset_us is not None:
            if self._first_dataset_us is None:
                self._first_dataset_us = dataset_us
                self._first_ros_stamp = now
            elapsed_ns = (dataset_us - self._first_dataset_us) * 1000
            return Time(nanoseconds=self._first_ros_stamp.nanoseconds + elapsed_ns).to_msg()
        return now.to_msg()

    def _to_pointcloud2(self, points: np.ndarray, stamp) -> PointCloud2:
        fields_spec, data, point_step = pack_points(points)
        msg = PointCloud2()
        msg.header = Header(stamp=stamp, frame_id=self._frame_id)
        msg.height = 1
        msg.width = int(points.shape[0])
        msg.fields = [
            PointField(name=name, offset=offset, datatype=datatype, count=count)
            for name, offset, datatype, count in fields_spec
        ]
        msg.is_bigendian = False
        msg.point_step = point_step
        msg.row_step = point_step * msg.width
        msg.data = data
        msg.is_dense = True
        return msg


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NuScenesPublisher()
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
