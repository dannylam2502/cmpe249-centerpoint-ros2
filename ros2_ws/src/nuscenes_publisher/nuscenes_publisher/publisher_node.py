"""ROS 2 node: nuScenes-mini LIDAR_TOP → /lidar/points, plus a static TF."""

from __future__ import annotations

import array
import time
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

from cmpe249_msgs.msg import LidarFrameInfo
from nuscenes_publisher.catalog import LidarFrame, NuScenesCatalog
from nuscenes_publisher.pointcloud import (
    load_nuscenes_bin,
    make_synthetic_cloud,
    pack_points,
)
from nuscenes_publisher.tokens import TokenLog, token_record, tokens_path

# Matches the detector subscription. Depth 1 so a slow subscriber drops
# stale clouds rather than queuing them (see TOPIC_CONTRACT.md §5).
LIDAR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

# /lidar/frame_info is reliable so the detector can cache seq even when a
# depth-1 cloud is dropped. See TOPIC_CONTRACT.md.
FRAME_INFO_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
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
        self.declare_parameter("nsweeps", 10)
        self.declare_parameter("run_id", "")
        self.declare_parameter("tokens_output_dir", "logs")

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
        self._catalog: NuScenesCatalog | None = None
        self._nsweeps = int(self.get_parameter("nsweeps").get_parameter_value().integer_value)
        if self._nsweeps < 1:
            raise ValueError(f"nsweeps must be >= 1, got {self._nsweeps}")
        self._warned_single_sweep = False
        self._warned_stack_fail = False
        self._first_dataset_us: int | None = None
        self._first_ros_stamp = None
        self._seq = 0
        self._token_log: TokenLog | None = None
        self._run_id = ""
        self._t_first_pub: float | None = None
        self._t_last_pub: float | None = None
        self._n_pub = 0
        self._sum_stack = 0.0
        self._sum_pack = 0.0
        self._sum_assign = 0.0
        self._sum_publish = 0.0
        self._sum_total = 0.0

        if self.get_parameter("publish_static_tf").get_parameter_value().bool_value:
            self._tf = StaticTransformBroadcaster(self)
            self._tf.sendTransform(self._static_tf())

        self._pub = self.create_publisher(PointCloud2, "/lidar/points", LIDAR_QOS)
        self._info_pub = self.create_publisher(
            LidarFrameInfo, "/lidar/frame_info", FRAME_INFO_QOS
        )

        data_root = self.get_parameter("data_root").get_parameter_value().string_value
        version = self.get_parameter("version").get_parameter_value().string_value
        channel = self.get_parameter("channel").get_parameter_value().string_value
        keyframes_only = self.get_parameter("keyframes_only").get_parameter_value().bool_value

        if data_root:
            try:
                self._catalog = NuScenesCatalog(
                    Path(data_root), version=version, channel=channel
                )
                self._frames = self._catalog.list_frames(keyframes_only=keyframes_only)
                self.get_logger().info(
                    f"Loaded {len(self._frames)} {channel} frames from {data_root} "
                    f"(version={version}, keyframes_only={keyframes_only}, "
                    f"nsweeps={self._nsweeps})."
                )
                if self._nsweeps == 1:
                    self.get_logger().warning(
                        "nsweeps:=1 publishes only the current sweep "
                        "(time_lag=0). Accuracy, especially velocity, will drop "
                        "and this is not zoo-comparable."
                    )
                    self._warned_single_sweep = True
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
        self._target_hz = float(rate)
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
        if self._stamp_mode != "publish_time":
            self.get_logger().warning(
                "stamp_mode is not publish_time. The metrics contract requires "
                "header.stamp = now() at publish so tokens and "
                "sensor_to_publish_ms stay valid."
            )
        self._open_token_log()

    def _static_tf(self) -> TransformStamped:
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = (
            self.get_parameter("tf_parent_frame").get_parameter_value().string_value
        )
        msg.child_frame_id = self._frame_id
        msg.transform.rotation.w = 1.0
        return msg

    def _open_token_log(self) -> None:
        run_id = self.get_parameter("run_id").get_parameter_value().string_value.strip()
        if not run_id:
            now = self.get_clock().now().to_msg()
            run_id = f"publisher_{now.sec}_{now.nanosec}"
        self._run_id = run_id
        output_dir = self.get_parameter("tokens_output_dir").get_parameter_value().string_value
        if not output_dir:
            self.get_logger().warning("tokens_output_dir is empty; not writing a token log.")
            return
        path = tokens_path(output_dir, run_id)
        self._token_log = TokenLog(path)
        self.get_logger().info(f"Writing token map to {path}")

    def _on_timer(self) -> None:
        t_cb0 = time.perf_counter()
        sample_token = ""
        sample_data_token = ""
        is_key_frame = False
        n_real_sweeps = 0
        t_stack = 0.0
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
                t0 = time.perf_counter()
                if self._catalog is not None:
                    points, n_real_sweeps = self._catalog.stacked_points(
                        frame, self._nsweeps
                    )
                else:
                    xyzi = load_nuscenes_bin(str(frame.path))
                    lag = np.zeros((xyzi.shape[0], 1), dtype=np.float32)
                    points = np.concatenate([xyzi, lag], axis=1)
                t_stack = time.perf_counter() - t0
            except (OSError, ValueError, KeyError) as exc:
                self.get_logger().error(
                    f"Failed to stack/read sweeps for {frame.path}: {exc}"
                )
                return
            dataset_us = frame.timestamp_us
            source = str(frame.path)
            sample_token = frame.sample_token
            sample_data_token = frame.sample_data_token
            is_key_frame = frame.is_key_frame

        stamp = self._make_stamp(dataset_us)
        seq = self._seq
        self._seq += 1
        info = LidarFrameInfo()
        info.header = Header(stamp=stamp, frame_id=self._frame_id)
        info.seq = seq
        info.sample_token = sample_token
        info.sample_data_token = sample_data_token
        info.is_key_frame = is_key_frame
        info.synthetic = self._synthetic
        info.n_real_sweeps = int(n_real_sweeps)
        # Publish frame_info first so the detector cache is more likely ready.
        t0 = time.perf_counter()
        self._info_pub.publish(info)
        t_info = time.perf_counter() - t0
        t0 = time.perf_counter()
        msg, t_pack, t_assign = self._to_pointcloud2(points, stamp)
        t_msg = time.perf_counter() - t0
        t0 = time.perf_counter()
        self._pub.publish(msg)
        t_pub = time.perf_counter() - t0
        if self._token_log is not None:
            self._token_log.write(
                token_record(
                    run_id=self._run_id,
                    header_stamp_sec=int(stamp.sec),
                    header_stamp_nsec=int(stamp.nanosec),
                    sample_token=None if self._synthetic else sample_token,
                )
            )
        if self._catalog is not None and self._frames:
            if self._index < len(self._frames):
                nxt = self._frames[self._index]
            elif self._loop:
                nxt = self._frames[0]
            else:
                nxt = None
            if nxt is not None:
                self._catalog.prefetch_frame(nxt, self._nsweeps)
        t_total = time.perf_counter() - t_cb0
        now = time.perf_counter()
        if self._t_first_pub is None:
            self._t_first_pub = now
            instant_hz = 0.0
        else:
            dt = now - self._t_last_pub if self._t_last_pub else t_total
            instant_hz = (1.0 / dt) if dt > 0 else 0.0
        self._t_last_pub = now
        elapsed = now - self._t_first_pub
        # seq 0 occupies t=0; achieved rate uses published count over elapsed
        achieved_hz = (seq / elapsed) if elapsed > 0 and seq > 0 else 0.0
        self._n_pub += 1
        self._sum_stack += t_stack
        self._sum_pack += t_pack
        self._sum_assign += t_assign
        self._sum_publish += t_pub
        self._sum_total += t_total
        if self._tick < 12 or self._tick % 25 == 0:
            self.get_logger().info(
                f"Published {points.shape[0]} points ({source}), seq={seq}, "
                f"n_real_sweeps={n_real_sweeps}, tick={self._tick}, "
                f"stage_ms: stack={t_stack*1000:.1f} pack={t_pack*1000:.1f} "
                f"assign={t_assign*1000:.1f} msg_build={t_msg*1000:.1f} "
                f"publish={t_pub*1000:.1f} info={t_info*1000:.1f} "
                f"total={t_total*1000:.1f}, "
                f"instant_hz={instant_hz:.3f} achieved_hz={achieved_hz:.3f} "
                f"(target {self._target_hz:.1f})."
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

    def _to_pointcloud2(self, points: np.ndarray, stamp) -> tuple[PointCloud2, float, float]:
        t0 = time.perf_counter()
        fields_spec, data, point_step = pack_points(points)
        t_pack = time.perf_counter() - t0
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
        t1 = time.perf_counter()
        # Humble PointCloud2.data must be array.array('B'); bytes is ~450 ms.
        if not (isinstance(data, array.array) and data.typecode == "B"):
            buf = array.array("B")
            buf.frombytes(bytes(data))
            data = buf
        msg.data = data
        t_assign = time.perf_counter() - t1
        msg.is_dense = True
        return msg, t_pack, t_assign


    def _log_rate_summary(self) -> None:
        n = self._n_pub
        if n <= 0:
            return
        elapsed = 0.0
        if self._t_first_pub is not None and self._t_last_pub is not None:
            elapsed = self._t_last_pub - self._t_first_pub
        achieved = ((n - 1) / elapsed) if elapsed > 0 and n > 1 else 0.0
        mean = lambda total: (total / n) * 1000.0
        self.get_logger().info(
            f"Publisher summary: n={n} elapsed_s={elapsed:.3f} "
            f"achieved_hz={achieved:.3f} target_hz={self._target_hz:.1f} "
            f"mean_stage_ms: stack={mean(self._sum_stack):.1f} "
            f"pack={mean(self._sum_pack):.1f} assign={mean(self._sum_assign):.1f} "
            f"publish={mean(self._sum_publish):.1f} total={mean(self._sum_total):.1f}."
        )
        if achieved + 1e-3 < self._target_hz:
            self.get_logger().warning(
                f"Did not sustain target {self._target_hz:.1f} Hz; "
                f"achieved {achieved:.3f} Hz (not faked)."
            )
        else:
            self.get_logger().info(
                f"Sustained target {self._target_hz:.1f} Hz "
                f"(achieved {achieved:.3f} Hz)."
            )

    def destroy_node(self) -> None:
        try:
            self._log_rate_summary()
        except Exception:
            pass
        if self._token_log is not None:
            self._token_log.close()
            self._token_log = None
        super().destroy_node()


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
