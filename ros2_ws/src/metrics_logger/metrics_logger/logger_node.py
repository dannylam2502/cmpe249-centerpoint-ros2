"""Sidecar: subscribe /perception/metrics, sample resources, write v1 JSONL."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from cmpe249_msgs.msg import PerceptionMetrics
from metrics_logger.gitinfo import read_git
from metrics_logger.resources import ResourceSampler, WSL_SCOPE_NOTE, find_detector_pid
from metrics_logger.models import resolve_run_model
from metrics_logger.tokens import load_token_index, lookup_sample_token
from metrics_logger.checksum import sha256_file
from metrics_logger.writer import (
    CLOCK,
    JsonlRunWriter,
    SCHEMA_VERSION,
    STUB_RUN_NOTE,
    frame_record,
    resource_record,
)

METRICS_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


class MetricsLogger(Node):
    def __init__(self) -> None:
        super().__init__("metrics_logger")
        self.declare_parameter("run_id", "")
        self.declare_parameter("output_dir", "logs")
        self.declare_parameter("metrics_topic", "/perception/metrics")
        self.declare_parameter("tokens_path", "")
        self.declare_parameter("warmup_frames", 10)
        self.declare_parameter("sample_hz", 10.0)
        self.declare_parameter("detector_pid", 0)
        self.declare_parameter("detector_process_name", "centerpoint_node")
        self.declare_parameter("machine_id", "")
        self.declare_parameter("resource_scope", "")
        self.declare_parameter("model", "")
        self.declare_parameter("eval_model", "")
        self.declare_parameter("ros_model_param", "")
        self.declare_parameter("precision", "")
        self.declare_parameter("ros_rate_hz", float("nan"))
        self.declare_parameter("score_threshold", float("nan"))
        self.declare_parameter("checkpoint_sha256", "")
        self.declare_parameter("checkpoint_path", "")
        self.declare_parameter("cfg_path", "")
        self.declare_parameter("used_stub", False)
        self.declare_parameter("force_stub", False)
        self.declare_parameter("fail_soft", True)
        self.declare_parameter("allow_stub", False)
        self.declare_parameter("allow_synthetic", True)
        self.declare_parameter("nsweeps", 10)
        self.declare_parameter("bag_playback", False)
        self.declare_parameter("topic_in", "/lidar/points")
        self.declare_parameter("topic_out", "/detections")
        self.declare_parameter("git_dir", "")
        self.declare_parameter("notes", "")
        self.declare_parameter("gpu_index", 0)

        metrics_topic = self.get_parameter("metrics_topic").get_parameter_value().string_value
        self._bag_playback = self.get_parameter("bag_playback").get_parameter_value().bool_value
        self._warmup_frames = int(
            self.get_parameter("warmup_frames").get_parameter_value().integer_value
        )
        sample_hz = float(self.get_parameter("sample_hz").get_parameter_value().double_value)
        if sample_hz <= 0.0:
            raise ValueError(f"sample_hz must be positive, got {sample_hz}")
        self._sample_hz = sample_hz

        pid_param = int(self.get_parameter("detector_pid").get_parameter_value().integer_value)
        proc_name = self.get_parameter("detector_process_name").get_parameter_value().string_value
        detector_pid = pid_param if pid_param > 0 else find_detector_pid(proc_name)
        if detector_pid is None:
            self.get_logger().warning(
                f"Could not find detector process '{proc_name}'. "
                "cpu_process_percent and host_ram_process_mib will be null."
            )
        self._sampler = ResourceSampler(
            detector_pid=detector_pid,
            gpu_index=int(self.get_parameter("gpu_index").get_parameter_value().integer_value),
        )
        # Idle baseline before the run (device-wide on WSL).
        baseline = self._sampler.gpu_mem_baseline_mib()

        run_id = self.get_parameter("run_id").get_parameter_value().string_value.strip()
        if not run_id:
            now = _utc_now().replace(":", "").replace("-", "")
            run_id = f"run_{now}"
        self._run_id = run_id

        output_dir = Path(self.get_parameter("output_dir").get_parameter_value().string_value)
        output_dir.mkdir(parents=True, exist_ok=True)
        tokens_path = self.get_parameter("tokens_path").get_parameter_value().string_value.strip()
        if not tokens_path:
            tokens_path = str(output_dir / f"{run_id}_tokens.jsonl")
        self._tokens_path = Path(tokens_path)
        self._token_index = load_token_index(self._tokens_path)

        machine_id = self.get_parameter("machine_id").get_parameter_value().string_value.strip()
        scope = self.get_parameter("resource_scope").get_parameter_value().string_value.strip()
        machine = self._sampler.machine_info(
            machine_id=machine_id or None,
            resource_scope=scope or None,
        )
        git_dir = self.get_parameter("git_dir").get_parameter_value().string_value.strip()
        git_commit, git_dirty = read_git(git_dir or Path.cwd())

        eval_model = self.get_parameter("eval_model").get_parameter_value().string_value.strip()
        if not eval_model:
            eval_model = self.get_parameter("model").get_parameter_value().string_value.strip()
        ros_model_param = (
            self.get_parameter("ros_model_param").get_parameter_value().string_value.strip()
        )
        model, ros_model_param = resolve_run_model(eval_model, ros_model_param)
        precision = self.get_parameter("precision").get_parameter_value().string_value.strip()
        self._model_param = model
        self._ros_model_param = ros_model_param
        self._precision_param = precision
        ros_rate = self.get_parameter("ros_rate_hz").get_parameter_value().double_value
        score = self.get_parameter("score_threshold").get_parameter_value().double_value
        ckpt = self.get_parameter("checkpoint_sha256").get_parameter_value().string_value.strip()
        ckpt_path = self.get_parameter("checkpoint_path").get_parameter_value().string_value.strip()
        cfg_path = self.get_parameter("cfg_path").get_parameter_value().string_value.strip()
        if not ckpt and ckpt_path:
            computed = sha256_file(ckpt_path)
            if computed:
                ckpt = computed
        used_stub = self.get_parameter("used_stub").get_parameter_value().bool_value
        self._used_stub_seen = bool(used_stub)
        force_stub = self.get_parameter("force_stub").get_parameter_value().bool_value
        fail_soft = self.get_parameter("fail_soft").get_parameter_value().bool_value
        allow_stub = self.get_parameter("allow_stub").get_parameter_value().bool_value
        allow_synthetic = self.get_parameter("allow_synthetic").get_parameter_value().bool_value
        nsweeps_param = int(self.get_parameter("nsweeps").get_parameter_value().integer_value)
        notes = self.get_parameter("notes").get_parameter_value().string_value
        if used_stub:
            notes = f"{notes}; {STUB_RUN_NOTE}" if notes else STUB_RUN_NOTE

        started = _utc_now()
        run_meta = {
            "schema_version": SCHEMA_VERSION,
            "record_type": "run",
            "run_id": run_id,
            "model": model,
            "ros_model_param": ros_model_param,
            "precision": precision or "fp32",
            "machine": machine,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "config": {
                "score_threshold": None if _is_nan(score) else float(score),
                "nsweeps": nsweeps_param,
                "point_cloud_range": None,
                "launch_file": "cmpe249_bringup/launch/centerpoint.launch.py",
                "node_name": "centerpoint_node",
                "fail_soft": bool(fail_soft),
                "allow_stub": bool(allow_stub),
                "allow_synthetic": bool(allow_synthetic),
                "force_stub": bool(force_stub),
            },
            "checkpoint_sha256": ckpt or None,
            "checkpoint_path": ckpt_path or None,
            "cfg_path": cfg_path or None,
            "used_stub": bool(used_stub),
            "fail_soft": bool(fail_soft),
            "allow_stub": bool(allow_stub),
            "allow_synthetic": bool(allow_synthetic),
            "force_stub": bool(force_stub),
            "ros_rate_hz": None if _is_nan(ros_rate) else float(ros_rate),
            "warmup_frames_excluded": self._warmup_frames,
            "batch_size": 1,
            "dropped_frames": None,
            "gpu_mem_baseline_mib": baseline,
            "resource_sample_hz": sample_hz,
            "topic_in": self.get_parameter("topic_in").get_parameter_value().string_value,
            "topic_out": self.get_parameter("topic_out").get_parameter_value().string_value,
            "topic_metrics": metrics_topic,
            "tokens_path": str(self._tokens_path),
            "clock": dict(CLOCK),
            "tools": self._sampler.tools_block(sample_hz, metrics_topic),
            "started_at": started,
            "finished_at": None,
            "notes": notes or None,
        }
        log_path = output_dir / f"{run_id}.jsonl"
        self._writer = JsonlRunWriter(log_path, run_meta)
        self._frame_index = 0
        self._last_dropped: int | None = None
        self._closed = False

        self.create_subscription(
            PerceptionMetrics, metrics_topic, self._on_metrics, METRICS_QOS
        )
        period = 1.0 / sample_hz
        self._timer = self.create_timer(period, self._on_resource_timer)
        self.get_logger().info(
            f"metrics_logger writing {log_path} (schema {SCHEMA_VERSION}, "
            f"sample_hz={sample_hz}, warmup_frames={self._warmup_frames}, "
            f"bag_playback={self._bag_playback}, tokens={self._tokens_path})."
        )
        if machine.get("resource_scope") == "wsl_vm":
            self.get_logger().info(WSL_SCOPE_NOTE)

    def _on_metrics(self, msg: PerceptionMetrics) -> None:
        if self._closed:
            return
        # If the detector PID was found late, try once more before the first frames.
        if self._sampler.detector_pid is None:
            name = self.get_parameter("detector_process_name").get_parameter_value().string_value
            pid = find_detector_pid(name)
            if pid is not None:
                self._sampler.set_detector_pid(pid)

        header_sec = int(msg.header.stamp.sec)
        header_nsec = int(msg.header.stamp.nanosec)
        sample_token = lookup_sample_token(
            self._token_index, header_sec, header_nsec, frame_run_id=self._run_id
        )
        if sample_token is None and self._tokens_path.is_file():
            self._token_index = load_token_index(self._tokens_path)
            sample_token = lookup_sample_token(
                self._token_index, header_sec, header_nsec, frame_run_id=self._run_id
            )

        input_seq = int(msg.input_seq) if msg.input_seq_valid else None
        if msg.input_seq_valid:
            self._last_dropped = int(msg.dropped_frames)

        rec = frame_record(
            run_id=self._run_id,
            frame_index=self._frame_index,
            warmup=self._frame_index < self._warmup_frames,
            t_receive_ns=int(msg.t_receive_ns),
            t_preprocess_start_ns=int(msg.t_preprocess_start_ns),
            t_preprocess_end_ns=int(msg.t_preprocess_end_ns),
            t_inference_start_ns=int(msg.t_inference_start_ns),
            t_inference_end_ns=int(msg.t_inference_end_ns),
            t_postprocess_start_ns=int(msg.t_postprocess_start_ns),
            t_postprocess_end_ns=int(msg.t_postprocess_end_ns),
            t_publish_ns=int(msg.t_publish_ns),
            e2e_ms=float(msg.e2e_ms),
            preprocess_ms=float(msg.preprocess_ms),
            inference_ms=float(msg.inference_ms),
            postprocess_ms=float(msg.postprocess_ms),
            n_points=int(msg.n_points),
            n_detections=int(msg.n_detections),
            sample_token=sample_token,
            sensor_to_publish_ms=float(msg.sensor_to_publish_ms),
            input_seq=input_seq,
            header_stamp_sec=header_sec,
            header_stamp_nsec=header_nsec,
            bag_playback=self._bag_playback,
            used_stub=bool(getattr(msg, "used_stub", False)),
        )
        if getattr(msg, "used_stub", False):
            self._used_stub_seen = True
        self._writer.write_frame(rec)
        self._frame_index += 1

    def _on_resource_timer(self) -> None:
        if self._closed:
            return
        sample = self._sampler.sample()
        rec = resource_record(
            run_id=self._run_id,
            t_wall=_utc_now(),
            t_mono_ns=time.monotonic_ns(),
            cpu_process_percent=sample["cpu_process_percent"],
            cpu_system_percent=sample["cpu_system_percent"],
            host_ram_process_mib=sample["host_ram_process_mib"],
            host_ram_system_used_mib=sample["host_ram_system_used_mib"],
            gpu_util_percent=sample["gpu_util_percent"],
            gpu_mem_mib=sample["gpu_mem_mib"],
            tool=sample["tool"],
            gpu_index=sample["gpu_index"],
            gpu_temp_c=sample["gpu_temp_c"],
            gpu_clock_mhz=sample["gpu_clock_mhz"],
        )
        self._writer.write_resource(rec)

    def close_log(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Write back per-frame used_stub so an allow_stub fallback is visible
        # on the bundled run / summary, not only on individual frames.
        self._writer.close(
            finished_at=_utc_now(),
            dropped_frames=self._last_dropped,
            used_stub=self._used_stub_seen,
        )
        self.get_logger().info(f"Closed metrics log {self._writer.path}")

    def destroy_node(self) -> None:
        self.close_log()
        super().destroy_node()


def _is_nan(value: float) -> bool:
    return value != value


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MetricsLogger()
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
