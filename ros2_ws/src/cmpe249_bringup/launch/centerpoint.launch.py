"""Launch publisher-or-bag, detector(s), metrics_logger, static TF, and RViz."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path as FsPath

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    GroupAction,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare


def _str_eq(lhs, rhs: str):
    return PythonExpression(["'", lhs, "' == '", rhs, "'"])


def _sha256_file(path: str) -> str:
    if not path or not FsPath(path).is_file():
        return ""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _launch_setup(context, *args, **kwargs):
    source = LaunchConfiguration("source")
    bag_path = LaunchConfiguration("bag_path")
    data_root = LaunchConfiguration("data_root")
    model = LaunchConfiguration("model")
    precision = LaunchConfiguration("precision")
    score_threshold = LaunchConfiguration("score_threshold")
    rate = LaunchConfiguration("rate")
    keyframes_only = LaunchConfiguration("keyframes_only")
    allow_synthetic = LaunchConfiguration("allow_synthetic")
    use_rviz = LaunchConfiguration("rviz")
    perception_module = LaunchConfiguration("perception_module")
    use_logger = LaunchConfiguration("metrics_logger")
    output_dir = LaunchConfiguration("output_dir")
    warmup_frames = LaunchConfiguration("warmup_frames")
    sample_hz = LaunchConfiguration("sample_hz")
    machine_id = LaunchConfiguration("machine_id")
    resource_scope = LaunchConfiguration("resource_scope")
    eval_model = LaunchConfiguration("eval_model")
    checkpoint_sha256 = LaunchConfiguration("checkpoint_sha256")
    ckpt_pillar = LaunchConfiguration("ckpt_pillar")
    cfg_pillar = LaunchConfiguration("cfg_pillar")
    ckpt_voxel0075 = LaunchConfiguration("ckpt_voxel0075")
    cfg_voxel0075 = LaunchConfiguration("cfg_voxel0075")
    allow_stub = LaunchConfiguration("allow_stub")
    force_stub = LaunchConfiguration("force_stub")
    fail_soft = LaunchConfiguration("fail_soft")
    device = LaunchConfiguration("device")
    nsweeps = LaunchConfiguration("nsweeps")
    detector_python = LaunchConfiguration("detector_python")
    notes = LaunchConfiguration("notes")

    source_val = source.perform(context)
    bag_playback = source_val == "bag"
    run_id = LaunchConfiguration("run_id").perform(context).strip()
    if not run_id:
        run_id = time.strftime("run_%Y%m%dT%H%M%S")
    output_dir_val = output_dir.perform(context)
    tokens_path = f"{output_dir_val}/{run_id}_tokens.jsonl"
    eval_model_val = eval_model.perform(context).strip()
    ckpt_pillar_val = ckpt_pillar.perform(context).strip()
    cfg_pillar_val = cfg_pillar.perform(context).strip()
    ckpt_voxel0075_val = ckpt_voxel0075.perform(context).strip()
    cfg_voxel0075_val = cfg_voxel0075.perform(context).strip()
    sha_override = checkpoint_sha256.perform(context).strip()
    force_stub_val = force_stub.perform(context).strip().lower() == "true"
    allow_stub_val = allow_stub.perform(context).strip().lower() == "true"
    fail_soft_val = fail_soft.perform(context).strip().lower() == "true"
    allow_synthetic_val = allow_synthetic.perform(context).strip().lower() == "true"

    rviz_config = PathJoinSubstitution(
        [FindPackageShare("cmpe249_bringup"), "rviz", "centerpoint.rviz"]
    )

    static_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="lidar_top_static_tf",
        arguments=[
            "0", "0", "0",
            "0", "0", "0",
            "map",
            "lidar_top",
        ],
    )

    publisher = Node(
        package="nuscenes_publisher",
        executable="nuscenes_publisher",
        name="nuscenes_publisher",
        output="screen",
        parameters=[{
            "data_root": data_root,
            "rate": rate,
            "allow_synthetic": allow_synthetic,
            "publish_static_tf": False,
            "frame_id": "lidar_top",
            "tf_parent_frame": "map",
            "stamp_mode": "publish_time",
            "keyframes_only": keyframes_only,
            "nsweeps": nsweeps,
            "loop": True,
            "run_id": run_id,
            "tokens_output_dir": output_dir,
        }],
        condition=IfCondition(_str_eq(source, "publisher")),
    )

    bag_play = ExecuteProcess(
        cmd=["ros2", "bag", "play", bag_path, "--clock"],
        output="screen",
        condition=IfCondition(_str_eq(source, "bag")),
    )

    def detector(namespace: str | None, model_value: str, condition=None):
        ev = eval_model_for(model_value)
        # Run the detector with an explicit interpreter (the pcdet venv)
        # so torch/OpenPCDet come from that venv while rclpy is on PYTHONPATH
        # from a sourced Humble + workspace. An empty value keeps the
        # entry-point shebang (system python).
        py = detector_python.perform(context).strip()
        node_kwargs = {}
        if py:
            node_kwargs["prefix"] = py
        node = Node(
            package="centerpoint_ros",
            executable="centerpoint_node",
            name="centerpoint_node",
            output="screen",
            parameters=[{
                "model": model_value,
                "eval_model": ev,
                "precision": precision,
                "device": device,
                "score_threshold": score_threshold,
                "points_topic": "/lidar/points",
                "frame_info_topic": "/lidar/frame_info",
                "perception_module": perception_module,
                "allow_stub": allow_stub,
                "force_stub": force_stub,
                "fail_soft": fail_soft,
                "ckpt_pillar": ckpt_pillar,
                "cfg_pillar": cfg_pillar,
                "ckpt_voxel0075": ckpt_voxel0075,
                "cfg_voxel0075": cfg_voxel0075,
            }],
            **node_kwargs,
        )
        actions = [node] if namespace is None else [PushRosNamespace(namespace), node]
        return GroupAction(actions, condition=condition)

    def eval_model_for(ros_model: str) -> str:
        # A voxel-variant eval_model is for the voxel instance only (model:=both).
        # Never silently fall back to the bare ROS param 'voxel'.
        # voxel01 is not a runnable detector model in this launch.
        if ros_model == "pillar" and eval_model_val in {"voxel0075", "voxel01"}:
            return "pillar"
        if ros_model == "voxel" and not eval_model_val:
            return "voxel0075"
        return eval_model_val

    def paths_for(ros_model: str) -> tuple[str, str, str]:
        if ros_model == "voxel":
            path = ckpt_voxel0075_val
            cfg = cfg_voxel0075_val
        else:
            path = ckpt_pillar_val
            cfg = cfg_pillar_val
        sha = sha_override or _sha256_file(path)
        return path, cfg, sha

    def logger(logger_run_id: str, metrics_topic: str, model_value: str, condition=None):
        ev = eval_model_for(model_value)
        ckpt_path, cfg_path, sha = paths_for(model_value)
        return Node(
            package="metrics_logger",
            executable="metrics_logger",
            name="metrics_logger" if metrics_topic == "/perception/metrics" else f"metrics_logger_{model_value}",
            output="screen",
            parameters=[{
                "run_id": logger_run_id,
                "output_dir": output_dir,
                "metrics_topic": metrics_topic,
                "tokens_path": tokens_path,
                "warmup_frames": warmup_frames,
                "sample_hz": sample_hz,
                "machine_id": machine_id,
                "resource_scope": resource_scope,
                "eval_model": ev,
                "ros_model_param": model_value,
                "model": ev,
                "precision": precision,
                "ros_rate_hz": rate,
                "score_threshold": score_threshold,
                "checkpoint_sha256": sha,
                "checkpoint_path": ckpt_path,
                "cfg_path": cfg_path,
                # Initial value is force_stub only. The logger ORs in
                # per-frame PerceptionMetrics.used_stub on close, so an
                # allow_stub fallback is recorded on the bundled run.
                "used_stub": force_stub_val,
                "force_stub": force_stub_val,
                "fail_soft": fail_soft_val,
                "allow_stub": allow_stub_val,
                "allow_synthetic": allow_synthetic_val,
                "nsweeps": nsweeps,
                "notes": notes,
                "bag_playback": bag_playback,
                "topic_in": "/lidar/points",
                "topic_out": "/detections" if metrics_topic == "/perception/metrics" else f"/{model_value}/detections",
                "topic_metrics": metrics_topic,
            }],
            condition=condition,
        )

    model_is_pillar = IfCondition(_str_eq(model, "pillar"))
    model_is_voxel = IfCondition(_str_eq(model, "voxel"))
    model_is_both = IfCondition(_str_eq(model, "both"))
    log_enabled = use_logger.perform(context).lower() == "true"
    model_val = model.perform(context)

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config],
        output="screen",
        condition=IfCondition(use_rviz),
    )

    actions = [
        static_tf,
        publisher,
        bag_play,
        detector(None, "pillar", condition=model_is_pillar),
        detector(None, "voxel", condition=model_is_voxel),
        detector("pillar", "pillar", condition=model_is_both),
        detector("voxel", "voxel", condition=model_is_both),
    ]
    if log_enabled and model_val == "pillar":
        actions.append(logger(run_id, "/perception/metrics", "pillar"))
    elif log_enabled and model_val == "voxel":
        actions.append(logger(run_id, "/perception/metrics", "voxel"))
    elif log_enabled and model_val == "both":
        actions.append(logger(f"{run_id}_pillar", "/pillar/perception/metrics", "pillar"))
        actions.append(logger(f"{run_id}_voxel", "/voxel/perception/metrics", "voxel"))
    actions.append(rviz)
    return actions


def generate_launch_description() -> LaunchDescription:
    declared = [
        DeclareLaunchArgument("source", default_value="publisher",
                              description="Data source: 'publisher' or 'bag'."),
        DeclareLaunchArgument("bag_path", default_value="",
                              description="rosbag2 directory, used when source:=bag."),
        DeclareLaunchArgument("data_root", default_value="",
                              description="nuScenes-mini root (contains v1.0-mini/ and samples/)."),
        DeclareLaunchArgument("model", default_value="pillar",
                              description="ROS detector param: pillar, voxel, or both. voxel is mapped to create_predictor('voxel0075')."),
        DeclareLaunchArgument("eval_model", default_value="",
                              description="Logger/factory variant: pillar or voxel0075. Required for a voxel run. Bare 'voxel' is rejected. voxel01 is hidden until after Nov 15."),
        DeclareLaunchArgument("precision", default_value="fp32",
                              description="fp32 or fp16, forwarded to the detector and logger."),
        DeclareLaunchArgument("device", default_value="cuda",
                              description="Torch device for a real model. Stub integration uses cpu."),
        DeclareLaunchArgument("score_threshold", default_value="0.1",
                              description="Minimum hypothesis score to publish (applied after predict())."),
        DeclareLaunchArgument("ckpt_pillar", default_value="",
                              description="Explicit pillar checkpoint path (no env lookup)."),
        DeclareLaunchArgument("cfg_pillar", default_value="",
                              description="Explicit pillar config yaml path (no env lookup)."),
        DeclareLaunchArgument("ckpt_voxel0075", default_value="",
                              description="Explicit voxel0075 checkpoint path (no env lookup)."),
        DeclareLaunchArgument("cfg_voxel0075", default_value="",
                              description="Explicit voxel0075 config yaml path (no env lookup)."),
        DeclareLaunchArgument("allow_stub", default_value="false",
                              description="If true, create_predictor may return StubDetector when a real model cannot be built. Default false raises."),
        DeclareLaunchArgument("force_stub", default_value="false",
                              description="Call create_predictor('stub', device='cpu') explicitly. Synthetic boxes; not for eval."),
        DeclareLaunchArgument("fail_soft", default_value="true",
                              description="If true, predict() failures publish empty detections instead of dying. Set false for a real-model run so a load/infer error is obvious."),
        DeclareLaunchArgument("detector_python", default_value="",
                              description="If set, prefix the detector node with this interpreter (e.g. ~/.venvs/pcdet/bin/python) so torch/OpenPCDet come from that venv. Empty uses the entry-point shebang. Source Humble + the workspace first so rclpy is on PYTHONPATH (the pcdet venv is not --system-site-packages)."),
        DeclareLaunchArgument("nsweeps", default_value="10",
                              description="Sweeps stacked by the publisher (current + nsweeps-1 priors). 1 is a debug single-sweep publish."),
        DeclareLaunchArgument("rate", default_value="2.0",
                              description="Publisher rate in Hz. Use 2.0 with keyframes, 20.0 with all sweeps."),
        DeclareLaunchArgument("keyframes_only", default_value="true",
                              description="true: 2 Hz annotated LIDAR_TOP keyframes (default, eval/markers). false: all 20 Hz sweeps."),
        DeclareLaunchArgument("allow_synthetic", default_value="true",
                              description="Publish a labeled synthetic cloud if data_root is missing."),
        DeclareLaunchArgument("rviz", default_value="true",
                              description="Start RViz with the packaged config."),
        DeclareLaunchArgument("perception_module", default_value="perception",
                              description="Python import path of Cap's package (create_predictor)."),
        DeclareLaunchArgument("metrics_logger", default_value="true",
                              description="Start the JSONL metrics sidecar."),
        DeclareLaunchArgument("run_id", default_value="",
                              description="Shared run id for tokens and the profiler log. Empty -> timestamped id."),
        DeclareLaunchArgument("output_dir", default_value="logs",
                              description="Directory for <run_id>.jsonl and <run_id>_tokens.jsonl."),
        DeclareLaunchArgument("warmup_frames", default_value="10",
                              description="First N frames are logged with warmup=true and excluded from the summary."),
        DeclareLaunchArgument("sample_hz", default_value="10.0",
                              description="Resource sample rate for the sidecar."),
        DeclareLaunchArgument("machine_id", default_value="",
                              description="machine.id in the run record, e.g. msi-gp65. Empty -> hostname."),
        DeclareLaunchArgument("resource_scope", default_value="",
                              description="wsl_vm, native_linux, or other. Empty -> auto-detect. On the MSI set wsl_vm."),
        DeclareLaunchArgument("checkpoint_sha256", default_value="",
                              description="SHA-256 of the weight file actually loaded, if already known. Otherwise computed from ckpt_* when the file exists."),
        DeclareLaunchArgument("notes", default_value="",
                              description="Free-text run notes written into the profiler run record (e.g. perception git SHA)."),
    ]
    return LaunchDescription(declared + [OpaqueFunction(function=_launch_setup)])
