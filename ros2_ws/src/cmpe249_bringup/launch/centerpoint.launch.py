"""Launch publisher-or-bag, detector(s), metrics_logger, static TF, and RViz."""

from __future__ import annotations

import time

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

    source_val = source.perform(context)
    bag_playback = source_val == "bag"
    run_id = LaunchConfiguration("run_id").perform(context).strip()
    if not run_id:
        run_id = time.strftime("run_%Y%m%dT%H%M%S")
    output_dir_val = output_dir.perform(context)
    tokens_path = f"{output_dir_val}/{run_id}_tokens.jsonl"
    eval_model_val = eval_model.perform(context).strip()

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
        node = Node(
            package="centerpoint_ros",
            executable="centerpoint_node",
            name="centerpoint_node",
            output="screen",
            parameters=[{
                "model": model_value,
                "precision": precision,
                "score_threshold": score_threshold,
                "points_topic": "/lidar/points",
                "frame_info_topic": "/lidar/frame_info",
                "perception_module": perception_module,
            }],
        )
        actions = [node] if namespace is None else [PushRosNamespace(namespace), node]
        return GroupAction(actions, condition=condition)

    def eval_model_for(ros_model: str) -> str:
        # A voxel-variant eval_model is for the voxel instance only (model:=both).
        # Never silently fall back to the bare ROS param 'voxel'.
        if ros_model == "pillar" and eval_model_val in {"voxel0075", "voxel01"}:
            return "pillar"
        return eval_model_val

    def logger(logger_run_id: str, metrics_topic: str, model_value: str, condition=None):
        ev = eval_model_for(model_value)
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
                "checkpoint_sha256": checkpoint_sha256,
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
                              description="pillar, voxel, or both (detector param)."),
        DeclareLaunchArgument("eval_model", default_value="",
                              description="Required for a voxel run: voxel0075 or voxel01. Bare 'voxel' is rejected. Optional for pillar (defaults to pillar)."),
        DeclareLaunchArgument("precision", default_value="fp32",
                              description="fp32 or fp16, forwarded to the detector and logger."),
        DeclareLaunchArgument("score_threshold", default_value="0.3",
                              description="Minimum hypothesis score to publish."),
        DeclareLaunchArgument("rate", default_value="2.0",
                              description="Publisher rate in Hz. Use 2.0 with keyframes, 20.0 with all sweeps."),
        DeclareLaunchArgument("keyframes_only", default_value="true",
                              description="true: 2 Hz annotated LIDAR_TOP keyframes (default, eval/markers). false: all 20 Hz sweeps."),
        DeclareLaunchArgument("allow_synthetic", default_value="true",
                              description="Publish a labeled synthetic cloud if data_root is missing."),
        DeclareLaunchArgument("rviz", default_value="true",
                              description="Start RViz with the packaged config."),
        DeclareLaunchArgument("perception_module", default_value="centerpoint_perception",
                              description="Python import path of the perception wrapper."),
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
                              description="SHA-256 of the weight file actually loaded, if known."),
    ]
    return LaunchDescription(declared + [OpaqueFunction(function=_launch_setup)])
