"""Launch publisher-or-bag, one or two CenterPoint nodes, static TF, and RViz."""

from __future__ import annotations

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
                "perception_module": perception_module,
            }],
        )
        actions = [node] if namespace is None else [PushRosNamespace(namespace), node]
        return GroupAction(actions, condition=condition)

    model_is_pillar = IfCondition(_str_eq(model, "pillar"))
    model_is_voxel = IfCondition(_str_eq(model, "voxel"))
    model_is_both = IfCondition(_str_eq(model, "both"))

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config],
        output="screen",
        condition=IfCondition(use_rviz),
    )

    return [
        static_tf,
        publisher,
        bag_play,
        detector(None, "pillar", condition=model_is_pillar),
        detector(None, "voxel", condition=model_is_voxel),
        detector("pillar", "pillar", condition=model_is_both),
        detector("voxel", "voxel", condition=model_is_both),
        rviz,
    ]


def generate_launch_description() -> LaunchDescription:
    declared = [
        DeclareLaunchArgument("source", default_value="publisher",
                              description="Data source: 'publisher' or 'bag'."),
        DeclareLaunchArgument("bag_path", default_value="",
                              description="rosbag2 directory, used when source:=bag."),
        DeclareLaunchArgument("data_root", default_value="",
                              description="nuScenes-mini root (contains v1.0-mini/ and samples/)."),
        DeclareLaunchArgument("model", default_value="pillar",
                              description="pillar, voxel, or both."),
        DeclareLaunchArgument("precision", default_value="fp32",
                              description="fp32 or fp16, forwarded to the detector."),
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
    ]
    return LaunchDescription(declared + [OpaqueFunction(function=_launch_setup)])
