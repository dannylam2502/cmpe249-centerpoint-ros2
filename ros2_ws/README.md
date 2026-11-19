# ros2_ws/

Owned by the ROS 2 / systems lead.

A `colcon` workspace for ROS 2 Humble. Put packages under `src/`.

Planned packages (not yet created):

- `nuscenes_publisher` (or play a recorded bag) — `/lidar/points`
- `centerpoint_node` — params `model:=pillar|voxel`, `precision:=fp32|fp16`; publishes `/detections` and `/detections/markers`
- optional `metrics_logger` — `/perception/metrics`

Launch files, an RViz config, and at least one short rosbag of a nuScenes-mini scene belong here. Rosbags and colcon `build/`, `install/`, and `log/` are gitignored.

Topic contract: root [README.md](../README.md). Branch: `feat/ros2`.
