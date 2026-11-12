# ros2_ws — CMPE-249 CenterPoint + ROS 2 Humble

Box-side draft of the ROS 2 workspace: topic contract, three ament packages, a small custom-message package, and a launch/RViz skeleton.

**Status:** draft for the Nov 14 topic-contract freeze. The detector backend is a **stub** until perception's module is importable. This tree was authored on the shared box (Debian 13, no `/opt/ros`). Ubuntu 22.04 + Humble is being installed on the MSI; **do not install ROS on this box**. Syntax was checked with `python3 -m py_compile` and a few numpy geometry / pack-unpack tests. It has **not** been built with `colcon` or run under Humble. No latency or accuracy numbers are included.

Branch: `feat/ros2`. Do not push until this is copied into the team repo and `user.email` is a GitHub-recognized address.

The topic contract lives in [`TOPIC_CONTRACT.md`](TOPIC_CONTRACT.md). Read that before changing a topic, field, or `predict()` signature.

## Packages

```
ros2_ws/
  TOPIC_CONTRACT.md
  src/
    cmpe249_msgs/          # PerceptionMetrics, LidarFrameInfo, ObjectVelocityArray
    cmpe249_bringup/       # centerpoint.launch.py + RViz config
    nuscenes_publisher/    # LIDAR_TOP → /lidar/points + /lidar/frame_info + tokens JSONL
    centerpoint_ros/       # detector node (stub or perception.predict)
    metrics_logger/        # sidecar: /perception/metrics + 10 Hz resources → v1 JSONL
```

## Prerequisites (on the MSI, WSL2 Ubuntu 22.04)

Humble is being installed on the MSI. Build and run there, not on the shared box.

```bash
# If Humble desktop is not already present:
# sudo apt update
# sudo apt install -y ros-humble-desktop ros-humble-vision-msgs python3-colcon-common-extensions python3-numpy python3-psutil

# Optional: devkit reader, and GPU sampling in the sidecar
# pip install nuscenes-devkit pynvml
```

Source Humble in every terminal:

```bash
source /opt/ros/humble/setup.bash
```

nuScenes-mini should sit at a path you pass as `data_root` (the directory that contains `v1.0-mini/` and `samples/LIDAR_TOP/`). Do not commit the dataset.

## Build

```bash
cd /path/to/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Build `cmpe249_msgs` with the rest; the detector depends on the generated messages.

## Run

Publisher + one detector (pillar, FP32 stub) + RViz:

```bash
ros2 launch cmpe249_bringup centerpoint.launch.py \
  data_root:=/path/to/nuscenes-mini
```

Useful launch arguments:

| Argument | Default | Values |
|---|---|---|
| `source` | `publisher` | `publisher` or `bag` |
| `bag_path` | `''` | path to a rosbag2 directory, used when `source:=bag` |
| `data_root` | `''` | nuScenes-mini root; if empty and `allow_synthetic:=true`, a labeled synthetic cloud is published |
| `model` | `pillar` | `pillar`, `voxel`, or `both` (two namespaced detectors) |
| `precision` | `fp32` | `fp32` or `fp16` |
| `score_threshold` | `0.3` | passed to the detector node |
| `rate` | `2.0` | publisher rate in Hz (`2.0` matches keyframes; use `20.0` with all sweeps) |
| `keyframes_only` | `true` | `true`: 2 Hz annotated keyframes (default, for eval / marker alignment). `false`: all 20 Hz LIDAR_TOP sweeps |
| `rviz` | `true` | start RViz with `rviz/centerpoint.rviz` |
| `allow_synthetic` | `true` | allow a synthetic cloud when mini is absent |
| `metrics_logger` | `true` | start the JSONL sidecar |
| `run_id` | auto | shared id for tokens and profiler logs |
| `output_dir` | `logs` | log directory |
| `warmup_frames` | `10` | first N frames flagged warmup |
| `sample_hz` | `10.0` | resource sample rate |
| `machine_id` | hostname | e.g. `msi-gp65` |
| `resource_scope` | auto | `wsl_vm` on the MSI |
| `eval_model` | (pillar default) | Required for a voxel run: `voxel0075` or `voxel01`. Bare `voxel` is rejected. |

All 20 Hz LIDAR_TOP sweeps instead of keyframes (no sample-level boxes on non-keyframes):

```bash
ros2 launch cmpe249_bringup centerpoint.launch.py \
  data_root:=/path/to/nuscenes-mini \
  keyframes_only:=false \
  rate:=20.0
```

Both models at once (topics under `/pillar` and `/voxel`, shared `/lidar/points`):

```bash
ros2 launch cmpe249_bringup centerpoint.launch.py \
  data_root:=/path/to/nuscenes-mini \
  model:=both
```

Play a bag instead of the publisher (record one on the MSI once the publisher works):

```bash
# record (example)
ros2 bag record /lidar/points /tf_static -o bags/mini_scene

# play through the same launch file
ros2 launch cmpe249_bringup centerpoint.launch.py \
  source:=bag \
  bag_path:=/path/to/bags/mini_scene
```

Standalone nodes (after `source install/setup.bash`):

```bash
ros2 run nuscenes_publisher nuscenes_publisher --ros-args -p data_root:=/path/to/nuscenes-mini
ros2 run centerpoint_ros centerpoint_node --ros-args -p model:=pillar -p precision:=fp32
```

Profiler logs follow Ricku's `LOGGING_SCHEMA.md` v1 (`schema_version` `"1.0"`). The launch file starts `metrics_logger` by default and shares a `run_id` with the publisher.

```bash
ros2 launch cmpe249_bringup centerpoint.launch.py \
  data_root:=/path/to/nuscenes-mini \
  run_id:=msi_pillar_fp32_demo \
  machine_id:=msi-gp65 \
  resource_scope:=wsl_vm \
  eval_model:=pillar \
  warmup_frames:=10 \
  sample_hz:=10.0
```

Outputs under `output_dir` (default `logs/`):

- `<run_id>.jsonl` — run record first, then `frame` and `resource` lines, `summary` last
- `<run_id>.json` — bundled document written on shutdown (same schema)
- `<run_id>_tokens.jsonl` — `{record_type: token_map, run_id, header_stamp_sec, header_stamp_nsec, sample_token}` joined on exact `(sec, nsec)`

On the MSI, set `resource_scope:=wsl_vm`. CPU and host RAM figures describe the **WSL VM, not Windows**. `gpu_mem_mib` from NVML is device-wide; the table uses peak minus `gpu_mem_baseline_mib` (idle sample in run metadata). Missing sensors are JSON `null`, never a placeholder 0.

Bag playback (`source:=bag`) sets `bag_playback` so `sensor_to_publish_ms` is JSON `null`. Node-internal `e2e_ms` is still logged.

The detector ROS param stays `pillar|voxel`. Run-metadata `model` must be `pillar`, `voxel0075`, or `voxel01` from `eval_model`. For a voxel run, `eval_model:=voxel0075` or `eval_model:=voxel01` is **required**; a missing or bare `voxel` eval_model makes `metrics_logger` refuse to start. `ros_model_param` records the ROS param (`pillar` or `voxel`) for consistency.

## What the stub publishes

If `centerpoint_perception` (or whatever you set in `perception_module`) cannot be imported, the detector logs a warning and returns a few fixed synthetic boxes in `lidar_top` with zero velocity. That is only for bringing up launch + RViz. Do not treat those boxes as CenterPoint output and do not put them in an eval table.

## Perception hookup

Cap's module should expose `create_predictor(model, precision, **kwargs)` and `predictor.predict(points)` as specified in the contract. Then either install that module into the same Humble environment or set:

```bash
ros2 launch cmpe249_bringup centerpoint.launch.py perception_module:=your.module.path
```

(`perception_module` is a node parameter; it can be added to the launch file when the name is frozen.)
