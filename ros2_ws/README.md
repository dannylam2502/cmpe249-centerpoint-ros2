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

On WSL2, prefer an **ext4** copy under the Linux filesystem, not `/mnt/d` (9p). After checking free space on `/home`, rsync only the trees the publisher needs and leave `/mnt/d` untouched:

```bash
rsync -a /mnt/d/datasets/nuscenes/samples/LIDAR_TOP/ /home/quoc/data/nuscenes/samples/LIDAR_TOP/
rsync -a /mnt/d/datasets/nuscenes/sweeps/LIDAR_TOP/  /home/quoc/data/nuscenes/sweeps/LIDAR_TOP/
rsync -a /mnt/d/datasets/nuscenes/v1.0-mini/         /home/quoc/data/nuscenes/v1.0-mini/
```

Then pass `data_root:=/home/quoc/data/nuscenes`.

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
| `model` | `pillar` | ROS param: `pillar`, `voxel`, or `both`. `voxel` is mapped to `create_predictor('voxel0075')`. |
| `precision` | `fp32` | `fp32` or `fp16` |
| `score_threshold` | `0.1` | applied after `predict()` (official yaml `SCORE_THRESH`) |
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
| `eval_model` | (pillar / voxel0075) | Logger + factory variant: `pillar` or `voxel0075`. Required sense for a voxel run; bare `voxel` is rejected. `voxel01` is hidden until after Nov 15. |
| `ckpt_pillar` / `cfg_pillar` | `''` | Explicit pillar checkpoint and config (no env lookup) |
| `ckpt_voxel0075` / `cfg_voxel0075` | `''` | Explicit voxel0075 checkpoint and config (no env lookup) |
| `allow_stub` | `false` | Factory may return `StubDetector` if a real model cannot be built |
| `force_stub` | `false` | Call `create_predictor('stub', device='cpu')` explicitly (synthetic) |
| `fail_soft` | `true` | If true, `predict()` failures publish empty detections. Set `false` for a real-model run. |
| `detector_python` | `''` | If set, prefix the detector with this interpreter (the pcdet venv). Empty uses the entry-point shebang. |
| `nsweeps` | `10` | Sweeps stacked by the publisher into one PointCloud2 |
| `device` | `cuda` | Real model device; stub integration uses `cpu` |
| `perception_module` | `perception` | Import path of Cap's package |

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

The detector ROS param stays `pillar|voxel`. The node calls `create_predictor('pillar' | 'voxel0075' | 'stub')` — never bare `'voxel'`. Run-metadata `model` must be `pillar` or `voxel0075` from `eval_model` (`voxel01` is not a runnable detector in this launch). For a voxel run, `eval_model:=voxel0075` is **required** for the logger; a missing or bare `voxel` eval_model makes `metrics_logger` refuse to start. `ros_model_param` records the ROS param. The sidecar also records `checkpoint_path`, SHA-256 of that file, `cfg_path`, `nsweeps`, the launched `fail_soft` / `allow_stub` / `allow_synthetic` / `force_stub` flags, and `used_stub`. `used_stub` starts from `force_stub` and is written back on close if any frame actually used the stub.

The publisher stacks 10 sweeps by default (`x,y,z,intensity,time_lag` in the current LIDAR_TOP frame, ring dropped). Use `nsweeps:=1` only as a debug single-sweep publish.

## What the stub publishes

Stub boxes are used only when you ask for them: `force_stub:=true` calls `create_predictor('stub', device='cpu')`, or `allow_stub:=true` lets the factory fall back if a real model cannot be built. Import failure with `allow_stub:=false` is an error (or, with `fail_soft`, empty arrays). The node never silently substitutes stub boxes. `PerceptionMetrics.used_stub` is set so the sidecar can mark the run synthetic. Do not put those boxes in an eval table.

Bring-up example (no GPU, no checkpoint):

```bash
ros2 launch cmpe249_bringup centerpoint.launch.py \
  data_root:=/path/to/nuscenes-mini \
  force_stub:=true \
  device:=cpu \
  rviz:=true
```

## Perception hookup

On the MSI, use **Cap's tree read-only** at `~/cmpe249/perception` (`feat/perception` `9d339dd`). Do not edit that tree, and do not put `ros2_ws/third_party/perception` on `PYTHONPATH` (that copy is stale, at `6e97e3d`). The pcdet venv already has Cap's package installed editable from `~/cmpe249/perception`.

The pcdet venv (`~/.venvs/pcdet`) is **not** `--system-site-packages`, so bare `venv/bin/python` cannot import `rclpy`. Source Humble and this workspace first; `PYTHONPATH` then carries `rclpy`, `sensor_msgs`, `vision_msgs`, and the workspace packages into the venv interpreter. `torch` / OpenPCDet stay in the venv. Do not `pip install` into system Python. The official pillar config uses `NMS_TYPE: nms_gpu`, so a `device:=cpu` smoke of the real weights is not valid and is not used.

Pass Cap's cfg/ckpt with the explicit launch args (no env lookup). The pillar weights live at `/mnt/d/cmpe249/checkpoints/cbgs_dyn_pp_centerpoint.pth` (also via `~/cmpe249/checkpoints`). SHA-256, verified on the MSI against `SHA256SUMS` on 2026-11-12 (America/Los_Angeles), is `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a`. The 24 MiB file was left on `/mnt/d`; it was not copied to ext4.

The wrapper (run only when the 2070 is free; Cap's offline ~74 ms/frame is *their* number, not ours):

```bash
bash /home/quoc/cmpe249/ros2_ws/tools/run_pillar_fp32.sh
bash /home/quoc/cmpe249/ros2_ws/tools/run_voxel0075_fp32.sh
```

Both scripts pass `fail_soft:=false` and `allow_synthetic:=false`, and default the checkpoint to the `/mnt/d/cmpe249/checkpoints/` path used by the official Nov 17 MSI logged runs (`cbgs_dyn_pp_centerpoint.pth` and `cbgs_voxel0075_res3d_centerpoint.pth`). Launch defaults are unchanged.

Equivalent `ros2 launch` (after `source /opt/ros/humble/setup.bash` and `source install/setup.bash`, with no `third_party/perception` on `PYTHONPATH`):

```bash
ros2 launch cmpe249_bringup centerpoint.launch.py \
  data_root:=/home/quoc/data/nuscenes \
  model:=pillar \
  eval_model:=pillar \
  precision:=fp32 \
  device:=cuda \
  force_stub:=false \
  allow_stub:=false \
  fail_soft:=false \
  allow_synthetic:=false \
  keyframes_only:=true \
  rate:=2.0 \
  nsweeps:=10 \
  ckpt_pillar:=/home/quoc/cmpe249/checkpoints/cbgs_dyn_pp_centerpoint.pth \
  cfg_pillar:=/home/quoc/cmpe249/perception/perception/configs/cbgs_dyn_pp_centerpoint.yaml \
  checkpoint_sha256:=955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a \
  detector_python:=/home/quoc/.venvs/pcdet/bin/python \
  perception_module:=perception \
  rviz:=true \
  metrics_logger:=true \
  warmup_frames:=10 \
  sample_hz:=10.0 \
  machine_id:=msi-gp65 \
  resource_scope:=wsl_vm \
  run_id:=msi_pillar_fp32_prelim \
  output_dir:=/home/quoc/cmpe249/ros2_ws/logs
```

For the voxel 0.075 model, prefer `tools/run_voxel0075_fp32.sh`, or launch with `model:=voxel`, `eval_model:=voxel0075`, `ckpt_voxel0075:=...`, and `cfg_voxel0075:=...`.

## Windows screenshot of RViz

Do not install screenshot tools in WSL. From Windows PowerShell, capture the primary screen (RViz via WSLg must be visible there):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\Users\tklqd\cmpe249-transfer\capture_screen.ps1 -OutPath C:\Users\tklqd\cmpe249-transfer\rviz_pillar_<time>.png
```

The script lives in `tools/capture_screen.ps1`. It finds the window whose title matches `rviz` (WSLg may host it as `msrdc`), restores it, and captures that window's rectangle — including a non-primary monitor. A primary-screen grab can miss RViz entirely. Copy the PNG onto the box with CopyToBox as `ros2_ws/docs/rviz_pillar_<time>.png`. Close the RViz window before SIGINT of the launch (upstream rviz2 SIGINT core dump).

## Publisher rate and per-stage timing

The publisher logs `stage_ms` (`stack`, `pack`, `assign`, `publish`, `total`) and `achieved_hz` versus the requested `rate` on the first 12 frames and every 25th frame after that, plus a shutdown summary. It will not claim to hold 2 Hz keyframes (or 20 Hz all-sweeps) if the callback is slower than the timer; if the target is missed, a warning records the measured rate.

Humble's generated `sensor_msgs/PointCloud2.data` setter only short-circuits for `array.array('B')`. Assigning `bytes` walks every element under `__debug__` (~450–650 ms for a ~5.4 MiB 10-sweep cloud) and was the main reason a 2 Hz timer could not be held. The publisher packs a C-contiguous `(N, 5)` float32 array into `array.array('B')` and assigns that.

## RViz SIGINT core dump (upstream)

Stopping RViz with SIGINT (`Ctrl-C` on a launch that includes `rviz2`, or `timeout -s INT`) can print `failed to create guard condition: the given context is not valid, at ./src/rcl/guard_condition.c` and then core-dump. This comes from upstream Humble `rviz2` / `rclcpp` context teardown, not from `cmpe249_bringup` or our nodes. Close the RViz window first, or stop RViz separately, if you want to avoid the dump. The launch file does not try to paper over it.
