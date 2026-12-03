
# Real-Time 3D Object Detection for Autonomous Driving Using CenterPoint and ROS 2

SJSU CMPE-249 Intelligent Autonomous Systems (Fall 2026), Prof. Kaikai Liu. Team 09, Option 1: apply and evaluate a pretrained model, no training.

**Author:** Quoc Dung Lam, San José State University.

- Paper: `paper/` (final PDF: [Google Drive](https://drive.google.com/drive/folders/1ag2YXxc8Isg3RoDoALRTblQgMya3yP-k?usp=drive_link))
- 2-minute demo video: [Google Drive](https://drive.google.com/drive/folders/1ag2YXxc8Isg3RoDoALRTblQgMya3yP-k?usp=drive_link)
- Slides (Nov 19 talk): [Google Drive](https://docs.google.com/presentation/d/1fZ1A1QmSI7M_2m_7MPSiUZEnE02rB5CXDtdORP-Fx88/edit?usp=drive_link)

## Summary

A pretrained OpenPCDet CenterPoint detector runs inside a ROS 2 Humble pipeline. A nuScenes LiDAR sweep is published as `sensor_msgs/PointCloud2`, the CenterPoint node outputs 3D boxes as `vision_msgs/Detection3DArray`, and RViz draws them as markers. We compare CenterPoint-PointPillar with CenterPoint-Voxel 0.075 on accuracy (official nuScenes `DetectionEval`) and on system cost (offline and in-ROS latency, GPU memory) on one RTX 2070 laptop GPU.

## Results

All runs on an MSI GP65 (RTX 2070 8 GB, 32 GB RAM), WSL2 Ubuntu 22.04, batch size 1 unless noted.

**Accuracy, nuScenes v1.0-trainval full val (6,019 samples), official DetectionEval, FP32**

| Model | mAP | NDS | mATE | mASE | mAOE | mAVE | mAAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| CenterPoint-Pillar | 0.5003 | 0.6070 | 0.3113 | 0.2604 | 0.4292 | 0.2390 | 0.1914 |
| CenterPoint-Voxel 0.075 | 0.5923 | 0.6648 | 0.2880 | 0.2543 | 0.3729 | 0.2154 | 0.1824 |

Both reproduce the published OpenPCDet zoo numbers (50.03 / 60.70 and 59.22 / 66.48). Full-val eval took 33.5 min (Pillar, batch 4) and 36.7 min (Voxel, batch 2).

**Latency (mean per frame)**

| Model | Offline model-only | In-ROS end-to-end |
|---|---:|---:|
| Pillar FP32 | 72.4 ms | 188.3 ms |
| Voxel 0.075 FP32 | 148.0 ms | 257.8 ms |

Offline numbers are the nuScenes-mini val bench (81 samples). In-ROS numbers are the Dec 1 MSI runs (about 300 s each, after the unpack patch) at 2 Hz keyframes with 10 sweeps. PyTorch AMP FP16 on Pillar (mini) kept accuracy but was slower (82.0 ms offline). Point-cloud unpacking is about 4 ms (4.1 ms Pillar, 4.7 ms Voxel); most of the in-ROS gap is the `predict()` call and building the detection and marker messages. See the paper for the stage breakdown.

## Repository layout

| Path | Contents |
|---|---|
| `perception/` | Checkpoint pins, offline inference, Python `predict()` API |
| `ros2_ws/` | ROS 2 Humble workspace: `nuscenes_publisher`, `centerpoint_ros`, `metrics_logger`, `cmpe249_msgs`, `cmpe249_bringup` (launch + RViz) |
| `experiments/` | Eval protocol, logging schema, result tables, figures |
| `paper/`, `slides/`, `video/`, `docs/` | IEEE paper, Nov 19 slides, video storyboard, repo docs |

## Setup (WSL2 Ubuntu 22.04)

Full notes: [`perception/SETUP_WSL.md`](perception/SETUP_WSL.md) and [`ros2_ws/README.md`](ros2_ws/README.md).

| Component | Version |
|---|---|
| Python | 3.10 |
| PyTorch | `torch==2.4.1+cu121`, `torchvision==0.19.1+cu121` |
| spconv (Voxel only) | `spconv-cu121==2.3.8` |
| torch-scatter (Pillar) | `torch-scatter==2.1.2+pt24cu121` |
| NumPy | `>=1.23,<2` |
| OpenPCDet | commit `233f849829b6ac19afb8af8837a0246890908755`, built with `python setup.py develop` |
| ROS 2 | Humble desktop, plus `ros-humble-vision-msgs` |

```bash
# perception stack (needs nvcc / CUDA_HOME in WSL)
bash perception/scripts/install_wsl.sh

# ROS 2 workspace
sudo apt install -y ros-humble-desktop ros-humble-vision-msgs python3-colcon-common-extensions python3-numpy python3-psutil
cd ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## Data

nuScenes needs a free academic account (not included here). Point `data_root` at the folder containing `v1.0-mini/` (or `v1.0-trainval/`), `samples/`, and `sweeps/`. On WSL2, keep it on the ext4 filesystem (for example `/home/<user>/data/nuscenes`), not `/mnt/d`, for read speed.

## Checkpoints

Not committed. Hashes and provenance: [`perception/CHECKPOINTS.md`](perception/CHECKPOINTS.md).

| Model | Config | SHA256 |
|---|---|---|
| CenterPoint-PointPillar (official zoo link) | `cbgs_dyn_pp_centerpoint.yaml` | `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a` |
| CenterPoint-Voxel 0.075 (official link dead, community re-upload from OpenPCDet issue #1704) | `cbgs_voxel0075_res3d_centerpoint.yaml` | `147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182` |

## How to run (ROS 2 demo)

```bash
ros2 launch cmpe249_bringup centerpoint.launch.py \
  data_root:=$HOME/data/nuscenes model:=pillar precision:=fp32 rviz:=true
```

`model:=voxel` runs Voxel 0.075 and `model:=both` runs both side by side. The exact logged runs are reproducible with `ros2_ws/tools/run_pillar_fp32.sh` and `ros2_ws/tools/run_voxel0075_fp32.sh` (they check the checkpoint SHA256 before launching). Topics: `/lidar/points` in, `/detections` and `/detections/markers` out, `/perception/metrics` for per-frame latency. Full argument list: [`ros2_ws/README.md`](ros2_ws/README.md).

## How to evaluate

Accuracy: OpenPCDet `tools/test.py` with the config and checkpoint above, which calls the official nuScenes `DetectionEval` (`detection_cvpr_2019`). The Nov 19 full-val runs used [`hpc/eval_fullval.sbatch`](hpc/eval_fullval.sbatch), which runs `python test.py --cfg_file ${CFG} --ckpt ${CKPT} --batch_size ${BATCH_SIZE} --workers ${WORKERS} --extra_tag ${TAG} --eval_tag FULL_VAL`.

System metrics: the `metrics_logger` sidecar writes per-frame JSONL (end-to-end and inference latency, CPU, GPU, memory). Protocol and schema: [`experiments/EVAL_PROTOCOL.md`](experiments/EVAL_PROTOCOL.md), [`experiments/LOGGING_SCHEMA.md`](experiments/LOGGING_SCHEMA.md). Mini-split numbers are always labeled as mini.

## Citation

- Tianwei Yin, Xingyi Zhou, and Philipp Krähenbühl, "Center-Based 3D Object Detection and Tracking," CVPR 2021.
- Holger Caesar et al., "nuScenes: A Multimodal Dataset for Autonomous Driving," CVPR 2020.
- OpenPCDet Development Team, "OpenPCDet: An Open-source Toolbox for 3D Object Detection from Point Clouds," 2020.

Full entries in [`paper/refs.bib`](paper/refs.bib).

## License

This project is released under the [MIT License](LICENSE). Upstream licenses (OpenPCDet, nuScenes terms, ROS 2) apply to those components.
