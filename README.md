# Real-Time 3D Object Detection for Autonomous Driving Using CenterPoint and ROS 2

SJSU CMPE-249 Intelligent Autonomous Systems (FA26), Prof. Kaikai Liu. Option 1 — apply and evaluate a pretrained model; no training.

**Author:** Quoc Dung Lam, San José State University.

This repository is the private project repo `cmpe249-centerpoint-ros2` under Quoc’s personal GitHub account. Do not make it public or submit anything to Canvas without Quoc’s explicit sign-off.

## Summary

This project wraps a pretrained CenterPoint 3D object detector in a ROS 2 Humble perception pipeline and evaluates both detection accuracy and system-level cost. A nuScenes LiDAR point cloud is published as a ROS 2 `PointCloud2` topic, a CenterPoint inference node produces 3D boxes (class, score, center, size, yaw, and velocity), and the result is visualized in RViz. The baseline is OpenPCDet CenterPoint-Pillar with the official nuScenes pretrained checkpoint. The primary comparison is the same stack for CenterPoint-Voxel (prefer voxel size 0.075 m; 0.1 m is acceptable if weights or VRAM are a problem). If `spconv` cannot be built in time, the comparison falls back to the same Pillar node in FP32 vs AMP FP16. Work proceeds on WSL2 Ubuntu 22.04 on an MSI GP65 with an RTX 2070 (8 GB). nuScenes-mini is used for development, the ROS pipeline, the 19 November 2026 talk, and video footage; official mAP / NDS for the paper should use the val split (or the largest labeled split that can be staged). Autoware TensorRT FP16 and OpenPCDet VoxelNeXt are stretch items after the talk, not the critical path.

The 19 November 2026 in-class talk (10 min + 5 min Q&A) is presented by Quoc Dung Lam.

## Repository structure (workstreams)

Perception, ROS 2, Eval, and Docs are **workstreams** in this repository, not a multi-student team. All commits are made from Quoc’s GitHub account. Work is organized on the role branches `feat/perception`, `feat/ros2`, `feat/eval`, and `feat/docs`.

| Path | Workstream | Contents |
|---|---|---|
| `perception/` | Perception / model | Official checkpoints, offline inference, Pillar and Voxel (or FP16 fallback), Python `predict()` API |
| `ros2_ws/` | ROS 2 / systems | Humble workspace, nodes, topics, launch, rosbag, RViz, system profiling |
| `experiments/` | Evaluation / experiments | Metrics, ablations, failure analysis, paper figures and tables |
| `paper/`, `slides/`, `video/`, `docs/`, `README.md` | Integration / docs | Repo health, LaTeX paper, 19 November slides, ≤2 min video, Canvas packaging, project board |

## Setup

**TODO.** The development environment has not been installed yet. The intended setup is:

- WSL2 Ubuntu 22.04 on the project MSI (prefer the WSL virtual disk on `D:`)
- ROS 2 Humble desktop (includes RViz; WSLg is already present on the machine)
- CUDA in WSL, confirmed with `nvidia-smi` seeing the RTX 2070
- OpenPCDet in WSL, pillar path first (avoid `spconv` on day one)
- Python dependencies for official nuScenes `DetectionEval`

Install steps, package versions, and a smoke-test command will be filled in by the ROS 2 and Perception workstreams after the environment is approved and installed. Docker is a backup only, not the primary path.

Hardware baseline: MSI GP65 Leopard, RTX 2070 8 GB, 32 GB RAM. Inference is batch size 1 only. Training does not fit this GPU and is out of scope for Option 1. Close heavy desktop GPU apps before timing runs.

## Data layout

nuScenes requires a free academic account and accepted terms. The download is a step Quoc must authorize (account and terms). Credentials are not stored in this repo.

Intended layout (paths are a proposal; adjust once the WSL disk location is fixed, preferably on `D:`):

```text
<data_root>/
  nuscenes/
    v1.0-mini/          # development, ROS pipeline, 19 Nov demo, video raw footage (~4 GB)
      samples/
      sweeps/
      maps/
      v1.0-mini/
    v1.0-val/           # or a LiDAR-focused val subset; official paper numbers, if disk / HPC allows
      ...
```

Use **nuScenes-mini (`v1.0-mini`)** for everything until the ROS pipeline is green. For the paper, run official nuScenes `DetectionEval` on **val** (or the largest labeled split that can be staged). Mini-only numbers must be labeled as mini; they are not comparable to the OpenPCDet zoo table below.

## ROS 2 topic contract

Proposed contract — freeze by 14 November 2026 (America/Los_Angeles).

| Direction | Topic | Type | Notes |
|---|---|---|---|
| In | `/lidar/points` | `sensor_msgs/PointCloud2` | From a nuScenes publisher or a rosbag. |
| Out | `/detections` | `vision_msgs/Detection3DArray` | Class, score, pose, size. Add velocity in a clearly documented field or related topic if the message cannot hold it. |
| Viz | `/detections/markers` | `visualization_msgs/MarkerArray` | RViz 3D boxes. |
| Diag | `/perception/metrics` | `std_msgs/Float32` or a small custom msg | Per-frame latency for the profiler to record. |

Nodes: `nuscenes_publisher` (or `ros2 bag play`), `centerpoint_node` (param: `model:=pillar|voxel`, `precision:=fp32|fp16`), optional `metrics_logger`.

## How to run

**TODO.** Launch instructions will be added once the ROS 2 workspace exists. The intended path is a single launch file that brings up the publisher (or a bag), `centerpoint_node`, and RViz with a saved config. After 17 November 2026 both variants should be selectable by launch parameter, using the same bag and the same RViz config.

## How to eval

**TODO.** The Evaluation workstream will document the official nuScenes `DetectionEval` command, the system-metrics protocol (end-to-end and inference-only latency mean / p50 / p95, CPU %, GPU utilization, GPU memory, host RAM), and how to distinguish mini vs val. Dummy-prediction scaffolding can start before real dumps arrive.

## Checkpoints

Official OpenPCDet nuScenes pretrained weights. Download URLs and SHA256 hashes will be filled in by the Perception workstream after the files are fetched and verified. **Do not commit checkpoint files.**

| Variant | OpenPCDet config | URL | SHA256 |
|---|---|---|---|
| CenterPoint-PointPillar | `cbgs_dyn_pp_centerpoint.yaml` | | |
| CenterPoint voxel 0.1 | `cbgs_voxel01_res3d_centerpoint.yaml` | | |
| CenterPoint voxel 0.075 | `cbgs_voxel0075_res3d_centerpoint.yaml` | | |

The 0.075 config is preferred for the voxel comparison; 0.1 is acceptable if 0.075 weights or VRAM are a problem. Voxel configs need `spconv`. Pillar does not.

### Official OpenPCDet zoo (not our results)

The following nuScenes **val** numbers are copied from the [OpenPCDet README](https://github.com/open-mmlab/OpenPCDet) “NuScenes 3D Object Detection Baselines” table (accessed 12 November 2026). They are the toolbox authors' published zoo figures. They are **not** measurements from this project.

| Config | mAP | NDS |
|---|---:|---:|
| CenterPoint-PointPillar `cbgs_dyn_pp_centerpoint.yaml` | 50.03 | 60.70 |
| CenterPoint voxel 0.1 `cbgs_voxel01_res3d_centerpoint.yaml` | 56.03 | 64.54 |
| CenterPoint voxel 0.075 `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 | 66.48 |

## Results

**No results yet.** Project tables and figures will be filled in by the Evaluation workstream. Mini results will be labeled as mini. Do not paste zoo numbers into this section.

## Branch convention

`main` is protected. Long-lived workstream branches until after 19 November 2026, then shorter feature branches:

- `feat/perception`
- `feat/ros2`
- `feat/eval`
- `feat/docs` — paper, slides, README, video scripts (do not use `docs/paper`)

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If you use this project, please also cite the upstream work it depends on (full bibliographic entries are in [`paper/refs.bib`](paper/refs.bib)):

- Tianwei Yin, Xingyi Zhou, and Philipp Krähenbühl, “Center-Based 3D Object Detection and Tracking,” CVPR 2021.
- Holger Caesar et al., “nuScenes: A Multimodal Dataset for Autonomous Driving,” CVPR 2020.
- OpenPCDet Development Team, “OpenPCDet: An Open-source Toolbox for 3D Object Detection from Point Clouds,” 2020. https://github.com/open-mmlab/OpenPCDet

## License

TBD. Upstream licenses (OpenPCDet, nuScenes terms, ROS 2, etc.) still apply to those components.
