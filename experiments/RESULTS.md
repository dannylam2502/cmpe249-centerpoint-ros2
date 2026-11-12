# Results (living)

**Date:** Thursday, Nov 12, 2026 (America/Los_Angeles)  
**Status:** No official DetectionEval runs and no ROS profiler logs have been ingested. Every cell is `—`. Nothing in this file is an estimate.

The planned matrix lives in `EXPERIMENT_MATRIX.md`. Regenerated table fragments can be written by `python experiments/tables.py`.

## Detection metrics (official DetectionEval, `detection_cvpr_2019`)

*No measured results yet. Cells are left empty (em dash), not estimated. Mini and val will never be mixed in one headline number.*

| Run | Model | Precision | Split | mAP | NDS | mATE | mASE | mAOE | mAVE | mAAE | Ckpt SHA256 | Commit | Date (PT) | Machine |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Per-class AP

| Run | Split | car | truck | bus | trailer | construction_vehicle | pedestrian | motorcycle | bicycle | traffic_cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | — | — | — |

## Latency and resources

See `LOGGING_SCHEMA.md` (v1, agreed with Horse, pending freeze). No logs yet. GPU mem is peak minus idle baseline. On the MSI, CPU and host RAM describe the WSL VM, not Windows.

| Run | Model | Precision | Machine | e2e mean | e2e p50 | e2e p95 | infer mean | infer p50 | infer p95 | CPU proc % | CPU sys % | GPU util % | GPU mem peak−base (MiB) | RAM proc peak (MiB) | RAM sys used peak (MiB) | dropped frames | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Published OpenPCDet zoo (reference only, official val, not our results)

| Config | mAP | NDS | Source |
|---|---:|---:|---|
| CenterPoint-PointPillar `cbgs_dyn_pp_centerpoint.yaml` | 50.03 | 60.70 | OpenPCDet README |
| CenterPoint voxel 0.1 `cbgs_voxel01_res3d_centerpoint.yaml` | 56.03 | 64.54 | OpenPCDet README |
| CenterPoint voxel 0.075 `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 | 66.48 | OpenPCDet README |
