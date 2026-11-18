# Perception slide notes (MINI_VAL, nuScenes v1.0-mini, 81 samples)

All numbers measured on Quoc's MSI (RTX 2070 8 GB, WSL2), batch 1, clean commit 7cce4d7.
Independently re-scored bit-identical by Ricku (eval_work 48377c1).

| Cell | Model | mAP | NDS | Latency mean / p95 (ms, preloaded) | Peak VRAM (nvidia-smi) |
|---|---|---|---|---|---|
| A1-mini | CenterPoint-Pillar FP32 | 0.4371 | 0.4993 | 72.4 / 76.7 | 2761 MiB |
| A4-mini | CenterPoint-Pillar FP16 (autocast; decode+NMS FP32) | 0.4371 | 0.4993 | 82.0 / 111.5 | 2549 MiB |
| A2-mini | CenterPoint-Voxel 0.075 FP32 (spconv) | 0.5378 | 0.5621 | 148.0 / 163.3 | 1087 MiB |

- Pillar FP32 streaming from ext4 (incl. disk I/O + 10-sweep load): 124.9 / 141.6 ms.
- Trailer, construction_vehicle, barrier AP = 0 for all: 0 GT boxes in mini_val (confirmed by Ricku).
- FP16 boxes differ from FP32 (0/81 tokens identical) but metrics match to 4 decimals; FP16 is slower on Turing here.
- Voxel 0.075 checkpoint is a community re-upload (official link 404); SHA256 in CHECKPOINTS.md.

## Architectures
- Pillar: DynPillarVFE -> PointPillarScatter -> BaseBEVBackbone (2D CNN) -> CenterHead
- Voxel 0.075: MeanVFE -> VoxelResBackBone8x (3D sparse conv, spconv) -> HeightCompression -> BaseBEVBackbone -> CenterHead
- Input: 10 aggregated sweeps, N x 5 (x, y, z, intensity, time_lag), LIDAR_TOP frame
- Output: boxes (M, 9) = x, y, z, dx, dy, dz, yaw, vx, vy; scores (M,); labels (M,) over 10 nuScenes classes

## Takeaways
1. Voxel 0.075 is +10.1 mAP / +6.3 NDS over Pillar but about 2x slower (~6.8 Hz vs ~13.8 Hz model-only).
2. Both clear the 2 Hz nuScenes keyframe rate; neither reaches 20 Hz (50 ms) on this GPU.
3. FP16 via autocast gives no accuracy loss and no speedup on RTX 2070; TensorRT is the post-Nov-19 stretch.
