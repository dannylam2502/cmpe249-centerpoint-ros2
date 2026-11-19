# Model card: OpenPCDet CenterPoint (nuScenes, official zoo)

Inference-only. Option 1 — no training. Architectures below were read from
the yaml shipped in `perception/configs/`, which were copied from OpenPCDet
commit `233f849829b6ac19afb8af8837a0246890908755`.

## Variants

### Pillar (`model='pillar'`) — baseline

Config: `cbgs_dyn_pp_centerpoint.yaml`.

**Actual stack (verified in the yaml, not the brief's shorthand):**

`DynPillarVFE` (class `DynamicPillarVFE`, registered as `DynPillarVFE`)
→ `PointPillarScatter` → `BaseBEVBackbone` → `CenterHead`.

There is **no** `PillarVFE` and **no** 3D sparse backbone in this config.
Voxelization in the data processor is `transform_points_to_voxels_placeholder`
(dynamic pillars computed inside DynPillarVFE). DynPillarVFE needs
`torch-scatter`.

| Item | Value |
|---|---|
| Pillar size | `[0.2, 0.2, 8.0]` m |
| Point-cloud range | `[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]` m |
| BEV grid | 512 × 512 × 1 |
| VFE filters | `[64, 64]`, absolute xyz, no distance feature |
| Map-to-BEV | PointPillarScatter, 64 features |
| 2D backbone | BaseBEVBackbone, `LAYER_NUMS [3, 5, 5]`, strides `[2, 2, 2]`, filters `[64, 128, 256]`, upsample `[0.5, 1, 2]` / `[128, 128, 128]` |
| Head stride | `FEATURE_MAP_STRIDE: 4` |
| Max voxels | not used (dynamic pillars) |

### Voxel 0.075 (`model='voxel'`) — primary comparison

Config: `cbgs_voxel0075_res3d_centerpoint.yaml`.

**Actual stack (verified in the yaml):**

`MeanVFE` → `VoxelResBackBone8x` (spconv; spelling is **BackBone**, not
"BackSBone") → `HeightCompression` → `BaseBEVBackbone` → `CenterHead`.

Voxelization is `transform_points_to_voxels` (spconv / cumm CPU voxel
generator, then the sparse 3D backbone on GPU).

| Item | Value |
|---|---|
| Voxel size | `[0.075, 0.075, 0.2]` m |
| Point-cloud range | `[-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]` m |
| BEV / 3D grid | 1440 × 1440 × 40 |
| Max points / voxel | 10 |
| Max voxels | train 120,000 / **test 160,000** |
| Map-to-BEV | HeightCompression, 256 features |
| 2D backbone | BaseBEVBackbone, `LAYER_NUMS [5, 5]`, strides `[1, 2]`, filters `[128, 256]`, upsample `[1, 2]` / `[256, 256]` |
| Head stride | `FEATURE_MAP_STRIDE: 8` |

A voxel-0.1 zoo config exists (`cbgs_voxel01_res3d_centerpoint.yaml`, range
same as the base 51.2 m dataset yaml, voxel `[0.1, 0.1, 0.2]`). It is a
fallback if 0.075 weights or VRAM are a problem; this package does not wrap
it yet.

## Classes and heads (identical in both yamls)

Frozen class order used by the API (`perception.LABEL_NAMES`):

| Index (0-based, API) | OpenPCDet 1-based | Name |
|---:|---:|---|
| 0 | 1 | car |
| 1 | 2 | truck |
| 2 | 3 | construction_vehicle |
| 3 | 4 | bus |
| 4 | 5 | trailer |
| 5 | 6 | barrier |
| 6 | 7 | motorcycle |
| 7 | 8 | bicycle |
| 8 | 9 | pedestrian |
| 9 | 10 | traffic_cone |

`CLASS_NAMES_EACH_HEAD`:

1. car
2. truck, construction_vehicle
3. bus, trailer
4. barrier
5. motorcycle, bicycle
6. pedestrian, traffic_cone

CenterHead separate heads, in order: `center` (2), `center_z` (1), `dim` (3),
`rot` (2: cos, sin), `vel` (2). Score threshold 0.1. NMS: `nms_gpu`, IoU 0.2,
pre 1000 / post 83, max 500 objects. `POST_CENTER_LIMIT_RANGE`:
`[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0]`.

## Inputs and outputs

See [IO_SPEC.md](IO_SPEC.md) for the ROS contract. In Python:

- **Input** `points`: `np.ndarray` of shape `(N, 5)`, columns
  `(x, y, z, intensity, time_lag)`, LiDAR frame (x forward, y left, z up).
  The official configs set `MAX_SWEEPS: 10` and encode
  `['x', 'y', 'z', 'intensity', 'timestamp']`. Callers must aggregate
  previous sweeps into this array; see `perception.sweeps`.
- **Output** `boxes`: `(M, 9)` = `(x, y, z, dx, dy, dz, yaw, vx, vy)` in
  meters / radians / m/s, same frame. `dx,dy,dz` are full extents. `yaw` is
  OpenPCDet heading about z. Velocity is in the LiDAR frame; no `vz`.
- **Output** `scores`: `(M,)`. **labels**: `(M,)` **0-based** into
  `label_names`. (The raw OpenPCDet head is 1-based; the wrapper subtracts 1.)

This wrapper disables the yaml's test-time point shuffle so a frame is
deterministic. Official OpenPCDet eval shuffles and also *randomly samples*
which of the stored sweeps are used; those two quirks are **not** reproduced
here. Document that when comparing to zoo numbers.

## Published zoo accuracy

Copied from the OpenPCDet README "NuScenes 3D Object Detection Baselines"
table at commit `233f849829b6ac19afb8af8837a0246890908755`. These are
**val-set** figures, not nuScenes-mini.

| Config | mAP | NDS |
|---|---:|---:|
| CenterPoint-PointPillar `cbgs_dyn_pp_centerpoint.yaml` | 50.03 | 60.70 |
| CenterPoint voxel 0.1 `cbgs_voxel01_res3d_centerpoint.yaml` | 56.03 | 64.54 |
| CenterPoint voxel 0.075 `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 | 66.48 |

Mini-only numbers the team measures later must be labeled as mini and must
not be presented as these zoo numbers.

## Known 8 GB limits

- Training does not fit and is out of scope.
- Public deployment write-ups (cited in the team plan, **not re-measured
  on this 2070**) put peak inference VRAM at roughly **400 MB** (pillar) and
  **800 MB** (voxel) at batch 1. Both should fit in 8 GB, but RViz, a
  browser, and the Windows desktop also share the GPU through WDDM/WSL.
- Keep `batch_size = 1`. Do not raise `MAX_NUMBER_OF_VOXELS` (test already
  160k for 0.075). Close heavy desktop GPU apps during timing runs.
- Official NMS is `nms_gpu`; there is no supported CPU path for
  `CenterPointDetector`.
- Voxel is the VRAM and `spconv` risk. If spconv does not run on sm_75 by
  the Nov 15 meeting, the written fallback is Pillar FP32 vs AMP FP16
  (see [GO_NO_GO.md](GO_NO_GO.md)).
- Peak VRAM go/no-go budget for one mini frame: see GO_NO_GO.md (4 GB hard
  budget, OOM or > 6 GB is a no-go). Those ceilings are team headroom on an
  8 GB card, not measurements.

## FP16 (precision='fp16'), verified 2026-11-12 on the MSI 2070

- The detector runs the whole `net.forward` (VFE, BEV scatter, 2D backbone,
  CenterHead convs) under `torch.autocast('cuda', dtype=torch.float16)`.
  Weights stay fp32; autocast casts conv/linear/matmul inputs to fp16.
  Measured dtypes (scripts/fp16_check.py): pillar_features, spatial_features,
  spatial_features_2d, shared_conv and the raw hm conv are all float16.
- Stays fp32: point loading and voxelization (numpy/CPU), autocast's fp32-list
  ops, and everything after the heads. A forward hook on every SeparateHead
  casts head outputs to fp32, so box decode (sigmoid/topk/exp/atan2) and
  OpenPCDet's custom nms_gpu/iou3d kernels see fp32.
- Before the hook (commit 9d339dd and earlier) the autocast path already ran
  and gave near-identical boxes on one frame; the hook makes fp32 decode/NMS
  explicit rather than incidental.
- MINI_VAL check, 10 frames, score >= 0.3: 594/594 fp32 boxes matched in fp16
  within 0.5 m. Full mini_val DetectionEval: mAP 0.43712 vs 0.43706 (fp32),
  NDS 0.49931 vs 0.49935. FP16 was not faster on the 2070 for Pillar
  (forward mean 66.3 ms vs 59.0 ms preloaded).
