# Perception ↔ ROS 2 I/O spec

Frozen contract for the ROS 2 lead. Python types are the source of truth in
`perception.constants`; this document maps them onto Humble messages.

Frame: **LIDAR_TOP / OpenPCDet unified normative frame** — x forward, y left,
z up. All points, boxes, and velocities in this document are in that frame
unless noted. Units: meters, radians, meters/second.

## Python API (what the node should call)

```python
from perception import StubDetector, CenterPointDetector, load_nuscenes_lidar, LABEL_NAMES

# Until the GPU stack is up:
det = StubDetector(model="pillar")          # numpy only
# Then swap:
# det = CenterPointDetector(model="pillar", ckpt=..., precision="fp32", device="cuda")

out = det.predict(points)  # points: np.ndarray[N, 5]
# out["boxes"]       (M, 9) float32  x,y,z,dx,dy,dz,yaw,vx,vy
# out["scores"]      (M,)   float32
# out["labels"]      (M,)   int32    0-based index into out["label_names"]
# out["label_names"] list of 10 nuScenes names (see table)
```

Constructor kwargs (`model`, `ckpt`, `precision`, `device`) are the same on
the stub and the real detector so the node can switch with a launch param
`model:=pillar|voxel` and `precision:=fp32|fp16`.

Handoff sample (no GPU needed):

- `samples/sample_frame.npy` — synthetic `(8280, 5)` float32 cloud,
  `time_lag = 0`
- `samples/expected_stub.json` — exact `StubDetector` output for that file

## Input topic

| | |
|---|---|
| Topic | `/lidar/points` |
| Type | `sensor_msgs/PointCloud2` |
| `header.frame_id` | LiDAR frame, recommended `LIDAR_TOP` (must match detection headers) |
| Fields, in order | `x, y, z, intensity, time_lag` — all `FLOAT32` (`datatype=7`), `count=1` |
| Point step | 20 bytes (5 × 4). Packed, no padding |

`time_lag` is seconds **behind** the keyframe (0 for the current sweep),
matching OpenPCDet's `timestamp` feature. It is **not** a UNIX timestamp.

The official nuScenes configs use **10 sweeps** (current + 9 previous
LIDAR_TOP `sample_data`). The checkpoints expect that fifth channel to be
populated. A live node that only forwards the current cloud should still
publish five fields, with `time_lag = 0`, and should know accuracy
(especially velocity) will drop. For offline bags / the publisher node,
prefer `perception.sweeps.load_nuscenes_lidar(...)` (or the same transform
math documented in that module) and publish the already-aggregated cloud
as one `PointCloud2`.

If a cloud arrives with only `x,y,z` or `x,y,z,intensity`, the node should
pad `intensity=0` and/or `time_lag=0` and log a warning rather than call
`predict` with the wrong shape.

`is_dense` should be true; do not include NaN points.

## Output boxes

`boxes[i] = (x, y, z, dx, dy, dz, yaw, vx, vy)`

| Field | Meaning |
|---|---|
| `x,y,z` | Box **center**, meters, LiDAR frame |
| `dx,dy,dz` | Full extents (length, width, height), meters — **not** half-sizes |
| `yaw` | Heading about **z**, radians, OpenPCDet convention (angle of the box x-axis from LiDAR x). Quaternion for ROS: `qx=0, qy=0, qz=sin(yaw/2), qw=cos(yaw/2)` |
| `vx,vy` | Velocity in the LiDAR frame, m/s. No `vz` is predicted; treat `vz = 0` |

Scores are in `[0, 1]`. Labels are **0-based**:

| `labels[i]` | `label_names[i]` |
|---:|---|
| 0 | car |
| 1 | truck |
| 2 | construction_vehicle |
| 3 | bus |
| 4 | trailer |
| 5 | barrier |
| 6 | motorcycle |
| 7 | bicycle |
| 8 | pedestrian |
| 9 | traffic_cone |

OpenPCDet itself emits 1-based ids (`car=1`). The wrapper already subtracts
1. Do not subtract again.

## `/detections` — `vision_msgs/Detection3DArray`

Humble `vision_msgs` (4.x): `ObjectHypothesis.class_id` is a **string**,
`score` is `float64`. `Detection3D.id` is a detection instance id, not a
class index.

For each of the `M` predictions, append one `Detection3D`:

- `header.stamp` / `header.frame_id` — same as the triggering
  `/lidar/points` message (and the array header).
- `bbox.center.position` — `(x, y, z)`
- `bbox.center.orientation` — yaw-only quaternion as above
- `bbox.size` — `(dx, dy, dz)` (geometry_msgs/Vector3 `x,y,z` = OpenPCDet
  `dx,dy,dz`)
- `results` — length 1
  - `results[0].hypothesis.class_id` — the **name string**, e.g. `"car"`
    (use `label_names[labels[i]]`, not a numeric id)
  - `results[0].hypothesis.score` — `float(scores[i])`
  - `results[0].pose` — same pose as `bbox.center` (or identity if you
    treat `bbox` as authoritative; pick one and keep it consistent)
- `id` — per-frame index as a string (`"0"`, `"1"`, …), not the class name

### Where velocity goes

`vision_msgs/Detection3D` has **no velocity field**. Do not hide `vx,vy` in
the pose, covariance, `id`, or `class_id`.

Publish a companion topic with the **same header stamp, frame_id, and
order** as `/detections.detections`:

| | |
|---|---|
| Topic | `/detections/velocity` |
| Type | `std_msgs/Float32MultiArray` |
| Layout | `dim[0].label="detection"`, `size=M`; `dim[1].label="vx_vy"`, `size=2`; `data_offset=0` |
| `data` | `[vx0, vy0, vx1, vy1, ..., vx_{M-1}, vy_{M-1}]` |

If `M=0`, publish an empty array with the same header convention the node
uses for empty `Detection3DArray` (still stamp the header).

Preferred later (not required for Nov 19): a small custom message that
pairs each `Detection3D` with `geometry_msgs/Vector3 linear` (`z=0`). Until
that message exists and is shared with eval, the companion
`Float32MultiArray` is the contract.

## `/detections/markers` — `visualization_msgs/MarkerArray`

Use the same header stamp and `frame_id`. Suggested content per detection
`i` (two markers):

1. **Box** — `type=CUBE`, `ns="centerpoint/boxes"`, `id=i`, pose = box
   pose, `scale={x:dx, y:dy, z:dz}`, color by class (fixed LUT, alpha ~0.4),
   `action=ADD`, a short `lifetime` (e.g. 0.2 s) or `DELETEALL` at the start
   of each array so stale boxes disappear.
2. **Velocity** — `type=ARROW`, `ns="centerpoint/velocity"`, `id=i`, shaft
   from the box center along `(vx, vy, 0)` (skip or use a tiny shaft if
   speed < 0.05 m/s). This is how velocity is *visible* in RViz; the
   numeric values still live on `/detections/velocity`.

Optional text marker with `class_id` and score is nice for the demo, not
required.

## Other topics (owned by ROS / profiler, listed for alignment)

| Topic | Type | Notes |
|---|---|---|
| `/perception/metrics` | `std_msgs/Float32` or a small custom msg | Per-frame **inference** latency in milliseconds, as the plan described. Define the exact unit in the ROS README when the node lands. |

## Empty and failure behavior

- Empty or all-out-of-range cloud: `predict` returns `M=0`; the node
  should still publish empty arrays (and a DeleteAll or empty MarkerArray)
  so RViz and the profiler do not stall on the last frame.
- `CenterPointDetector` construction or CUDA errors should not crash the
  process if the launch is in demo mode; log, publish empty, and/or fall
  back to `StubDetector` only if a param explicitly allows it (never
  silently mix stub boxes into a recorded eval).

## Eval dump (official nuScenes submission JSON)

The ROS topics above stay in the **LiDAR** frame with OpenPCDet size order.
Eval (Ricku, `PREDICTION_DUMP_FORMAT.md`) scores a **global-frame** JSON with
official `DetectionEval`. Do not hand eval a LiDAR-frame `predict()` dict.

`perception.dump_nuscenes` and `scripts/dump_submission.py` perform the
conversion. CLI: `python scripts/dump_submission.py --dataroot ...` (needs
nuScenes on disk) or `--format-check` (no dataset).

### `predict()` (LiDAR / OpenPCDet) vs submission (global / nuScenes)

| | `predict()` / ROS | Official submission JSON |
|---|---|---|
| Frame | LIDAR_TOP (x forward, y left, z up) | **global** |
| Size | `(dx, dy, dz)` = **(length, width, height)** | `size` = **`[width, length, height]`** (nuScenes wlh) |
| Heading | yaw about z, radians | unit quaternion `[w, x, y, z]` in the global frame |
| Velocity | `[vx, vy]` in the LiDAR frame (`vz` is not predicted) | `[vx, vy]` in the **global** frame (`vz` is set to 0, then the 3-vector is rotated with the box, then `vz` is dropped) |
| Class | 0-based `labels` into `label_names` | `detection_name` string (same ten names) |
| Score | `scores[i]` in `[0, 1]` | `detection_score`; dump default thresh **0.05**, then cap **500** per sample by score |
| Attribute | not in `predict()` | `attribute_name` (see below) |

**wlh swap, verified against OpenPCDet `nuscenes_utils.py`:** loading does
`wlh[:, [1, 0, 2]]` (w,l,h → l,w,h = dx,dy,dz). Dumping does
`boxes3d[k, [4, 3, 5]]` (dy, dx, dz = w, l, h). So

```
submission.size = [predict.dy, predict.dx, predict.dz]
```

Swapping this pair would systematically break mASE / NDS. ROS
`Detection3D.bbox.size` is **not** swapped; it stays `(dx, dy, dz)`.

**Yaw:** `Quaternion(axis=[0,0,1], radians=yaw)` (same as the ROS
`qz=sin(yaw/2), qw=cos(yaw/2)`), then composed with `calibrated_sensor`
(LiDAR → ego) and `ego_pose` (ego → global) in that order: rotate, then
translate, matching OpenPCDet `lidar_nusc_box_to_global`.

**Attributes** follow OpenPCDet `transform_det_annos_to_nusc_annos`
(speed > 0.2 m/s in the global frame → `vehicle.moving` /
`cycle.with_rider`; slow pedestrian → `pedestrian.standing`; slow bus →
`vehicle.stopped`; otherwise the most common class attribute). **Exception:**
`barrier` and `traffic_cone` always get `""`. OpenPCDet's argmax over an
all-zero histogram would emit an illegal attribute; Ricku's spec and the
official eval only allow `""` for those two classes. The sidecar records
this as `"attribute_rule": "openpcdet_speed_0.2"`.

### Submission shape

```json
{
  "meta": {
    "use_camera": false,
    "use_lidar": true,
    "use_radar": false,
    "use_map": false,
    "use_external": false
  },
  "results": {
    "<sample_token>": [ { "sample_token": "...", "translation": [x,y,z],
      "size": [w,l,h], "rotation": [w,x,y,z], "velocity": [vx,vy],
      "detection_name": "car", "detection_score": 0.9,
      "attribute_name": "vehicle.moving" } ]
  }
}
```

Every eval-set token has a key (empty list allowed; missing key is not).
The submission JSON has **only** the official top-level keys `meta` and
`results`. A sidecar `<stem>.manifest.json` records, at minimum:

- `matrix_cell_id`, `model` (`pillar` / `voxel0075` / `voxel01`), `precision`
- `config_path`, `checkpoint_sha256`, `openpcdet_commit`, `inference_git_commit`
- `dump_score_threshold` (default **0.05**)
- `head_score_threshold_override`: `{original, set_to}` when a CenterPoint
  head exists (yaml `SCORE_THRESH` is 0.1; the dumper may lower it to the
  dump threshold), or `null` on a stub / format-check sidecar
- `nsweeps` (configured `MAX_SWEEPS`, default 10) and `n_real_sweeps`
  (map of sample token → count of real, non-padded prior sweeps; not in
  the submission JSON)
- `attribute_rule` (`openpcdet_speed_0.2`)
- `POINT_CLOUD_RANGE`, `voxel_or_pillar_size`
- `dataset_version`, `eval_set`
- `machine`: `{hostname, gpu_name, driver, cuda, torch}` (GPU fields are
  `null` on a CPU-only box)
- `timestamp_america_los_angeles`, `fake`, `format_check_only`

Null is only acceptable on an explicitly fake / format-check sidecar for
fields that cannot be known without a real run. Fake / format-check dumps
keep official `meta` exact and mark fakery **only** in the sidecar (plus an
obviously-fake token name).

Format-only sample (no mini dataset, identity poses, `StubDetector`):
`samples/format_check_submission.json`. The token
`FAKE_TOKEN_FORMAT_CHECK_ONLY` is not in any official split;
`DetectionEval` will reject it. That is expected.

### Clashes with `predict()` (resolved in the dump, not by changing the API)

1. **Size order** — resolved by the wlh swap in the dump only.
2. **Frame** — dump applies lidar → ego → global; `predict()` stays LiDAR.
3. **Score threshold** — official CenterPoint yaml uses `SCORE_THRESH: 0.1`;
   Ricku asked for a dump default of 0.05 so eval can sweep thresholds.
   The dump post-filters at 0.05 (`dump_score_threshold`). For
   `CenterPointDetector`, the dumper also *lowers the already-built head
   threshold* when it is higher than the requested dump thresh, so boxes in
   `[0.05, 0.1)` are not silently dropped. The sidecar records this as
   `head_score_threshold_override: {original: 0.1, set_to: <value>}`.
   `predict()`'s default constructor is unchanged (yaml 0.1) for ROS.
4. **Attributes** — not part of `predict()`; added only in the JSON.
   Sidecar: `attribute_rule: openpcdet_speed_0.2`.
5. **Class index vs name** — dump writes the name string.
6. **Sweeps** — dump padding matches OpenPCDet `fill_trainval_infos`: always
   `MAX_SWEEPS-1` priors, copying the keyframe if there are no previous
   `sample_data` frames, otherwise repeating the last real sweep, then
   asserting the length. `get_lidar_with_sweeps` takes all of that already-
   padded list (`np.random.choice(n, n, replace=False)` is a permutation);
   the dump consumes the list in stored order so the point *multiset* is
   the same and the dump is deterministic. Per-sample `n_real_sweeps` is
   logged in the sidecar, not in the submission JSON.
