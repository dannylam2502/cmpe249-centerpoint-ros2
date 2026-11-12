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
