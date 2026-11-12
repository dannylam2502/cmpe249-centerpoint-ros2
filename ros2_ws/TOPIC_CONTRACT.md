# Topic contract — CenterPoint + ROS 2 Humble

**Status:** DRAFT for Nov 14 freeze, needs Cap (perception) review.

| | |
|---|---|
| Owner (ROS 2 / systems) | Quoc Dung Lam |
| Reviewer (perception) | Cap |
| Draft date | Thursday, Nov 12, 2026 (America/Los_Angeles) |
| Freeze target | Friday, Nov 14, 2026 |
| Runtime | ROS 2 Humble, `vision_msgs` 4.1.x (`class_id` is a **string**; this is a 4.x break from Foxy/Galactic 3.x integer `id`) |
| Code | `ros2_ws/` on branch `feat/ros2` |

This document is the handoff from the ROS 2 lead to perception. Until Cap reviews it and the team freezes it, treat every convention below as a candidate, not a measured result. No latency, accuracy, or VRAM numbers are claimed here.

---

## 1. How to freeze this

By end of day Nov 14 (America/Los_Angeles), Cap confirms or amends:

1. The `predict()` API, box order `(x, y, z, l, w, h, yaw)`, and yaw / z-center conventions in [§8](#8-python-inference-api-expected-from-perception).
2. That `vx, vy` are in the `lidar_top` frame, meters per second, and that a parallel `/detections/velocity` topic is acceptable ([§3.3](#33-detectionsvelocity--decision)).
3. nuScenes class name strings ([§9](#9-nuscenes-class-names-and-marker-colors)).
4. Whether the first integrated checkpoint is single-sweep or multi-sweep (this contract is **single-sweep** until told otherwise).

Open items are listed in [§10](#10-open-items-for-cap). After freeze, changes go through a short PR that both roles review.

---

## 2. Frames and units

| Item | Contract |
|---|---|
| Detection / cloud frame | `lidar_top` |
| Corresponds to | nuScenes `LIDAR_TOP` sensor frame |
| Axes | x forward, y left, z up (nuScenes lidar convention) |
| Lengths | meters |
| Angles | radians, yaw about +z, right-handed. `yaw = 0` means the box length axis (`size.x`) is aligned with `lidar_top` +x |
| Velocities | meters per second, **linear only**, in `lidar_top` |
| Scores | unitless, conventionally in `[0, 1]` |

A static identity transform `map → lidar_top` is published so RViz has a fixed frame. That TF is a visualization convenience, not a claim about the nuScenes map or ego pose. A proper `map → base_link → lidar_top` tree can be added later without changing the detection contract (boxes stay in `lidar_top`).

---

## 3. Topics

All topics below are shown at the **root** namespace. That is what a single detector instance (`model:=pillar` or `model:=voxel`) publishes. When both models run at once, the same relative names are used under `/pillar` and `/voxel` — see [§4](#4-namespaces-when-both-models-run).

### 3.1 `/lidar/points` — input

| | |
|---|---|
| Type | `sensor_msgs/PointCloud2` |
| Publisher | `nuscenes_publisher`, or `ros2 bag play` |
| `header.frame_id` | `lidar_top` |
| `header.stamp` | See [§6](#6-timestamps-and-end-to-end-latency) |
| Required fields | `x`, `y`, `z`, `intensity`, all `FLOAT32` (`PointField.datatype = 7`), little-endian |
| nuScenes `ring` field | Official LIDAR_TOP clouds also carry `ring` as `FLOAT32` (the fifth column of the `.pcd.bin`). The publisher always includes it when reading nuScenes files. |
| Optional extra fields | `time` / `timestamp` (FLOAT32 seconds relative to the cloud stamp) if a later source adds them. Not present in stock nuScenes bins. |
| Layout | Unorganized: `height = 1`, `width = N`, `is_dense = true` when there are no NaNs |
| Units | meters; intensity is the raw nuScenes intensity value, not renormalized by this node |
| Source file format | Official nuScenes LIDAR_TOP `.pcd.bin` is little-endian `float32` with **exactly 5 values per point**: `(x, y, z, intensity, ring)`. Load with `np.fromfile(path, dtype=np.float32).reshape(-1, 5)`. A file whose length is not divisible by 5 is not a valid nuScenes LIDAR_TOP bin and is rejected. |

The detector must still accept clouds that have only the four required fields (for bags or synthetic sources), and must ignore unknown extra fields. It must not assume a particular `point_step` beyond "use the field offsets."

### 3.2 `/detections` — 3D boxes

| | |
|---|---|
| Type | `vision_msgs/Detection3DArray` (Humble `vision_msgs` 4.1.x) |
| `header.frame_id` | `lidar_top` |
| `header.stamp` | **Copied from the input cloud** |

Field path — this is the real 4.x layout. (`results[]` in conversation is shorthand for "the hypothesis on each detection"; the array field on `Detection3DArray` is `detections`.)

```
Detection3DArray
  header
  detections[]                          # one entry per kept box, already score-filtered
    header                              # same stamp and frame as the array header
    id                                  # empty for now; reserved for a future tracker
    bbox
      center                            # geometry_msgs/Pose of the geometric box center
        position.{x,y,z}                # meters, lidar_top
        orientation.{x,y,z,w}           # yaw about +z as a quaternion (see below)
      size.{x,y,z}                      # length, width, height in meters
    results[0]                          # exactly one hypothesis per box in this project
      hypothesis.class_id               # nuScenes class name string, e.g. "car"
      hypothesis.score                  # float64, typically [0, 1]
      pose                              # unused; leave identity + zero covariance
```

**Yaw as quaternion.** From yaw `ψ` in radians:

```
qx = 0
qy = 0
qz = sin(ψ / 2)
qw = cos(ψ / 2)
```

No roll or pitch is published.

**Size.** `bbox.size.x = l` (length, along the box heading), `bbox.size.y = w` (width), `bbox.size.z = h` (height). The center is the **geometric center**, not the box bottom. If OpenPCDet's gravity-center convention differs for any class, Cap should say so before freeze.

**Do not** put the box pose in `results[0].pose` as the primary location, and **do not** encode velocity, yaw, or size in `ObjectHypothesisWithPose.pose.covariance`. That field is not a side channel.

### 3.3 `/detections/velocity` — decision

`vision_msgs/Detection3DArray` has no velocity fields. Stuffing `vx, vy` into covariance or unused pose components is rejected.

**Decision (draft):** publish a parallel topic `/detections/velocity` of type `cmpe249_msgs/ObjectVelocityArray`, defined in this workspace.

```
# cmpe249_msgs/ObjectVelocityArray
std_msgs/Header header     # MUST match /detections header (stamp + frame_id)
float32[] vx               # m/s in lidar_top, same length and order as detections[]
float32[] vy
```

Rules:

- Always published in the same callback, immediately with `/detections` (same stamp).
- `len(vx) == len(vy) == len(detections)`. If the model has no velocity head, publish zeros, do not omit the topic or shorten the arrays.
- No `vz`, no angular velocity in v1 of this contract.
- Index `i` on this topic is detection `i`. No implicit join on class name or score.

This keeps `/detections` usable by stock RViz / `vision_msgs` plugins, and keeps kinematics explicit and typed.

### 3.4 `/detections/markers` — RViz

| | |
|---|---|
| Type | `visualization_msgs/MarkerArray` |
| `header.frame_id` / `stamp` | `lidar_top`, copied from the input cloud |

Every published array starts with a `DELETEALL` marker so stale boxes disappear when the count drops:

| Field | Value |
|---|---|
| `ns` | `centerpoint_boxes` |
| `id` | `0` |
| `action` | `Marker.DELETEALL` (`3`) |
| `header` | same as the other markers |

Then one `LINE_LIST` marker per kept detection (`action = ADD`, `id = i + 1`, same `ns`, `scale.x` = line width in meters, default `0.08`). Twelve edges (24 points) of the 3D box, color by class ([§9](#9-nuscenes-class-names-and-marker-colors)), `pose` at identity and corners already in `lidar_top`. Lifetime is zero (the next `DELETEALL` clears them).

`CUBE` markers are an acceptable alternative (same namespace / DELETEALL / color rules) if someone prefers solid boxes; the launch default is `LINE_LIST` so the cloud stays visible through the box.

### 3.5 `/perception/metrics` — decision

The plan allowed `std_msgs/Float32` or a small custom message. A single float cannot carry a breakdown plus a stamp. A `std_msgs/Float32MultiArray` layout would work but is easy to permute silently between machines.

**Decision (draft):** publish `cmpe249_msgs/PerceptionMetrics`.

```
# cmpe249_msgs/PerceptionMetrics
std_msgs/Header header              # stamp + frame copied from the input cloud
builtin_interfaces/Time published_at
float32 preprocess_ms               # PointCloud2 → ndarray
float32 inference_ms                # predict() wall time
float32 postprocess_ms              # score filter + Detection3DArray + markers
float32 end_to_end_ms               # (published_at - header.stamp) in milliseconds
string model                        # "pillar" or "voxel"
string precision                    # "fp32" or "fp16"
```

`end_to_end_ms` is the number the profiler should treat as ROS-pipeline latency: it is exactly `now - stamp` at publish time, with `stamp` copied from the input cloud. The three breakdown fields are internal to the detector callback and do not include subscriber queueing; e2e does.

Documented fallback only (not implemented, not the contract): if a tool cannot depend on `cmpe249_msgs`, a `std_msgs/Float32MultiArray` on the same topic name would use `data = [preprocess_ms, inference_ms, postprocess_ms, end_to_end_ms, stamp_sec, stamp_nanosec]` and lose `model` / `precision`. Do not mix the two types on the same topic.

---

## 4. Namespaces when both models run

The launch file accepts `model:=pillar|voxel|both`.

| `model` | Nodes | Topics |
|---|---|---|
| `pillar` or `voxel` (default `pillar`) | one `centerpoint_node` | the root names in §3 |
| `both` | two nodes, namespaces `/pillar` and `/voxel` | the same relative names under each namespace, e.g. `/pillar/detections`, `/voxel/perception/metrics` |

In every mode the detector **subscribes** to the absolute topic `/lidar/points` (one cloud, two consumers). Outputs are relative, so they pick up the namespace. RViz config includes both the root and the namespaced marker topics.

---

## 5. QoS

| Topic | Reliability | Durability | History | Depth | Notes |
|---|---|---|---|---|---|
| `/lidar/points` | **Best effort** | Volatile | Keep last | **1** | Not the default Sensor Data profile (that one uses depth 5). Publisher and detector both use this profile. Depth 1 means a slow detector **drops** stale clouds instead of queuing them, so `end_to_end_ms` stays honest. |
| `/detections` | Reliable | Volatile | Keep last | 1 | Full array per frame; only the latest matters. |
| `/detections/velocity` | Reliable | Volatile | Keep last | 1 | Same as `/detections`. |
| `/detections/markers` | Reliable | Volatile | Keep last | 1 | Reliable so `DELETEALL` is not dropped. |
| `/perception/metrics` | Reliable | Volatile | Keep last | 10 | Depth 10 so a logger can be a few frames late. |

Do not pair a reliable cloud publisher with this best-effort subscriber, or the session will not connect. Bags recorded of `/lidar/points` should be played with a compatible (best-effort, volatile) QoS; Humble `ros2 bag play` offers the recorded QoS by default.

---

## 6. Timestamps and end-to-end latency

**Detector rule (normative):** every outgoing message header (`/detections`, `/detections/velocity`, `/detections/markers`, `/perception/metrics`) copies `header.stamp` and uses `frame_id = lidar_top` from the input cloud. End-to-end latency in milliseconds is:

```
end_to_end_ms = (now - cloud.header.stamp)
```

evaluated with the node's ROS clock at the moment the outputs are published, and stored in `PerceptionMetrics.end_to_end_ms` / `published_at`.

**Publisher stamp modes** (parameter `stamp_mode` on `nuscenes_publisher`):

| Mode | Behavior | Use |
|---|---|---|
| `publish_time` (default) | `header.stamp` is the ROS time when the cloud is published | Clean "time in the ROS pipeline" on replay. This is what `now - stamp` is meant to measure for the Nov 19 profiler. |
| `shifted` | First played frame is stamped `now`; later frames keep the original inter-frame deltas from nuScenes | Closer to a live sensor; still valid for `now - stamp`. |
| `dataset` | Raw nuScenes `sample_data.timestamp` (microseconds since the Unix epoch) | Bag-to-dataset alignment only. **Do not** use this for e2e latency: `now - stamp` would be years. |

This draft does not report any measured latency. Numbers only come from a run on Humble (MSI and/or HPC) after the pipeline is up.

---

## 7. Node parameters

### 7.1 `centerpoint_node` (`centerpoint_ros`)

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `model` | string | `pillar` | `pillar` or `voxel`. Passed to `create_predictor()`. |
| `precision` | string | `fp32` | `fp32` or `fp16`. |
| `score_threshold` | double | `0.3` | Applied in the ROS node **after** `predict()`. Boxes with `score < threshold` are dropped before publish. |
| `perception_module` | string | `centerpoint_perception` | Import path of the perception package Cap will provide. |
| `points_topic` | string | `/lidar/points` | Absolute input topic. |
| `marker_style` | string | `line_list` | `line_list` or `cube`. |
| `marker_line_width` | double | `0.08` | Meters, `LINE_LIST` only. |
| `fail_soft` | bool | `true` | On inference exception, log and publish empty detections / zero metrics breakdown rather than crashing the node. |

Launch also forwards `model`, `precision`, and `score_threshold` as launch arguments.

### 7.2 `nuscenes_publisher`

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `data_root` | string | `''` | nuScenes-mini root (the directory that contains `v1.0-mini/` and `samples/`). |
| `version` | string | `v1.0-mini` | Metadata folder name. |
| `rate` | double | `2.0` | ROS publish rate in Hz. Independently configurable; see the keyframe / sweep note below. |
| `loop` | bool | `true` | Restart at the beginning after the last frame. |
| `keyframes_only` | bool | `true` | `true`: only annotated LIDAR_TOP keyframes (`samples/`, 2 Hz). `false`: every LIDAR_TOP sweep (`samples/` + `sweeps/`, 20 Hz). |
| `stamp_mode` | string | `publish_time` | See §6. |
| `frame_id` | string | `lidar_top` | Cloud `header.frame_id`. |
| `publish_static_tf` | bool | `true` | Identity `tf_parent_frame → frame_id`. Launch sets this false when it already starts `static_transform_publisher`. |
| `tf_parent_frame` | string | `map` | Parent of the static TF. |
| `allow_synthetic` | bool | `true` | If `data_root` is missing, publish a clearly labeled synthetic cloud so the graph can be brought up without the dataset. |
| `channel` | string | `LIDAR_TOP` | Filename filter when reading `sample_data.json`. |

**Keyframe vs sweep playback (normative choice, please read).** nuScenes LIDAR_TOP is captured at **20 Hz**. Annotated 3D boxes exist only on **keyframes at 2 Hz** (the `sample` / `samples/LIDAR_TOP` records, `is_key_frame = true`). Intermediate sweeps live under `sweeps/LIDAR_TOP` and have no sample-level boxes.

- Default, and what to use for eval, marker-to-annotation alignment, and the first demo: `keyframes_only:=true` and `rate:=2.0`. This plays only the annotated frames at their native rate.
- To exercise the live-rate pipeline or a multi-sweep model later: `keyframes_only:=false` and typically `rate:=20.0`, which publishes every LIDAR_TOP sweep. Markers on non-keyframe sweeps will not have a matching nuScenes sample annotation.
- `rate` is the ROS publish rate, not a resampler of the sensor. You may set a slower rate (for example `rate:=1.0` with keyframes) for debugging; a rate that does not match the selected stream just plays it faster or slower. The node logs the selected mode at startup.

This is **playback** policy, separate from the still-open question of whether `predict()` itself consumes one sweep or a stacked multi-sweep tensor ([§10](#10-open-items-for-cap)). Until Cap says otherwise, each published cloud is one sweep (or one keyframe, which is also a single sweep).

---

## 8. Python inference API (expected from perception)

The ROS node does **not** import OpenPCDet or PyTorch directly. It imports the module named by `perception_module` and expects the following.

### 8.1 Construction

```python
def create_predictor(model: str, precision: str, **kwargs):
    """Return an object with a predict() method.

    model:      "pillar" | "voxel"
    precision:  "fp32" | "fp16"
    kwargs:     may include checkpoint paths, device, etc. The ROS node
                will pass through unknown ROS parameters later if needed.
    """
```

If `create_predictor` is absent, the node will look for a module-level `predict`. That form is harder to use with two namespaced models, so `create_predictor` is the preferred freeze target.

### 8.2 `predict`

```python
import numpy as np

def predict(points: np.ndarray) -> dict:
    """
    points: float32 array of shape [N, C], C >= 4.
            columns 0..3 are x, y, z, intensity in the lidar_top frame,
            meters. Additional columns (ring, time, ...) may be present
            and may be ignored.

    Returns a dict with:
      boxes    : np.ndarray, float32, shape [M, 7]
                 each row is (x, y, z, l, w, h, yaw)
                 geometric center, meters, yaw in radians about +z
                 in the lidar_top frame (see §2)
      scores   : np.ndarray, float32, shape [M]
      labels   : array-like of length M, **string** nuScenes class names
                 (see §9). Not integer indices.
      velocity : np.ndarray, float32, shape [M, 2]
                 each row is (vx, vy) in lidar_top, m/s.
                 Use zeros if the head is disabled, same M.
    """
```

Empty frames are valid: `M = 0` with shape `[0, 7]`, `[0]`, `[]`, `[0, 2]`. The ROS node will still publish empty arrays and a metrics message.

The node may apply `score_threshold` after `predict`. Perception is free to pre-filter, but should not assume the ROS threshold.

### 8.3 Stub behavior (now, until Cap's module is importable)

If the import fails, `centerpoint_node` logs a warning and uses an in-tree stub backend. The stub returns a few **synthetic** boxes (and zero velocity) so RViz and the launch file can be exercised without a GPU or checkpoints. Those boxes are not evaluations and must not be logged as results.

---

## 9. nuScenes class names and marker colors

Use the ten official nuScenes detection names (underscored strings), not display titles.

| `class_id` | RViz color (r, g, b) |
|---|---|
| `car` | 0.20, 0.45, 0.95 |
| `truck` | 0.10, 0.75, 0.85 |
| `bus` | 0.10, 0.60, 0.50 |
| `trailer` | 0.60, 0.30, 0.85 |
| `construction_vehicle` | 0.95, 0.50, 0.10 |
| `pedestrian` | 0.95, 0.15, 0.15 |
| `motorcycle` | 0.95, 0.85, 0.10 |
| `bicycle` | 0.40, 0.90, 0.20 |
| `traffic_cone` | 0.95, 0.75, 0.20 |
| `barrier` | 0.55, 0.55, 0.55 |
| anything else | 0.90, 0.90, 0.90 |

---

## 10. Open items for Cap

Please confirm or correct these in the Nov 14 review. Nothing below has been measured.

1. **Box z:** geometric center vs. OpenPCDet gravity center, per class.
2. **Yaw:** confirm `yaw = 0` along `lidar_top` +x, and that OpenPCDet heading needs no 90° offset and no `(l, w)` swap in the wrapper.
3. **Velocity frame:** `lidar_top` vs. ego / global. This contract assumes `lidar_top`.
4. **Label strings:** official underscored names vs. a different mapping table inside OpenPCDet.
5. **Sweeps:** this contract is one PointCloud2 = one sweep. If the frozen checkpoint expects 10-sweep input, the publisher and API need a follow-up (either the publisher stacks sweeps, or `predict` takes a list of clouds).
6. **Module path and `create_predictor`:** default import is `centerpoint_perception`. Change the ROS param if the package is named something else (`perception`, etc.).
7. **Dummy predictions:** a sample `.bin` / numpy frame plus expected boxes would let the ROS node grow a non-stub integration test before the GPU wrapper lands.

---

## 11. `cmpe249_msgs` definitions (source of truth in-tree)

See `src/cmpe249_msgs/msg/ObjectVelocityArray.msg` and `src/cmpe249_msgs/msg/PerceptionMetrics.msg`. They are reproduced in §3.3 and §3.5.
