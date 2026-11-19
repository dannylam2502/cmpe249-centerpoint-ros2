# Topic contract — CenterPoint + ROS 2 Humble

**Status:** DRAFT for Nov 14 freeze. Cap's review and `IO_SPEC.md` at `feat/perception` `6e97e3d` are applied here; still needs the joint freeze.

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

1. The `predict()` API: `boxes` is `(M, 9)` as `(x, y, z, dx, dy, dz, yaw, vx, vy)` in [§8](#8-python-inference-api-expected-from-perception).
2. That `vx, vy` are in the `lidar_top` frame, meters per second, on `/detections/velocity` ([§3.3](#33-detectionsvelocity--decision)).
3. nuScenes class name strings via `label_names[labels[i]]` ([§9](#9-nuscenes-class-names-and-marker-colors)).
4. The publisher stacks **10 sweeps** (current + 9 previous, OpenPCDet padding) into one `PointCloud2`; `predict()` takes a single `(N, 5)` array.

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
| Required fields | `x`, `y`, `z`, `intensity`, `time_lag`, all `FLOAT32` (`PointField.datatype = 7`), `count=1`, little-endian |
| `time_lag` | Seconds **behind** the current / keyframe sweep (0 for the current sweep). This is OpenPCDet's `timestamp` feature. It is not a UNIX timestamp and it is not the official bin's fifth column. |
| nuScenes `ring` field | Official LIDAR_TOP `.pcd.bin` fifth column is `ring`. The publisher **drops** it at load (`reshape(-1, 5)[:, :4]`). `ring` may exist only as a sixth optional field; it is never the 5th published field and is never passed to `predict()`. |
| Point step | 20 bytes (5 × 4) packed is preferred; the detector looks up fields **by name and offset**, not a fixed step. |
| Layout | Unorganized: `height = 1`, `width = N`, `is_dense = true` (no NaN points) |
| Units | meters; intensity is the raw nuScenes intensity value, not renormalized by this node |
| Source file format | Official nuScenes LIDAR_TOP `.pcd.bin` is little-endian `float32` with **exactly 5 values per point**: `(x, y, z, intensity, ring)`. Load with `np.fromfile(path, dtype=np.float32).reshape(-1, 5)`. A file whose length is not divisible by 5 is rejected. Then drop `ring`. |
| Sweep stacking | The **publisher** (not the detector) stacks `nsweeps` (default 10: current + 9 previous via the `sample_data` `prev` chain). Prior sweeps are transformed into the current LIDAR_TOP frame (ego-motion compensation) and tagged with `time_lag = (t_current - t_sweep)` seconds. Short chains are padded the OpenPCDet `fill_trainval_infos` way (copy the keyframe if there are no priors, otherwise repeat the last real prior). `/lidar/frame_info.n_real_sweeps` is the count of real priors, not including the current frame or pads. `nsweeps:=1` is a debug single-sweep publish (`time_lag=0` only); it is not zoo-comparable. When `keyframes_only:=false`, the same sliding window is applied at each 20 Hz sweep. |

The detector unpacks `x,y,z,intensity,time_lag` **by field name**. If `intensity` or `time_lag` is missing, it pads 0 and logs a warning. If a `ring` field is present, it is ignored. Never treat `ring` as column 4.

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
    id                                  # per-frame index as a string ("0", "1", ...); not a class name
    bbox
      center                            # geometry_msgs/Pose of the geometric box center
        position.{x,y,z}                # meters, lidar_top
        orientation.{x,y,z,w}           # yaw about +z as a quaternion (see below)
      size.{x,y,z}                      # dx, dy, dz = length, width, height in meters (not half-sizes)
    results[0]                          # exactly one hypothesis per box in this project
      hypothesis.class_id               # name string, label_names[labels[i]], e.g. "car" (never str(int))
      hypothesis.score                  # float64, typically [0, 1]
      pose.pose                         # same pose as bbox.center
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

`bbox` is authoritative for location and size. `results[0].pose.pose` is a copy of `bbox.center` (IO_SPEC). **Do not** encode velocity, yaw, or size in `ObjectHypothesisWithPose.pose.covariance`. That field is not a side channel.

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

Every published array starts with a `DELETEALL` in each namespace so stale markers disappear when the count drops.

**Boxes** (`ns="centerpoint/boxes"`, `id=i`, `action=ADD`). Launch default is `LINE_LIST` (twelve edges / 24 points already in `lidar_top`, `scale.x` = line width, default `0.08`, color by class name in [§9](#9-nuscenes-class-names-and-marker-colors)) so the cloud stays visible through the box. `marker_style:=cube` publishes `CUBE` markers instead (pose = box pose, `scale={dx,dy,dz}`, alpha ~0.4), matching Cap's IO_SPEC suggestion.

**Velocity** (`ns="centerpoint/velocity"`, `id=i`, `type=ARROW`). Shaft from the box center along `(vx, vy, 0)`. If speed < 0.05 m/s the arrow is suppressed (tiny / transparent shaft). This is how velocity is *visible* in RViz; the numeric values live on `/detections/velocity`.

### 3.5 `/perception/metrics` — decision

Aligned with Ricku's **LOGGING_SCHEMA.md v1** (`schema_version` `"1.0"`, eval commit `01412ce`). The paper table's end-to-end number is **node-internal** `e2e_ms` on the steady clock, not wall-clock `now - stamp`.

**Decision:** publish `cmpe249_msgs/PerceptionMetrics`. The `metrics_logger` sidecar subscribes and writes JSONL. All `t_*_ns` fields are `time.monotonic_ns()` in the **detector process** (copied by the sidecar; do not mix with a second clock).

```
# cmpe249_msgs/PerceptionMetrics
std_msgs/Header header              # stamp + frame copied from the input cloud
uint64 t_receive_ns                 # steady: cloud received in the detector
uint64 t_preprocess_start_ns
uint64 t_preprocess_end_ns
uint64 t_inference_start_ns
uint64 t_inference_end_ns
uint64 t_postprocess_start_ns
uint64 t_postprocess_end_ns
uint64 t_publish_ns                 # steady: just after Detection3DArray is published
float32 preprocess_ms               # from the preprocess pair
float32 inference_ms                # from the inference pair (required in the log)
float32 postprocess_ms
float32 e2e_ms                      # (t_publish_ns - t_receive_ns) / 1e6
float32 sensor_to_publish_ms        # ROS system time at publish minus header.stamp, ms; NaN if invalid
uint32 input_seq
bool input_seq_valid                # false if /lidar/frame_info was missing for this stamp
uint32 dropped_frames               # cumulative, inferred from input_seq gaps (baseline = first valid seq)
uint32 n_points
uint32 n_detections
string model                          # factory name: pillar | voxel0075 | stub
string precision
bool used_stub                        # true if boxes came from StubDetector / in-tree stub
```

`sensor_to_publish_ms` is optional, same-host only, and is **not** a headline table column. The sidecar writes it as JSON `null` for bag playback (`bag_playback:=true`, set automatically when `source:=bag`). On the ROS message, invalid values are IEEE NaN (zero stamp, negative delta beyond 1 ms skew, or delta > 1 hour, e.g. leftover dataset-epoch stamps). The JSONL writer converts NaN to `null`.

### 3.6 `/lidar/frame_info` and `<run_id>_tokens.jsonl` — sequence and tokens

ROS 2 `std_msgs/Header` has no `seq`. The publisher therefore emits a small reliable side topic and a token-map file.

**Topic** `/lidar/frame_info` (`cmpe249_msgs/LidarFrameInfo`), published immediately **before** each `/lidar/points` cloud, same `header.stamp` and `frame_id`:

```
std_msgs/Header header
uint32 seq                  # monotonically increasing from 0; does not reset when the scene loops
string sample_token         # nuScenes *sample* token (eval join key); empty if unknown/synthetic
string sample_data_token    # LIDAR_TOP sample_data token; empty if unknown
bool is_key_frame
bool synthetic
uint32 n_real_sweeps            # real prior sweeps stacked; excludes current frame and OpenPCDet pads
```

The detector caches these by `(stamp.sec, stamp.nanosec)` (last 512) and fills `input_seq` / `dropped_frames`. If the cache misses, `input_seq_valid` is false, `input_seq` is ignored, and the sidecar writes `input_seq: null`.

**Token map file** `<run_id>_tokens.jsonl` (publisher, separate from the profiler stream), one object per published cloud, **exactly** the v1 fields:

```
{"record_type":"token_map","run_id":"...","header_stamp_sec":...,"header_stamp_nsec":...,"sample_token":... or null}
```

The sidecar joins `sample_token` onto each frame record by **exact** equality of `(header_stamp_sec, header_stamp_nsec)` with `PerceptionMetrics.header.stamp`. No fuzzy match, no invented tokens. Synthetic clouds get `sample_token: null`.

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
| `/lidar/points` | **Best effort** | Volatile | Keep last | **1** | Not the default Sensor Data profile (depth 5). Depth 1 means a slow detector **drops** stale clouds instead of queuing them, so node-internal `e2e_ms` stays honest. Drops are visible as `dropped_frames`. |
| `/lidar/frame_info` | Reliable | Volatile | Keep last | 10 | Same stamp as the paired cloud; must not drop when the depth-1 cloud is shed. |
| `/detections` | Reliable | Volatile | Keep last | 1 | Full array per frame; only the latest matters. |
| `/detections/velocity` | Reliable | Volatile | Keep last | 1 | Same as `/detections`. |
| `/detections/markers` | Reliable | Volatile | Keep last | 1 | Reliable so `DELETEALL` is not dropped. |
| `/perception/metrics` | Reliable | Volatile | Keep last | 10 | Depth 10 so the sidecar can be a few frames late. |

Do not pair a reliable cloud publisher with this best-effort subscriber, or the session will not connect. Bags recorded of `/lidar/points` should be played with a compatible (best-effort, volatile) QoS; Humble `ros2 bag play` offers the recorded QoS by default.

---

## 6. Timestamps and end-to-end latency

**Clocks (v1, matches LOGGING_SCHEMA.md).** Stage stamps `t_*_ns` are the steady clock `time.monotonic_ns()` in the detector. UTC wall time is used only for the sidecar's `t_wall`, `started_at`, and `finished_at`. Do not subtract two wall-clock stamps and call that e2e.

**Detector rule (normative):** every outgoing message header (`/detections`, `/detections/velocity`, `/detections/markers`, `/perception/metrics`) copies `header.stamp` **and** `header.frame_id` from the triggering `/lidar/points` cloud (do not hardcode a different id). The publisher's default `frame_id` is `lidar_top`.

```
e2e_ms = (t_publish_ns - t_receive_ns) / 1e6    # node-internal, steady; paper table column
sensor_to_publish_ms = ros_system_time_at_publish - header.stamp   # optional, same-host only
```

`e2e_ms` must match the publish−receive span within 0.01 ms.

**Publisher stamp modes** (parameter `stamp_mode` on `nuscenes_publisher`):

| Mode | Behavior | Use |
|---|---|---|
| `publish_time` (default, **required for the profiler**) | `header.stamp` is the ROS time (`now()`) when the cloud is published | Unique join key for the token map; makes `sensor_to_publish_ms` a same-host transport+compute delta. |
| `shifted` | First played frame is stamped `now`; later frames keep the original inter-frame deltas from nuScenes | Non-default. Not the profiler path. |
| `dataset` | Raw nuScenes `sample_data.timestamp` (Unix epoch microseconds) | Bag-to-dataset alignment only. `sensor_to_publish_ms` will be NaN / JSON null (delta of years). |

This draft does not report any measured latency. Numbers only come from a run on Humble (MSI and/or HPC) after the pipeline is up.

---

## 7. Node parameters

### 7.1 `centerpoint_node` (`centerpoint_ros`)

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `model` | string | `pillar` | ROS param: `pillar` or `voxel`. **Not** passed through raw: `voxel` is mapped to `create_predictor('voxel0075', ...)`. Bare `'voxel'` is rejected by Cap's factory. |
| `eval_model` | string | `''` | Factory / logger variant: `pillar` or `voxel0075`. Empty + `model:=pillar` → `pillar`; empty + `model:=voxel` → `voxel0075`. `voxel01` is hidden (NotImplementedError until after Nov 15). Bare `voxel` is rejected. |
| `precision` | string | `fp32` | `fp32` or `fp16`. |
| `device` | string | `cuda` | Torch device for a real model. Stub integration uses `cpu`. |
| `score_threshold` | double | `0.1` | Applied in the ROS node **after** `predict()`. Boxes with `score < threshold` are dropped before publish. Matches the official yaml `SCORE_THRESH`. |
| `perception_module` | string | `perception` | Import path of Cap's package (`create_predictor`). |
| `ckpt_pillar` / `cfg_pillar` | string | `''` | Explicit pillar checkpoint and config paths. No `CHECKPOINT_DIR` / `OPENPCDET_ROOT` / packaged default lookup. |
| `ckpt_voxel0075` / `cfg_voxel0075` | string | `''` | Explicit voxel0075 checkpoint and config paths (same rule). Generic `ckpt` / `cfg` are also accepted; model-specific launch args win. |
| `allow_stub` | bool | `false` | If true, `create_predictor` may return `StubDetector` when a real model cannot be built. Import failure without this flag is an error; with `fail_soft` the node publishes **empty** arrays, never silent stub boxes. |
| `force_stub` | bool | `false` | Call `create_predictor('stub', device='cpu')` explicitly. Cap returns `StubDetector` even if `allow_stub` is false. Synthetic; not for eval. |
| `points_topic` | string | `/lidar/points` | Absolute input topic. |
| `frame_info_topic` | string | `/lidar/frame_info` | Absolute side channel for `seq` / sample token. |
| `marker_style` | string | `line_list` | `line_list` or `cube`. |
| `marker_line_width` | double | `0.08` | Meters, `LINE_LIST` only. |
| `fail_soft` | bool | `true` | On inference exception, log and publish empty detections rather than crashing the node. |

Launch forwards these as explicit arguments (no env magic). The sidecar records the resolved checkpoint path and its SHA-256, plus the launched `fail_soft`, `allow_stub`, `allow_synthetic`, and `force_stub` flags. `used_stub` on the run record starts from `force_stub` and is updated on close if any frame's `PerceptionMetrics.used_stub` was true (for example an `allow_stub` fallback). A `fail_soft` load failure publishes empty detections, not stub boxes, so `used_stub` stays false; the recorded `fail_soft` flag is what distinguishes that from a real empty-frame run. Official logged-run scripts pass `fail_soft:=false` and `allow_synthetic:=false`.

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
| `run_id` | string | auto | Shared with the sidecar when launched together. Used in `<run_id>_tokens.jsonl`. |
| `tokens_output_dir` | string | `logs` | Directory for the token map. Empty disables the file. |
| `nsweeps` | int | `10` | Current + (`nsweeps-1`) previous LIDAR_TOP frames, ego-motion compensated, OpenPCDet padded. `1` is debug-only. |

**Keyframe vs sweep playback (normative choice, please read).** nuScenes LIDAR_TOP is captured at **20 Hz**. Annotated 3D boxes exist only on **keyframes at 2 Hz** (the `sample` / `samples/LIDAR_TOP` records, `is_key_frame = true`). Intermediate sweeps live under `sweeps/LIDAR_TOP` and have no sample-level boxes.

- Default, and what to use for eval, marker-to-annotation alignment, and the first demo: `keyframes_only:=true` and `rate:=2.0`. This plays only the annotated frames at their native rate.
- To exercise the live-rate pipeline or a multi-sweep model later: `keyframes_only:=false` and typically `rate:=20.0`, which publishes every LIDAR_TOP sweep. Markers on non-keyframe sweeps will not have a matching nuScenes sample annotation.
- `rate` is the ROS publish rate, not a resampler of the sensor. You may set a slower rate (for example `rate:=1.0` with keyframes) for debugging; a rate that does not match the selected stream just plays it faster or slower. The node logs the selected mode at startup.

This is **playback** policy. Independently, each published `/lidar/points` cloud is already a stacked `nsweeps` tensor in the current LIDAR_TOP frame (`predict()` takes that single `(N, 5)` array; it does not take a list of clouds).

### 7.3 `metrics_logger` sidecar

Subscribes to `/perception/metrics` (or a namespaced topic), joins tokens, samples resources at about 10 Hz (`pynvml` + `psutil` when present), and writes `<run_id>.jsonl` (run record first, then `frame` / `resource`, optional `summary` last) plus a bundled `<run_id>.json` on shutdown. Schema version is `"1.0"`.

Memory fields use `_mib` (1024² bytes). There are no `_mb` fields. `gpu_mem_baseline_mib` is **run metadata**, sampled idle before the first frame, not a per-sample field. On WSL, `gpu_mem_mib` is device-wide; the table uses peak − baseline.

`cpu_process_percent` is the detector PID via `psutil`, percent of **one core** (can exceed 100). `cpu_system_percent` is system-wide 0–100. Unavailable sensors are JSON `null`, never a placeholder 0. The first CPU sample after process attach is also `null` (psutil's first reading is meaningless).

`machine.resource_scope` is `wsl_vm` / `native_linux` / `other`. Whenever the MSI / `wsl_vm` is in use, `resource_scope_note` is: "On the MSI, CPU and host RAM figures describe the WSL VM, not Windows."

Run-metadata `model` is the specific variant `pillar` / `voxel0075` / `voxel01` from launch `eval_model`, not the ROS detector param. The ROS param stays `pillar|voxel` and is recorded as `ros_model_param`. The sidecar **refuses to start** if a voxel run is missing `eval_model` or if `eval_model` is the bare string `voxel`.

First `warmup_frames` (default 10) frame records have `warmup: true` and are logged, then excluded from the summary. Cumulative `dropped_frames` is required on the **run** record and the **summary** only (null only if never counted); it is not a per-frame field. Per-frame sequence numbers are `input_seq`.

If neither psutil nor a GPU collector is available, resource `tool` is `"none"` and every resource metric in that sample is JSON `null`.

With `model:=both`, loggers use `{launch_run_id}_pillar` / `{launch_run_id}_voxel` and share one token map whose `run_id` is the launch id (equal to, or a prefix of, the frame `run_id` at an `_` boundary). Join remains exact `(header_stamp_sec, header_stamp_nsec)`.

`t_receive_ns` is the detector's steady-clock time when the cloud is received, not when the sidecar later receives the metrics message.

See Ricku's `LOGGING_SCHEMA.md` v1 for the full field list.

---

## 8. Python inference API (Cap, `feat/perception` `6e97e3d`)

The ROS node does **not** import OpenPCDet or PyTorch directly. It imports the module named by `perception_module` (default `perception`) and calls `create_predictor`. Cap's factory does **not** consult `CHECKPOINT_DIR`, `OPENPCDET_ROOT`, or packaged default weight paths.

### 8.1 Construction

```python
from perception import create_predictor, LABEL_NAMES

# model is 'pillar' | 'voxel0075' | 'voxel01' | 'stub'.
# 'voxel01' raises NotImplementedError until after the Nov 15 go/no-go.
# Unknown names (including bare 'voxel') raise ValueError.
det = create_predictor(
    model="pillar",            # when the ROS param is model:=voxel, pass 'voxel0075'
    precision="fp32",
    device="cuda",
    allow_stub=False,
    ckpt_pillar=".../cbgs_dyn_pp_centerpoint.pth",
    cfg_pillar=".../cbgs_dyn_pp_centerpoint.yaml",
    # or ckpt_voxel0075= / cfg_voxel0075=, or generic ckpt= / cfg=
)
# Bring-up only: create_predictor(..., allow_stub=True) or model="stub"
# (device="cpu") returns StubDetector. Do not use that path for a recorded eval.
```

If `create_predictor` is absent, the node will try `StubDetector` / `CenterPointDetector` on the package, then a module-level `predict`. The factory is the freeze target.

### 8.2 `predict`

```python
out = det.predict(points)  # points: np.ndarray[N, 5]  x,y,z,intensity,time_lag
# out["boxes"]       (M, 9) float32  x,y,z,dx,dy,dz,yaw,vx,vy
# out["scores"]      (M,)   float32
# out["labels"]      (M,)   int32    0-based index into out["label_names"]
# out["label_names"] list of 10 nuScenes names (see §9 / perception.constants.LABEL_NAMES)
```

`class_id` on `/detections` is the **name string**, `label_names[labels[i]]` (e.g. `"car"`). Do not publish `str(labels[i])`. Color LUTs are keyed by name, not by a local index order.

A legacy `(M, 7)` box array plus a separate `velocity` `(M, 2)` is still accepted by the ROS node. Empty frames are valid (`M = 0`); the node still publishes empty arrays and a metrics message.

The node applies `score_threshold` (default 0.1) after `predict`. Perception is free to pre-filter, but should not assume the ROS threshold.

OpenPCDet itself emits 1-based ids (`car=1`). Cap's wrapper already subtracts 1. Do not subtract again.

### 8.3 Stub behavior

`create_predictor(model='stub', device='cpu')` always returns `StubDetector`, even if `allow_stub` is false. `allow_stub=True` is the only way the factory will *fall back* to the stub when a real model cannot be built.

If the import fails and `allow_stub` is false, the node errors (or, with `fail_soft`, publishes **empty** arrays and logs). It never silently substitutes stub boxes. When stub boxes are used, `PerceptionMetrics.used_stub` is true and the sidecar marks the run / frames so they cannot be mistaken for an eval result.

Cap ships a handoff sample that needs no GPU: `samples/sample_frame.npy` and `samples/expected_stub.json`.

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

## 10. Alignment with Cap (`IO_SPEC.md` at `6e97e3d`)

The items that were open in the first draft are resolved against Cap's review and `IO_SPEC.md`. Remaining work is the Nov 14 joint freeze, not API disagreement.

| Item | Resolution |
|---|---|
| Box z | Geometric center, meters, LiDAR frame (IO_SPEC). |
| Yaw | About +z, OpenPCDet convention; ROS quaternion `qz=sin(yaw/2), qw=cos(yaw/2)`. No 90° offset. ROS `bbox.size` stays `(dx, dy, dz)`; the wlh swap is only in Ricku's global-frame dump. |
| Velocity frame | `vx, vy` in LIDAR_TOP; no `vz`. Companion topic `/detections/velocity`. |
| Labels | 0-based indices into frozen `LABEL_NAMES`; publish the name string. Color LUT is keyed by name. |
| Sweeps | Publisher stacks 10 sweeps (OpenPCDet padding); `predict()` takes one `(N, 5)` cloud. `n_real_sweeps` is on `/lidar/frame_info`. |
| Module / factory | Package `perception`, `create_predictor` as in §8. Launch-style `ckpt_pillar` / `cfg_pillar` / `ckpt_voxel0075` / `cfg_voxel0075` (or generic `ckpt` / `cfg`). No env lookup. `voxel01` hidden until after Nov 15. |
| Dummy predictions | `perception/samples/sample_frame.npy` + `expected_stub.json`. |

`voxel01` stays hidden in this ROS launch until Cap wires it.

## 11. `cmpe249_msgs` definitions (source of truth in-tree)

See `src/cmpe249_msgs/msg/` (`PerceptionMetrics.msg`, `LidarFrameInfo.msg`, `ObjectVelocityArray.msg`). They are reproduced in §3.3, §3.5, and §3.6.
