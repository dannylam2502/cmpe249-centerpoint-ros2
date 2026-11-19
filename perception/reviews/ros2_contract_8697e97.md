# Review of Horse's ROS 2 topic contract (8697e97)

**Reviewer:** Cap (perception), Thursday, Nov 12, 2026 (America/Los_Angeles)
**Reviewed:** `/workspace/cmpe249/ros2_ws` branch `feat/ros2` at `8697e97f41fd528bb78e8c2cc44258a25cfdb9ea` (`TOPIC_CONTRACT.md` plus the Humble packages at that commit). Read-only; no commits on `feat/ros2`.
**Compared to:** `/workspace/cmpe249/perception` branch `feat/perception` — `IO_SPEC.md`, `perception/constants.py` (`LABEL_NAMES`, `POINT_COLUMNS`, `BOX_COLUMNS`), and `predict()` on `StubDetector` / `CenterPointDetector`.
**Freeze target:** Friday, Nov 14, 2026.

Horse's draft is detailed and the custom metrics / velocity messages are in good shape. It cannot be frozen as written: wiring `centerpoint_node` to the existing `perception` package would fail or silently infer on the wrong features. The items below are what has to change before Nov 14.

---

## Agreements

These can freeze as-is, or with only a docs update on the perception side.

- **Topic names** at the root namespace: `/lidar/points`, `/detections`, `/detections/markers`, `/detections/velocity`, `/perception/metrics`. Namespacing under `/pillar` and `/voxel` when `model:=both`, with a single absolute `/lidar/points` subscription, is fine.
- **`/lidar/frame_info` and the token map** are new relative to `IO_SPEC.md` and are welcome. Eval joins on `sample_token`; keep exact `(header_stamp_sec, header_stamp_nsec)` matching.
- **Units and axes:** meters, radians, m/s; x forward, y left, z up; yaw about +z, right-handed; `yaw = 0` means the box length axis (`size.x` / `dx`) is along +x. No 90° heading offset and no `(l, w)` swap on the ROS path. The nuScenes wlh swap lives only in `perception.dump_nuscenes`.
- **Box z:** OpenPCDet's nuScenes / unified box is the volumetric (gravity) center, which is the geometric center of the 3D box, for all ten classes. Not KITTI bottom-center. No per-class exception. Horse's geometric-center mapping is correct.
- **Detection3D size and yaw:** `bbox.size.{x,y,z} = (dx, dy, dz) = (length, width, height)` full extents, not half-sizes. Yaw quaternion `qx=0, qy=0, qz=sin(yaw/2), qw=cos(yaw/2)`. `results` length 1; `bbox` is authoritative; `results[0].pose` stays identity; do not stash velocity or size in covariance.
- **Class name strings on the wire:** the ten official underscored nuScenes names (`car`, `truck`, `construction_vehicle`, `bus`, `trailer`, `barrier`, `motorcycle`, `bicycle`, `pedestrian`, `traffic_cone`). Horse's color LUT covers exactly those names. Index order is *not* the LUT table order; it is OpenPCDet / `LABEL_NAMES` order (see mismatch M4).
- **Scores** in `[0, 1]`. Empty frames still publish empty arrays (and a metrics message).
- **Velocity semantics:** `vx, vy` only, LiDAR / `lidar_top` frame, m/s, same length and order as `detections[]`, zeros if the head is missing, published in the same callback with the same header. No `vz`, no angular velocity in v1.
- **Header stamps:** every outgoing detector message copies `header.stamp` from the triggering `/lidar/points` cloud.
- **QoS:** `IO_SPEC.md` did not pin QoS. Accept Horse's table: `/lidar/points` best-effort, volatile, keep-last depth 1; `/lidar/frame_info` reliable depth 10; detections / velocity / markers reliable depth 1; `/perception/metrics` reliable depth 10. Publisher and subscriber already match on the cloud.
- **Latency metrics:** `IO_SPEC.md` left `/perception/metrics` as "Float32 or a small custom msg" for per-frame inference latency. Accept `cmpe249_msgs/PerceptionMetrics`. Headline table column is node-internal `e2e_ms = (t_publish_ns - t_receive_ns) / 1e6` on the detector's `time.monotonic_ns()` clock; `inference_ms` stays in the same message. `sensor_to_publish_ms` is optional / same-host only and is not a headline column. Perception will update `IO_SPEC.md` to cite this message (perception docs only).
- **Model / precision params:** `model:=pillar|voxel` and `precision:=fp32|fp16` match the detector constructors. `voxel` means voxel 0.075 (`cbgs_voxel0075_res3d_centerpoint`). See M8 for `voxel01` / `eval_model`.
- **Marker DELETEALL** at the start of each `MarkerArray` so stale boxes disappear, and LINE_LIST vs CUBE as a launch choice, are acceptable. See M7 for namespace and velocity arrows.

---

## Mismatches

Each item names a concrete resolution and which side changes. "Horse" = `feat/ros2` contract and code. "Perception" = this repo. Implementation notes refer to `8697e97` as written, because several bugs would fire on first integration.

### M1. PointCloud2 fifth field is `ring`, not `time_lag`

**Horse:** required fields are `x, y, z, intensity` (FLOAT32). The fifth official nuScenes bin column is published as `ring`. Optional `time` / `timestamp` "if a later source adds them." Unpack prefers `x,y,z,intensity,ring,time,timestamp` — there is no `time_lag`.

**Perception:** `predict()` requires shape `(N, 5)` with columns `(x, y, z, intensity, time_lag)`. `time_lag` is seconds *behind the current / keyframe sweep* (0 for the current sweep), i.e. OpenPCDet's `timestamp` feature. The zoo checkpoints were trained with that channel populated. Official `.pcd.bin` files *are* `(x, y, z, intensity, ring)`; OpenPCDet drops `ring` and appends `time_lag` after sweep aggregation. A 4-column cloud is rejected; a 5-column cloud whose fifth column is `ring` (0–31) would be accepted by shape and silently inferred as time lag.

**Resolution (Horse changes the publisher and the detector unpack; perception docs relax point_step):**

- Publish fields `x, y, z, intensity, time_lag`, all FLOAT32, `count=1`. Packed 20-byte points are preferred; the detector must keep using field *names and offsets*, not a fixed `point_step`.
- `ring` may be a *sixth* optional field. It must not occupy the fifth model feature.
- The detector unpack must look up `x, y, z, intensity, time_lag` by name. If `time_lag` (or intensity) is missing, pad with 0 and log a warning, as `IO_SPEC.md` already says. Never pass `ring` in as column 4.
- Rename optional `time` / `timestamp` to `time_lag` in the contract so the name matches the feature.

### M2. Multi-sweep aggregation: contract is single-sweep; checkpoints expect 10

**Horse:** one `PointCloud2` = one sweep (or one keyframe). Open item §10.5 leaves stacking to a follow-up. The publisher plays raw bins with no sweep accumulation.

**Perception:** official configs set `MAX_SWEEPS: 10` (current + 9 previous LIDAR_TOP `sample_data`). `predict()` takes **one already-aggregated** `(N, 5)` array. It does not take a list of clouds. Aggregation math is in `perception.sweeps` (transform each prior sweep into the current LiDAR frame, drop near-ego points on priors, set `time_lag`). A live node that only forwards the current sweep may still publish five fields with `time_lag = 0`, but accuracy — especially velocity — will drop.

**Resolution (Horse changes the publisher; perception API stays one array):**

- The **publisher** (or bag prep), not the detector node, accumulates 10 sweeps into a single `/lidar/points` message.
- Default eval / demo path (`keyframes_only:=true`, `rate:=2.0`): for each published keyframe, stack the keyframe plus up to 9 previous LIDAR_TOP `sample_data` frames, padded the same way as OpenPCDet (`fill_trainval_infos`: copy the keyframe if there are no priors, otherwise repeat the last real sweep). Reuse `perception.sweeps.load_nuscenes_lidar` / `aggregate_sweeps` rather than reimplementing the transforms.
- `predict()` remains `points: (N, 5) -> dict`. No list-of-clouds API for this freeze.
- A single-sweep mode (`time_lag = 0` only) can stay as an explicit debug param, with a logged warning that it is not zoo-comparable.

### M3. `predict()` dict shape does not match §8

**Horse §8 / `filter_by_score`:** `boxes` is `(M, 7)` = `(x, y, z, l, w, h, yaw)`; `labels` are **strings**; `velocity` is a separate `(M, 2)`. Anything else raises, and with `fail_soft:=true` the node publishes empty detections.

**Perception (frozen, also used by the eval dumper):**

```
boxes       (M, 9) float32   x, y, z, dx, dy, dz, yaw, vx, vy
scores      (M,)   float32
labels      (M,)   int32     0-based index into label_names
label_names list of the 10 names (constants.LABEL_NAMES)
```

OpenPCDet's head is 1-based (`car=1`); the wrapper already subtracts 1. There is no module-level `predict` and no `create_predictor`. Package name is `perception`, not `centerpoint_perception`. Constructors are `StubDetector(...)` / `CenterPointDetector(model, ckpt, precision, device, ...)`.

**Resolution (Horse amends §8 and `conversions.py`; perception adds a factory only):**

- Do not change the core `predict()` dict. Eval dumps and tests already depend on `(M, 9)` + 0-based ids.
- Horse's node accepts that dict: `boxes[:, :7]` for the Detection3D, `boxes[:, 7:9]` for velocity (or a `velocity` key if present), and `class_id = label_names[int(labels[i])]`. Do **not** `str()` an integer label — at 8697e97 that would publish `"0"` / `"8"` / `"9"` and paint every box the default gray.
- Perception will add `create_predictor(model, precision, **kwargs)` on the `perception` package, returning `CenterPointDetector` or `StubDetector` with the existing `predict()`.
- Horse changes the default `perception_module` from `centerpoint_perception` to `perception`.
- Optional kwargs `ckpt`, `device`, `openpcdet_root` should be forwarded from ROS params when set; otherwise the existing `CHECKPOINT_DIR` / `OPENPCDET_ROOT` defaults are fine for v1.

### M4. Class index order vs name strings

The ten *names* agree. The *index order* must be `LABEL_NAMES`:

| index | name |
|------:|------|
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

Horse's color table is listed in a different order (`bus` before `construction_vehicle`, `pedestrian` before `motorcycle`, etc.). That is harmless if `class_id` is the name string. It is fatal if anyone treats that table order as an id list.

**Resolution (Horse):** map through `label_names` (M3). Keep the color LUT keyed by name, not by position. State in §9 that ROS never interprets a numeric `class_id`.

### M5. Velocity topic type

**Perception `IO_SPEC.md`:** `/detections/velocity` is `std_msgs/Float32MultiArray` with dims `detection × vx_vy`, data `[vx0, vy0, ...]`. A custom message was "preferred later (not required for Nov 19)."

**Horse:** already defines `cmpe249_msgs/ObjectVelocityArray` (`header`, `float32[] vx`, `float32[] vy`), same stamp / frame / order rules.

**Resolution (perception changes `IO_SPEC.md`):** accept Horse's custom message. It is typed, carries a header, and matches the later preference. The Float32MultiArray layout is withdrawn.

### M6. `header.frame_id`: `LIDAR_TOP` vs `lidar_top`

**Perception:** recommended `LIDAR_TOP`, must match detection headers.
**Horse:** `lidar_top` everywhere, including the static `map → lidar_top` TF. The detector hardcodes `frame_id="lidar_top"` rather than copying the cloud's `frame_id`.

**Resolution (perception docs change; Horse makes a small node fix):** freeze ROS `frame_id` as `lidar_top`, documented as the nuScenes `LIDAR_TOP` sensor frame. Perception will update `IO_SPEC.md`. The detector should copy `cloud.header.frame_id` (and stamp) so a mis-set publisher is visible, rather than silently rewriting it.

### M7. Markers: namespace, default style, no velocity arrows

**Perception:** `CUBE` in `ns="centerpoint/boxes"`, plus `ARROW` markers in `ns="centerpoint/velocity"` along `(vx, vy, 0)` (skip or tiny if speed < 0.05 m/s). Lifetime ~0.2 s or DELETEALL.

**Horse:** default `LINE_LIST`, `ns="centerpoint_boxes"`, DELETEALL, lifetime 0, no velocity arrows. `CUBE` is a param.

**Resolution (Horse adds arrows; both accept the rest):** keep LINE_LIST + DELETEALL + lifetime 0 as the launch default (the cloud stays visible through the box). Accept `ns="centerpoint_boxes"`; perception docs will match. Horse should also publish velocity `ARROW` markers in `ns="centerpoint_velocity"` (same header, `id = i+1`) so `vx, vy` are visible in RViz. Numeric values remain on `/detections/velocity`.

### M8. `eval_model=voxel01` would still run voxel 0.075

Launch records `eval_model` as `pillar` / `voxel0075` / `voxel01` for the sidecar, but `centerpoint_node` only receives `model:=pillar|voxel`. Perception's `CenterPointDetector(model="voxel")` always loads the 0.075 checkpoint and yaml. `voxel01` exists in `constants.py` and a shipped yaml name, but it is not wired in the constructor (Nov 15 go/no-go is on 0.075).

**Resolution (both, small):** until perception wires `voxel01`, a voxel run must set `eval_model:=voxel0075` (or equivalent) and must not claim `voxel01`. Longer term, `create_predictor` should accept `pillar` / `voxel` / `voxel0075` / `voxel01` (`voxel` aliases `voxel0075`) and load the matching ckpt, and launch should pass that id through — not only to the logger.

### M9. Score threshold 0.3 vs yaml 0.1 (double cut)

Horse applies `score_threshold` (default **0.3**) in the node *after* `predict()`. Official CenterPoint yaml `SCORE_THRESH` is **0.1**, and that is what `CenterPointDetector` uses unless overridden. The eval dumper's default dump threshold is **0.05**. A ROS default of 0.3 silently drops boxes in `[0.1, 0.3)` that the model already produced.

**Resolution (Horse changes the default):** set the ROS default to `0.1` to match the yaml (or `0.0` to leave the only cut inside `predict()`). Keep the post-`predict()` filter; just do not default it stricter than the head. Demo operators can still raise it. Record the value in the sidecar as already planned.

### M10. Silent stub fallback vs "never mix stub boxes into eval"

**Perception:** on CUDA / construct failure, log and publish empty, and fall back to `StubDetector` only if a param *explicitly* allows it. Never silently mix stub boxes into a recorded eval.

**Horse:** if `perception_module` import fails or the module has no `create_predictor` / `predict`, `load_predictor` logs a warning and uses the in-tree synthetic stub. `fail_soft` defaults `true` and, on a `predict()` exception, publishes empty (that part is fine). `allow_synthetic` on the publisher also defaults `true`.

**Resolution (Horse):** split the behaviors.

- `fail_soft:=true` may publish *empty* detections on an inference exception. Good.
- Add `allow_stub` (default `false` when the metrics logger / an eval run is on; `true` only for bring-up). Import failure or a missing API must not load the synthetic stub unless `allow_stub` is true; otherwise the node should fail loudly.
- The sidecar / metrics message should record `used_stub` (or equivalent) so a stub run cannot be scored as CenterPoint.
- `samples/sample_frame.npy` and `samples/expected_stub.json` are already in this repo for a non-GPU integration test (§10.7).

### M11. `Detection3D.id` left empty

**Perception:** per-frame index as a string (`"0"`, `"1"`, …), not the class name.
**Horse:** empty, reserved for a future tracker.

**Resolution (Horse):** set `id` to the per-frame index string. A later tracker can overwrite or use another field. Cheap, and it gives a stable join key with `/detections/velocity`.

---

## Open questions

1. **20 Hz playback vs 10-sweep stacks.** For `keyframes_only:=false` / `rate:=20.0`, should the publisher emit a sliding 10-sweep aggregate on every LIDAR_TOP sweep (time lag relative to that current sweep), or only aggregate when publishing keyframes? Recommendation: sliding window at whatever rate is playing, so the live-rate pipeline still feeds a 10-sweep tensor. Official NDS comparison stays on keyframes at 2 Hz.
2. **When to wire `voxel01`.** Leave it unplugged until the Nov 15 voxel 0.075 go/no-go, or add the alias in `create_predictor` now? Perception can add the alias quickly if Horse needs the launch matrix to be honest before then.
3. **ROS `score_threshold` default: `0.1` or `0.0`?** See M9. Cap's preference is `0.1` (match yaml). Confirm with Ricku that logged ROS boxes are not used as official dumps (dumps go through `scripts/dump_submission.py` at 0.05).
4. **`n_real_sweeps` on `/lidar/frame_info`?** The eval sidecar already wants a per-sample real-sweep count for failure analysis. Not required for the Nov 14 topic freeze, but cheaper to add a `uint32 n_real_sweeps` now than to retrofit it.
5. **Checkpoint path on the launch file.** v1 can rely on `CHECKPOINT_DIR` / `OPENPCDET_ROOT`. Does Horse want an explicit `ckpt` launch arg before freeze so a voxel01 or custom weight cannot be silently replaced by the default 0.075 file?

---

## Answers to Horse's §10 (short)

1. **Box z:** geometric / gravity center, all classes. No change.
2. **Yaw:** confirmed; no 90° offset, no `(l, w)` swap in the wrapper or on `/detections`.
3. **Velocity frame:** `lidar_top` / LiDAR, confirmed. Global is only for the official JSON dump.
4. **Label strings:** official underscored names, via `label_names[labels[i]]`. See M3–M4.
5. **Sweeps:** 10-sweep aggregated cloud, publisher-side. See M1–M2. Not single-sweep.
6. **Module path:** `perception`, plus `create_predictor`. See M3.
7. **Dummy predictions:** `samples/sample_frame.npy` and `samples/expected_stub.json` already exist (stub `predict()` contract, not Horse's `(M, 7)` + string labels).
