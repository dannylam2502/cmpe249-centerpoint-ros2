# Latency and Resource Logging Schema

**Status:** v1 FROZEN Nov 12, 2026 (agreed with Horse; ROS side feat/ros2 @ 8697e97, eval side feat/eval @ 8c20a2e). Any change is a v1.1 bump.  
**From:** Ricku (evaluation / experiments lead)  
**Agreed with:** Horse (ROS 2 / systems lead), Thursday, Nov 12, 2026 (America/Los_Angeles)  
**ROS side:** `ros2_ws` on `feat/ros2` @ `7c4746c` — this document is reconciled with that tree.  
**Purpose:** A single log contract so eval can typeset the system table and accuracy-vs-latency figure without hand-parsing ad-hoc text logs.  
**Not a result:** this is a schema and empty templates. No latency or resource numbers are recorded here.

Producer side (ROS 2, branch `feat/ros2`): `ros2_ws/TOPIC_CONTRACT.md` and the `cmpe249_msgs/PerceptionMetrics` message on `/perception/metrics`. A Python sidecar subscribes to that topic for per-frame records, samples resources with `pynvml` + `psutil` at about 10 Hz, and writes JSONL.

Companion files in `logging_schema/`:

| File | What it is |
|---|---|
| `profiler_run.schema.json` | JSON Schema (draft-07) for the bundled run document |
| `example_run.json` | Schema-shaped stub: metadata present, measurable fields `null`, arrays empty |
| `example_run.jsonl` / `example_frames.jsonl` / `example_resources.jsonl` | JSONL templates (run line only; frame and resource files have zero records) |
| `example_tokens.jsonl` / `example_tokens.csv` / `token_map.template.json` | `<run_id>_tokens.jsonl` join-file shape (empty / all-null) |
| `example_run.csv`, `example_frames.csv`, `example_resources.csv` | CSV headers only |
| `frame_record.template.json`, `resource_record.template.json` | Field shapes with timings and resources `null` |

---

## 1. Design rules

- One **run** = one model × precision × machine × config (plus the ROS rate and the checkpoint actually loaded).
- Three record kinds in the log stream, plus a **token map** file written by the publisher: **run metadata**, **per-frame timing**, **periodic resource samples**, and `<run_id>_tokens.jsonl`.
- Units are explicit in the field name (`_ms`, `_ns`, `_mib`, `_hz`, `_percent`). Memory is always **MiB** (1024² bytes). There are no `_mb` fields.
- **Clocks.** Every stage stamp `t_*_ns` is the steady clock `time.monotonic_ns()` (or the equivalent steady clock in the node if it stamps before the sidecar). UTC wall time is used **only** for `t_wall`, `started_at`, and `finished_at`. Do not subtract two wall-clock stamps and call that e2e.
- `e2e_ms` is **node-internal**: `(t_publish_ns - t_receive_ns) / 1e6` on the steady clock.
- Warmup frames are **recorded** and flagged `warmup: true`, then excluded from the summary. The count of excluded frames is in metadata so the cut is auditable. Do not silently drop them.
- Batch size is 1. Say so in metadata.
- Detector input is best-effort with queue depth 1; dropped frames are by design and **must** be visible in the table (`dropped_frames` on the run/summary, not per frame).
- If a sensor is missing (no NVIDIA GPU, no nvml), write `null` and set `tools` to whatever was actually used. Do not invent 0% GPU util.
- Eval will recompute mean / p50 / p95 from non-warmup frames and compare them to the optional summary block. A mismatch is a blocker, not something to smooth over.

---

## 2. Run-level metadata

Required unless noted.

| Field | Type | Notes |
|---|---|---|
| `schema_version` | string | `"1.0"` (v1, frozen Nov 12, 2026) |
| `record_type` | string | `"run"` (useful in JSONL) |
| `run_id` | string | Unique id; a UUID or `{machine}_{model}_{precision}_{timestamp}` |
| `model` | string | **Specific variant:** `pillar` / `voxel0075` / `voxel01`, filled from launch `eval_model`. A bare `voxel` is **rejected**. The ROS launch param itself stays `pillar`\|`voxel`. |
| `ros_model_param` | string or null | Optional. The ROS param as launched: `pillar` or `voxel`. Must be consistent with `model` (`pillar`↔`pillar`, `voxel0075`/`voxel01`↔`voxel`). |
| `precision` | string | `fp32` / `fp16` |
| `machine` | object | See §2.1 |
| `git_commit` | string or null | Full hash of the code that ran |
| `git_dirty` | bool or null | Optional but recommended |
| `config` | object or null | Score threshold, nsweeps, point range, voxel/pillar size, launch file, node name |
| `checkpoint_sha256` | string or null | SHA-256 of the weight file actually loaded |
| `ros_rate_hz` | number or null | Target LiDAR / play rate |
| `warmup_frames_excluded` | integer | N frames flagged warmup and omitted from summary stats |
| `batch_size` | integer | Must be 1 |
| `dropped_frames` | integer or null | **Cumulative** count of input-queue drops (depth 1, best-effort). Required key on the **run** record (and repeated on the optional **summary**). **Not** a per-frame field; per-frame sequence numbers are `input_seq`. `null` only if not counted. Appears in the system table. |
| `gpu_mem_baseline_mib` | number or null | Device GPU memory sampled **idle**, before the run. Used as the baseline for the table (peak − baseline). |
| `resource_sample_hz` | number or null | Sidecar sample rate; about 10 |
| `topic_in` | string or null | e.g. `/lidar/points` |
| `topic_out` | string or null | e.g. `/detections` |
| `topic_metrics` | string | `/perception/metrics` |
| `tokens_path` | string or null | `<run_id>_tokens.jsonl` (see §7) |
| `clock` | object | See §2.2 |
| `tools` | object | Sidecar collector; see §2.3 |
| `started_at` / `finished_at` | string or null | UTC ISO-8601 wall time only |
| `notes` | string or null | Optional |

### 2.1 `machine`

| Field | Type | Notes |
|---|---|---|
| `id` | string | e.g. `msi-gp65` |
| `hostname` | string | |
| `gpu_name` | string or null | |
| `gpu_mem_total_mib` | number or null | Device total, MiB |
| `cpu_model` | string or null | |
| `host_ram_total_mib` | number or null | MiB |
| `resource_scope` | string or null | `wsl_vm` / `native_linux` / `other` |
| `resource_scope_note` | string or null | **On the MSI, CPU and host RAM figures describe the WSL VM, not Windows.** Set this note whenever `id` is the MSI / `resource_scope` is `wsl_vm`. |

### 2.2 `clock`

```json
{
  "duration": "steady",
  "duration_api": "time.monotonic_ns",
  "wall": "utc",
  "wall_used_for": ["t_wall", "started_at", "finished_at"],
  "e2e": "node_internal_steady_publish_minus_receive",
  "sensor_to_publish": "ros_system_time_at_publish_minus_header_stamp_same_host_only"
}
```

### 2.3 `tools` (Python sidecar)

The agreed collector is a **Python sidecar**, not an in-process C++ logger:

- Subscribes to `/perception/metrics` (`cmpe249_msgs/PerceptionMetrics`; field-level contract in `ros2_ws/TOPIC_CONTRACT.md` on `feat/ros2`).
- Writes per-frame records from that message (steady-clock stage stamps already on the msg, or stamped in the sidecar with `time.monotonic_ns()` consistently — do not mix).
- Samples GPU and host resources with **`pynvml` + `psutil`** at about **10 Hz**.
- Writes **JSONL** (`record_type` `run`, then `frame` / `resource`, optional `summary` at the end).
- Joins `sample_token` from `<run_id>_tokens.jsonl` on `header.stamp` (§7).

```json
{
  "kind": "python_sidecar",
  "subscribes": "/perception/metrics",
  "message_type": "cmpe249_msgs/PerceptionMetrics",
  "topic_contract": "ros2_ws/TOPIC_CONTRACT.md",
  "sample_hz": null,
  "gpu": "pynvml",
  "cpu_ram": "psutil",
  "output": "jsonl"
}
```

`tools.gpu` must be whichever of **`pynvml`** or **`nvidia-smi`** actually ran (not a wish list). If neither ran, set it to `null` and see `tool: "none"` on the resource samples.

On WSL, `gpu_mem_mib` from `pynvml` is **device-wide, not per-process**. That is why a pre-run idle baseline is required and why the table reports peak minus baseline.

With `model:=both`, each detector writes its own log under `{launch_run_id}_pillar` and `{launch_run_id}_voxel`. They share one token-map file whose `run_id` is the **launch** `run_id` (§7).

---

## 3. Per-frame timing records

One record per processed cloud, including warmup.

| Field | Type | Notes |
|---|---|---|
| `record_type` | string | `"frame"` |
| `run_id` | string | Matches metadata |
| `frame_index` | integer | 0-based in the log, including warmup |
| `input_seq` | integer or null | **Per frame.** Input sequence number; gaps are how drops are audited. The cumulative drop count is `dropped_frames` on the run/summary, not on this record. |
| `header_stamp_sec` / `header_stamp_nsec` | integer or null | Optional. Cloud `header.stamp` used to join the token map. |
| `sample_token` | string or null | Filled by the sidecar join (§7). Null if no match, or for untagged live/bag frames. |
| `warmup` | bool | True if this frame is excluded from summary stats |
| `t_receive_ns` | integer | Steady `time.monotonic_ns()`. This is the **detector's receive time of the cloud** (PointCloud2 subscribe), node-internal, and the start of `e2e_ms` (`t_publish_ns - t_receive_ns`). It is not the sidecar's receive time of the metrics message. |
| `t_preprocess_start_ns` / `t_preprocess_end_ns` | integer | Steady. Voxelize / format / copy to device, etc. |
| `t_inference_start_ns` / `t_inference_end_ns` | integer | Steady. Model forward only |
| `t_postprocess_start_ns` / `t_postprocess_end_ns` | integer | Steady. Decode / NMS / to ROS msg |
| `t_publish_ns` | integer | Steady. Detection (and metrics) published |
| `e2e_ms` | number | Node-internal: `(t_publish_ns - t_receive_ns) / 1e6` |
| `preprocess_ms` / `inference_ms` / `postprocess_ms` | number or null | From the matching steady pairs. `inference_ms` is required. |
| `sensor_to_publish_ms` | number or null | **Optional.** ROS **system** time at publish minus `header.stamp`, in ms. Valid **same-host only**. **Null for bag playback** unless `header.stamp` is rewritten at publish time. |
| `n_points` / `n_detections` | integer or null | Optional |

Invariants: steady timestamps are non-decreasing along the pipeline on a single frame (`receive ≤ preprocess_start ≤ ... ≤ publish`). `e2e_ms` must equal the publish−receive span within 0.01 ms.

**End-to-end** in the paper table is `e2e_ms` (node-internal, steady). **Inference-only** is `inference_ms`. Both are required. `sensor_to_publish_ms` is not a substitute for e2e and is not a headline table column.

---

## 4. Periodic resource samples

Independent of frame cadence, at about 10 Hz (`resource_sample_hz`). Not a substitute for per-frame timing. `t_mono_ns` uses the same steady clock as the frames so samples can be aligned.

| Field | Type | Notes |
|---|---|---|
| `record_type` | string | `"resource"` |
| `run_id` | string | |
| `t_wall` | string | UTC ISO-8601 (wall clock only) |
| `t_mono_ns` | integer | `time.monotonic_ns()` |
| `cpu_process_percent` | number or null | Detector PID via `psutil`. Percent of **one core**; can exceed 100 on multi-threaded processes. |
| `cpu_system_percent` | number or null | System-wide, 0–100 across all cores |
| `gpu_util_percent` | number or null | Device SM util (`pynvml`) |
| `gpu_mem_mib` | number or null | Used GPU memory, **MiB**. On WSL this is **device-wide**, not per-process. |
| `host_ram_process_mib` | number or null | Detector process RSS, MiB (`psutil`) |
| `host_ram_system_used_mib` | number or null | System used RAM, MiB (WSL VM memory on the MSI, not Windows) |
| `tool` | string | e.g. `pynvml,psutil`. May be the string `none` when **neither** `psutil` nor `pynvml`/`nvidia-smi` is available. If `tool` is `none`, **every** resource metric on that sample must be `null`; the table shows `—`. |
| `gpu_index` | integer or null | Optional |
| `gpu_temp_c` | number or null | Optional |
| `gpu_clock_mhz` | number or null | Optional |

Paper table reductions (eval computes from samples that overlap non-warmup frames):

- CPU process %: mean of `cpu_process_percent`
- CPU system %: mean of `cpu_system_percent`
- GPU util %: mean
- GPU mem: **peak(`gpu_mem_mib`) − `gpu_mem_baseline_mib`**. If either side is missing, the cell is `—` (do not report raw peak as if it were the delta).
- Host RAM process: **peak** of `host_ram_process_mib`
- Host RAM system used: **peak** of `host_ram_system_used_mib`

---

## 5. Optional summary block

Allowed in the bundled JSON (and as a `record_type: "summary"` JSONL line) so a human can glance at a run. Eval still recomputes from frames/samples.

| Field | Notes |
|---|---|
| `n_frames_total`, `n_frames_warmup`, `n_frames` | Counts |
| `dropped_frames` | Cumulative; same definition as the run record (not per frame). Must be visible in the table. |
| `e2e_mean_ms`, `e2e_p50_ms`, `e2e_p95_ms` | Node-internal e2e |
| `inference_mean_ms`, `inference_p50_ms`, `inference_p95_ms` | |
| `sensor_to_publish_mean_ms`, `sensor_to_publish_p50_ms`, `sensor_to_publish_p95_ms` | Optional; omit or `null` when the per-frame field is null |
| `cpu_process_percent_mean`, `cpu_system_percent_mean` | |
| `gpu_util_percent_mean` | |
| `gpu_mem_baseline_mib`, `gpu_mem_mib_peak`, `gpu_mem_mib_peak_minus_baseline` | Table uses the last of these |
| `host_ram_process_mib_peak`, `host_ram_system_used_mib_peak` | |

Use `null` if a side was not measured. Do not put estimated numbers in this block.

---

## 6. File formats

JSONL is the preferred stream from the sidecar. The bundled JSON is convenient for a closed run (the sidecar or a small combiner may write it at the end). CSV is accepted if a run has to be exported that way.

### 6.1 Bundled JSON (`<run_id>.json`)

```json
{
  "schema_version": "1.0",
  "record_type": "run",
  "frames": [],
  "resource_samples": [],
  "summary": {}
}
```

See `logging_schema/example_run.json` (arrays empty, measurable fields `null`).

### 6.2 JSONL (`<run_id>.jsonl` or split files)

One JSON object per line. First line should be the run metadata (`record_type: "run"`). Later lines are `"frame"` or `"resource"` (and optionally one `"summary"` at the end). Split files `*_frames.jsonl` and `*_resources.jsonl` are also fine if the run metadata is kept next to them as `*_run.json`.

The token map is a **separate** JSONL file, not mixed into this stream (§7).

### 6.3 CSV

UTF-8, header row required:

- `*_run.csv` — one data row of metadata (nested objects flattened with dot keys)
- `*_frames.csv` — one row per frame, header = field names in §3
- `*_resources.csv` — one row per sample, header = field names in §4
- `*_tokens.csv` — optional CSV twin of the token map

Empty templates with headers only are in `logging_schema/`.

---

## 7. Token map: `<run_id>_tokens.jsonl`

The LiDAR publisher writes a sidecar file that maps each published cloud's `header.stamp` to a nuScenes `sample_token`. The metrics sidecar **does not** invent tokens; it **joins** on stamp.

**File name:** `<launch_run_id>_tokens.jsonl` (path recorded in each detector run's `tokens_path`).

With `model:=both`, each detector logs to its own `run_id` (`{launch_run_id}_pillar`, `{launch_run_id}_voxel`) and **both share one token-map file** whose `run_id` is the **launch** `run_id`. A single-detector launch may use the same `run_id` on the map and the frames.

**One JSON object per published PointCloud2:**

| Field | Type | Notes |
|---|---|---|
| `record_type` | string | `"token_map"` |
| `run_id` | string | The launch `run_id`. It must **equal** the frame/run `run_id`, or be a **prefix of it at an `_` boundary** (e.g. `abc` matches `abc_pillar` and `abc_voxel`, but not `abcdef`). |
| `header_stamp_sec` | integer | `header.stamp.sec` |
| `header_stamp_nsec` | integer | `header.stamp.nanosec` |
| `sample_token` | string or null | Official nuScenes sample token when known |

Join key: exact equality of `(header_stamp_sec, header_stamp_nsec)` between the token map and the `header.stamp` carried on `cmpe249_msgs/PerceptionMetrics` (see `ros2_ws/TOPIC_CONTRACT.md` on `feat/ros2` @ `7c4746c`). The shared-file `run_id` rule above is the only relaxation; stamps are never fuzzy-matched. If there is no stamp match, the frame's `sample_token` is `null`. Do not invent a token.

Empty template: `logging_schema/example_tokens.jsonl` (zero records) and `token_map.template.json` (all-null shape).

---

## 8. How eval will use this

- System table columns in `EXPERIMENT_MATRIX.md` §3 and `EVAL_PROTOCOL.md` §6: e2e and inference mean/p50/p95, CPU process and system means, GPU util mean, GPU mem **peak − baseline** (MiB), host RAM process and system peaks (MiB), `dropped_frames`, `n`.
- Accuracy-vs-latency plot: official mAP or NDS vs e2e p50. No plot is a deliverable until both a real DetectionEval run and a real log exist. Until then figures are placeholders watermarked `PLACEHOLDER: no real data`.
- Provenance fields in the log (commit, checkpoint SHA256, machine, model, precision) must match the prediction-dump manifest for the same cell.

Until logs exist, the latency/resource table stays empty (`—`).
