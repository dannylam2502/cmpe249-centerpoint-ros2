# Latency and Resource Logging Schema

**Status:** DRAFT for Horse review (ROS 2 / systems lead)  
**From:** Ricku (evaluation / experiments lead)  
**Date:** Thursday, Nov 12, 2026 (America/Los_Angeles)  
**Purpose:** Agree a single log contract so eval can typeset the system table and accuracy-vs-latency figure without hand-parsing ad-hoc text logs.  
**Not a result:** this is a schema and empty templates. No latency or resource numbers are recorded here.

Please comment on field names, clocks, units, and whether JSONL + CSV as specified is easy to emit from the Humble node / profiler. Once we agree, this draft becomes the frozen contract (target: in time for the first pillar profiler logs, plan says Nov 16–18).

Companion files in `logging_schema/`:

| File | What it is |
|---|---|
| `profiler_run.schema.json` | JSON Schema (draft-07) for the bundled run document |
| `example_run.json` | Schema-shaped stub: metadata filled with nulls / empty arrays, no fabricated values |
| `example_frames.jsonl` / `example_resources.jsonl` | JSONL templates (one commented schema line + no data rows in the CSV twins) |
| `example_run.csv`, `example_frames.csv`, `example_resources.csv` | CSV headers only |

---

## 1. Design rules

- One **run** = one model × precision × machine × config (plus the ROS rate and the checkpoint actually loaded).
- Three record kinds: **run metadata**, **per-frame timing**, **periodic resource samples**.
- Units are explicit in the field name (`_ms`, `_ns`, `_mb`, `_hz`, `_percent`).
- Wall-clock timestamps are UTC ISO-8601. Durations are computed from a **steady / monotonic** clock (document which API: e.g. `rclcpp::Clock(RCL_STEADY_TIME)` or `time.monotonic_ns()`). Do not subtract two wall-clock stamps and call that e2e.
- Warmup frames are **recorded** and flagged `warmup: true`, then excluded from the summary. The count of excluded frames is in metadata so the cut is auditable. Do not silently drop them.
- Batch size is 1. Say so in metadata.
- If a sensor is missing (no NVIDIA GPU, no nvml), write `null` and set `tools` to whatever was actually used. Do not invent 0% GPU util.
- Eval will recompute mean / p50 / p95 from non-warmup frames and compare them to the optional summary block. A mismatch is a blocker, not something to smooth over.

---

## 2. Run-level metadata

Required unless noted.

| Field | Type | Notes |
|---|---|---|
| `schema_version` | string | `"1.0-draft"` until we freeze |
| `record_type` | string | `"run"` (useful in JSONL) |
| `run_id` | string | Unique id; a UUID or `{machine}_{model}_{precision}_{timestamp}` |
| `model` | string | `pillar` / `voxel0075` / `voxel01` |
| `precision` | string | `fp32` / `fp16` |
| `machine` | object | `id` (e.g. `msi-gp65`), `hostname`, `gpu_name`, `gpu_mem_total_mb`, `cpu_model`, `host_ram_total_mb` |
| `git_commit` | string | Full hash of the code that ran |
| `git_dirty` | bool | Optional but recommended |
| `config` | object | Free-form but should include score threshold, nsweeps, point range, voxel/pillar size, launch file, node name |
| `checkpoint_sha256` | string | SHA-256 of the weight file actually loaded |
| `ros_rate_hz` | number | Target LiDAR / play rate (e.g. 10 or 20). Actual rate can go in summary later. |
| `warmup_frames_excluded` | integer | N frames flagged warmup and omitted from summary stats |
| `batch_size` | integer | Must be 1 for this project |
| `topic_in` | string | e.g. `/lidar/points` |
| `topic_out` | string | e.g. `/detections` |
| `clock` | object | `{ "duration": "steady", "wall": "system/utc", "api": "..." }` |
| `tools` | object | What collected resources, e.g. `{ "gpu": "pynvml", "cpu_ram": "psutil" }` or `"nvidia-smi"` |
| `started_at` / `finished_at` | string | UTC ISO-8601, nullable until the run ends |
| `notes` | string | Optional |

---

## 3. Per-frame timing records

One record per processed cloud, including warmup.

| Field | Type | Notes |
|---|---|---|
| `record_type` | string | `"frame"` |
| `run_id` | string | Matches metadata |
| `frame_index` | integer | 0-based in the log, including warmup |
| `sample_token` | string or null | nuScenes sample token when the source is the official publisher / bag with tokens; null for untagged live/bag frames |
| `warmup` | bool | True if this frame is excluded from summary stats |
| `t_receive_ns` | integer | Monotonic ns: PointCloud2 received |
| `t_preprocess_start_ns` / `t_preprocess_end_ns` | integer | Voxelize / format / copy to device, etc. |
| `t_inference_start_ns` / `t_inference_end_ns` | integer | Model forward only |
| `t_postprocess_start_ns` / `t_postprocess_end_ns` | integer | Decode / NMS / to ROS msg |
| `t_publish_ns` | integer | Detection message published |
| `e2e_ms` | number | `(t_publish_ns - t_receive_ns) / 1e6` |
| `preprocess_ms` | number | From the preprocess pair |
| `inference_ms` | number | From the inference pair |
| `postprocess_ms` | number | From the postprocess pair |
| `n_points` | integer or null | Optional, useful for density ablations |
| `n_detections` | integer or null | Optional |

Invariants: timestamps are non-decreasing along the pipeline on a single frame (`receive ≤ preprocess_start ≤ ... ≤ publish`). `e2e_ms` must equal the publish−receive span within a small rounding tolerance (propose 0.01 ms).

**End-to-end** in the paper table is `e2e_ms`. **Inference-only** is `inference_ms`. Both are required.

---

## 4. Periodic resource samples

Independent of frame cadence (propose 5–10 Hz, record the actual `sample_hz`). Not a substitute for per-frame timing.

| Field | Type | Notes |
|---|---|---|
| `record_type` | string | `"resource"` |
| `run_id` | string | |
| `t_wall` | string | UTC ISO-8601 |
| `t_mono_ns` | integer | Same monotonic clock as the frames, so we can align |
| `cpu_percent` | number or null | Document the basis in run metadata: process vs system. Prefer the **detector process** plus a system total if cheap. If only one is available, say which. |
| `gpu_util_percent` | number or null | Device SM util |
| `gpu_mem_mb` | number or null | Used GPU memory, **MB** (decimal 1e6 or MiB? — proposal: **MiB (1024^2)**, field kept as `gpu_mem_mb` for brevity; confirm) |
| `host_ram_mb` | number or null | Process RSS in MiB, same unit question as above |
| `tool` | string | `pynvml`, `nvidia-smi`, `psutil`, or a comma-joined list |
| `gpu_index` | integer or null | |

If Horse prefers a single unit name, we can rename to `_mib` before freeze.

Paper table reductions (eval will compute from samples that overlap non-warmup frames):

- CPU %: mean
- GPU util %: mean
- GPU mem: **peak**
- Host RAM: **peak**

---

## 5. Optional summary block

Allowed in the bundled JSON (and as a `record_type: "summary"` JSONL line) so a human can glance at a run. Eval still recomputes from frames/samples.

Fields: `n_frames_total`, `n_frames_warmup`, `n_frames` (counted), `e2e_mean_ms`, `e2e_p50_ms`, `e2e_p95_ms`, `inference_mean_ms`, `inference_p50_ms`, `inference_p95_ms`, `cpu_percent_mean`, `gpu_util_percent_mean`, `gpu_mem_mb_peak`, `host_ram_mb_peak`. Use `null` if a side was not measured. Do not put estimated numbers in this block.

---

## 6. File formats

All three formats are accepted. JSONL is the preferred stream from a running node; the bundled JSON is convenient for a closed run; CSV is fine if that is easier to dump from a C++ logger.

### 6.1 Bundled JSON (`<run_id>.json`)

```json
{
  "schema_version": "1.0-draft",
  "record_type": "run",
  "...run metadata...": true,
  "frames": [ { "record_type": "frame", "...": true } ],
  "resource_samples": [ { "record_type": "resource", "...": true } ],
  "summary": { }
}
```

See `logging_schema/example_run.json` (arrays empty, measurable fields `null`).

### 6.2 JSONL (`<run_id>.jsonl` or split files)

One JSON object per line. First line should be the run metadata (`record_type: "run"`). Later lines are `"frame"` or `"resource"` (and optionally one `"summary"` at the end). Split files `*_frames.jsonl` and `*_resources.jsonl` are also fine if the run metadata is duplicated or kept next to them as `*_run.json`.

### 6.3 CSV

Three files, UTF-8, header row required:

- `*_run.csv` — one data row of metadata (nested objects flattened with dot keys: `machine.id`, `clock.duration`, `tools.gpu`, …)
- `*_frames.csv` — one row per frame, header = field names in §3
- `*_resources.csv` — one row per sample, header = field names in §4

Empty templates with headers only are in `logging_schema/`.

---

## 7. How eval will use this

- System table columns in `EXPERIMENT_MATRIX.md` §3 and `EVAL_PROTOCOL.md` §6.
- Accuracy-vs-latency plot: official mAP or NDS vs e2e p50 (and a second series for inference p50 if useful). No plot is a deliverable until both a real DetectionEval run and a real log exist. Until then figures are placeholders watermarked `PLACEHOLDER: no real data`.
- Provenance fields in the log (commit, checkpoint SHA256, machine, model, precision) must match the prediction-dump manifest for the same cell.

---

## 8. Open questions for Horse

1. Is a steady ROS clock plus UTC wall stamps workable in the Humble node, or do you already have a different timer?
2. Process-only CPU/RAM vs system-wide — which can you emit reliably on MSI WSL and (if it exists) HPC?
3. Confirm GPU memory in **MiB**, and whether `pynvml` is acceptable inside the node or you would rather scrape `nvidia-smi` at 5–10 Hz from a sidecar.
4. JSONL from the node vs a short Python sidecar that subscribes to `/perception/metrics` and samples resources — either is fine if the schema is honored.
5. Any extra fields you already know you want (queue depth, dropped frames, temperature) can be added as optional keys; eval will ignore unknowns.

Until this draft is agreed and logs exist, the latency/resource table stays empty (`—`).
