# Evaluation Protocol

**Project:** CMPE-249 FA26, Real-Time 3D Object Detection Using CenterPoint and ROS 2  
**Option:** 1 — Apply & Evaluate (no training)  
**Role:** Evaluation / experiments lead (Ricku)  
**Date:** Thursday, Nov 12, 2026 (America/Los_Angeles)  
**Devkit:** `nuscenes-devkit==1.2.0`, config `detection_cvpr_2019`  
**Status:** Protocol and harness only. No official accuracy or latency numbers exist yet. Empty cells are `—` / TBD, never estimates.

This document is the contract for every number that will appear in the Nov 19 talk, the paper, or the slides. If a run does not satisfy the provenance rule in §8, it is not a result.

Companion documents (living, take precedence for tables and log fields):

- `EXPERIMENT_MATRIX.md` — planned accuracy, system, and ablation cells (all `—` until measured).
- `LOGGING_SCHEMA.md` — v1, agreed with Horse (pending freeze): per-frame timings, periodic resource samples, run metadata, JSON / JSONL / CSV, token-map join.
- `handoff/PREDICTION_DUMP_FORMAT.md` — submission JSON the perception lead should dump.


---

## 1. Scope

We evaluate **pretrained** OpenPCDet CenterPoint checkpoints in inference-only, batch size 1.

- **Baseline:** CenterPoint-Pillar (`cbgs_dyn_pp_centerpoint.yaml`).
- **Primary comparison:** CenterPoint-Voxel 0.075 (`cbgs_voxel0075_res3d_centerpoint.yaml`). Voxel 0.1 is acceptable if 0.075 weights or 8 GB VRAM block the preferred config.
- **Fallback comparison (if spconv is not available by the Nov 15 go/no-go):** the same Pillar node, FP32 vs AMP FP16, plus end-to-end ROS latency.
- **Stretch (after Nov 19, only if the frozen table already exists):** Autoware TensorRT FP16 or VoxelNeXt. Not on the critical path.

We do **not** train, fine-tune, or invent metrics. Offline official metrics and ROS system metrics are reported in separate tables and joined only when both sides share a run identity (config, checkpoint SHA256, commit, machine).

---

## 2. Official detection metrics

All accuracy numbers come from the official evaluator:

```text
nuscenes.eval.detection.evaluate.DetectionEval
config_factory("detection_cvpr_2019")
```

Do not reimplement mAP or NDS. Do not use a KITTI-style IoU AP as a stand-in.

### 2.1 Classes

The ten detection classes, in official order:

`car`, `truck`, `bus`, `trailer`, `construction_vehicle`, `pedestrian`, `motorcycle`, `bicycle`, `traffic_cone`, `barrier`.

Class-range cutoffs (meters from the ego vehicle; boxes beyond the cutoff are ignored for that class):

| Class | Range (m) |
|---|---:|
| car, truck, bus, trailer, construction_vehicle | 50 |
| pedestrian, motorcycle, bicycle | 40 |
| traffic_cone, barrier | 30 |

### 2.2 mAP

- Matching criterion: **center distance** in the bird's-eye-view plane (`dist_fcn = center_distance`), not 3D IoU.
- Distance thresholds: **0.5, 1.0, 2.0, 4.0 m**.
- Per-class AP is the mean of the AP values at those four thresholds (`mean_dist_aps`).
- Headline **mAP** is the mean of the ten per-class APs (`mean_ap`).
- Operating region: `min_recall = 0.1`, `min_precision = 0.1`.
- At most **500** predicted boxes per sample.

### 2.3 True-positive errors

TP errors are computed at `dist_th_tp = 2.0 m` for matches that also pass the recall floor. Lower is better. The official names and the paper names are:

| Official key | Paper name | Unit |
|---|---|---|
| `trans_err` | mATE | meters |
| `scale_err` | mASE | 1 − IoU |
| `orient_err` | mAOE | radians |
| `vel_err` | mAVE | m/s |
| `attr_err` | mAAE | 1 − attribute accuracy |

A class with no attributes (`barrier`, `traffic_cone`) does not contribute to mAAE. A detector that leaves `velocity = [0, 0]` or `attribute_name = ""` will be **penalized** on mAVE / mAAE and therefore on NDS. That is a real property of the submission, not a bug to "fix" in the plot. If perception cannot predict velocity or attributes, say so in the table caption and still report the official NDS.

### 2.4 NDS

With `mean_ap_weight = 5` and five TP terms:

\[
\mathrm{NDS} = \frac{5 \cdot \mathrm{mAP} + \sum_{m \in \{\mathrm{mATE},\mathrm{mASE},\mathrm{mAOE},\mathrm{mAVE},\mathrm{mAAE}\}} (1 - \min(1, m))}{10}
\]

Report mAP, NDS, the five TP errors, and all ten per-class APs every time. Do not hide a class because it is low.

### 2.5 What is not a metric

Published OpenPCDet zoo numbers (official **val**, not mini) are a **reference column only**. They are not our results and must be cited as such:

| Config (OpenPCDet README) | mAP | NDS |
|---|---:|---:|
| CenterPoint-PointPillar `cbgs_dyn_pp_centerpoint.yaml` | 50.03 | 60.70 |
| CenterPoint voxel 0.1 `cbgs_voxel01_res3d_centerpoint.yaml` | 56.03 | 64.54 |
| CenterPoint voxel 0.075 `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 | 66.48 |

A mini number that happens to be close to one of these values is still a mini number.

---

## 3. Split labeling rules

| Dataset version | Official eval set | What it is | How it may be used |
|---|---|---|---|
| `v1.0-mini` | `mini_val` | 2 scenes (`scene-0103`, `scene-0916`), commonly ~81 keyframe samples (confirm the exact count from metadata once mini is on disk) | Development, ROS demo, Nov 19 talk if val is not ready. **Noisy.** |
| `v1.0-mini` | `mini_train` | The other 8 mini scenes | Not a test set. Do not report as a result. |
| `v1.0-trainval` | `val` | Official 150-scene validation split | Headline paper numbers, zoo comparison. |
| `v1.0-test` | `test` | No public GT | Cannot run DetectionEval locally. Do not claim a test-set score. |

Hard rules:

1. Every table row, figure, slide, and caption names **both** `version` and `eval_set` (for example `v1.0-mini / mini_val`).
2. **Never present mini numbers as zoo-comparable.** If a slide or paper table includes both, mini rows are clearly marked `mini_val (not zoo-comparable)` and are visually secondary to val.
3. `mini_val` is two scenes. Treat every mini AP/NDS as a noisy estimate. Do not rank models from a 1-point mini gap.
4. The default eval set is `mini_val` for `v1.0-mini` and `val` for `v1.0-trainval`. Using `val` against `v1.0-mini` is an error; the harness must refuse it.
5. Confirm night / rain tags from each mini scene's official `description` field after the data is on disk. Do not guess the weather of a scene from memory.

---

## 4. Experiment matrix

The living matrix (empty cells, IDs, go/no-go) is **`EXPERIMENT_MATRIX.md`**. This section is a short narrative companion.

One row is one evaluated configuration. A cell is filled only after the corresponding prediction dump (perception) and, for the system table, the profiler log (ROS) have been ingested by this harness. Until then the cell is `—`.

### 4.1 Planned accuracy runs

| ID | Model | Precision | Split (preferred) | Split (fallback) | Owner of dump | Status |
|---|---|---|---|---|---|---|
| A1 | Pillar | FP32 | `v1.0-trainval` / `val` | `v1.0-mini` / `mini_val` | Perception | TBD |
| A2 | Voxel 0.075 | FP32 | val | mini_val | Perception | TBD |
| A3 | Voxel 0.1 | FP32 | val | mini_val | Perception | TBD (only if 0.075 is blocked) |
| A4 | Pillar | FP16 | val | mini_val | Perception | TBD (fallback comparison if voxel is blocked; otherwise still useful) |
| A5 | Voxel (the one that shipped) | FP16 | val | mini_val | Perception | TBD |

A2 is the primary comparison when it exists. If the Nov 15 go/no-go selects the FP16 fallback, A1 vs A4 becomes the comparison and A2/A3 stay empty with a written decision note — they are not filled with guesses.

The same IDs on mini_val may be shown for the Nov 19 talk, labeled as mini.

### 4.2 System / latency runs

Option 1 requires measurements under **different compute environments**. Preferred: MSI GP65 (RTX 2070 8 GB) and course HPC, same protocol. If HPC access is not confirmed, report MSI FP32 vs FP16 (and/or Windows vs WSL) and describe them honestly as same-machine variants.

See §6 for the table schema the ROS lead must produce.

### 4.3 What "done" means for a row

- A submission JSON covering **every** sample token in the eval set (empty list allowed; missing keys are not).
- Official `DetectionEval` completed without error.
- A run manifest with the fields in §8.
- For system rows: a profiler log that matches the same config / checkpoint / machine.

---

## 5. Ablations (no training)

All ablations are inference-time or input-time changes against a frozen checkpoint. Perception produces one dump per cell; this harness only scores them.

| Ablation | Default | Variants to request | Notes |
|---|---|---|---|
| Score threshold | the value used in A1 (record it) | 0.05, 0.10, 0.20, 0.30 | Can also be applied post-hoc if the dump retains scores and unfiltered boxes (up to the 500-box cap). |
| Point range | the OpenPCDet config `POINT_CLOUD_RANGE` | a clearly documented tighter range | Must be applied at inference, not in the evaluator. |
| `nsweeps` | the checkpoint's trained sweep count (often 10 for these zoo models) | 1-sweep vs default | A 1-sweep run of a 10-sweep checkpoint is a deployment ablation, not a fair zoo compare. Label it that way. |
| Input density | 100% of points | 50%, 25% random point subsample, fixed seed | Tests robustness to sparser LiDAR. Seed and subsample method go in the manifest. |

Do not add training-time ablations, new heads, or architecture search. If a planned ablation cannot be run, the cell stays `—` and the caption says why.

---

## 6. Latency and resource table (ROS lead)

The log contract is **`LOGGING_SCHEMA.md` (v1, agreed with Horse, pending freeze)** plus templates in `logging_schema/`. The producer side is `ros2_ws/TOPIC_CONTRACT.md` on `feat/ros2` and `cmpe249_msgs/PerceptionMetrics` on `/perception/metrics`, collected by the Python sidecar. This section is the table-level summary.

Eval will typeset the table. ROS owns the measurement protocol and the raw logs. Until logs arrive, the table stays empty.

### 6.1 Required summary columns

For each **model × precision × machine** actually run:

| Column | Meaning |
|---|---|
| Model | `pillar` / `voxel0075` / `voxel01` |
| Precision | `fp32` / `fp16` |
| Machine | short id plus GPU name (e.g. `msi-gp65 / RTX 2070 8 GB`). On the MSI, CPU and host RAM describe the WSL VM, not Windows. |
| End-to-end latency (ms) | mean, p50, p95 of node-internal `e2e_ms` (steady publish − receive) |
| Inference-only latency (ms) | mean, p50, p95 of `inference_ms` |
| CPU process % | mean of `cpu_process_percent` (detector PID, % of one core, may exceed 100) |
| CPU system % | mean of `cpu_system_percent` (0–100 across all cores) |
| GPU utilization % | mean |
| GPU memory (MiB) | **peak − idle baseline**. On WSL, `gpu_mem_mib` is device-wide. If peak or baseline is missing, the cell is `—`. |
| Host RAM process (MiB) | peak RSS of the detector process |
| Host RAM system used (MiB) | peak system used (WSL VM on the MSI) |
| `dropped_frames` | cumulative input-queue drops (depth 1, best-effort; by design, must be visible). Read from the run/summary record, not per frame. Per-frame sequence numbers are `input_seq`. |
| `n_frames` | non-warmup frames in the summary |
| Provenance | checkpoint SHA256 (short), commit, date, config id |

End-to-end is node-internal (steady clock, publish minus receive). Inference-only is the model call. Optional `sensor_to_publish_ms` is not a headline column. Batch size is 1. Close desktop GPU apps; do not render cameras in RViz during timing runs.

### 6.2 Log format

The contract is `LOGGING_SCHEMA.md` (reconciled with `ros2_ws` on `feat/ros2` @ `7c4746c`). Per-frame records, periodic resource samples, a token-map join file, and an optional summary block. `t_receive_ns` is the detector's receive time of the cloud (node-internal, consistent with `e2e_ms`). Run metadata `model` is the specific variant `pillar`/`voxel0075`/`voxel01` (a bare ROS `voxel` is rejected). With `model:=both`, detectors share one token map whose `run_id` is the launch id; the join is still exact `(header_stamp_sec, header_stamp_nsec)`. Eval will recompute mean / p50 / p95 from the per-frame arrays and compare them to the summary; a mismatch is a blocker, not something to paper over.

### 6.3 Empty table (no logs yet)

| Model | Precision | Machine | e2e mean / p50 / p95 (ms) | infer mean / p50 / p95 (ms) | CPU proc % | CPU sys % | GPU util % | GPU mem peak−base (MiB) | RAM proc peak (MiB) | RAM sys used peak (MiB) | dropped frames | n | Provenance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | — | — | — | — | — |

---

## 7. Failure analysis plan

Start this only on **real** predictions, never on dummy / harness output. The write-up is one page plus a few annotated frames (vector or high-resolution raster for the collage, with captions).

1. **Distance bins.** Re-score AP with a restricted `class_range` (0–15 m, 15–30 m, 30 m–class max). Use the official evaluator with a modified config, not a hand-rolled matcher. Report per bin and per class if sample counts allow; on mini_val the long-range bins will be very small — say so.
2. **Class.** Call out pedestrian, bicycle, and motorcycle against car. A single messy class can move mAP without meaning the detector "works."
3. **Night / rain in mini.** After mini is on disk, list the ten scene names and their official `description` strings. Tag scenes whose description includes night, rain, or wet. Compare those scenes to the rest only as a qualitative / small-n observation, not as a weather benchmark.
4. **FN / FP examples.** Use official `visualize_sample` plus a short list of frames: missed pedestrians or cyclists, ghost boxes on clutter, range-edge misses, orientation errors on long vehicles. Each example names the sample token, class, and the failure mode.
5. If a number looks wrong, send it back to perception or ROS. Do not silently edit a plot.

---

## 8. Provenance rule

Every reported number — in JSON, Markdown, LaTeX, a figure caption, or a slide — records all of the following:

| Field | Source |
|---|---|
| Config | Model, precision, score threshold, `nsweeps`, point range, voxel / pillar size, and any ablation knobs |
| Checkpoint SHA256 | Hash of the weight file actually loaded, not the download URL alone |
| Git commit | Full hash of the code that produced the dump or the log |
| Split | `version` and `eval_set` |
| Date | Timestamp in America/Los_Angeles, plus UTC in the manifest |
| Machine | Hostname and GPU name (or `cpu` if no GPU) |

The harness writes this to `run_manifest.json` beside `metrics.json`. A table cell without a manifest is `—`. Dummy / harness-test outputs set `harness.dummy = true` and are labeled **DUMMY/harness test** in every filename, JSON field, and caption. They are never copied into RESULTS.md as if they were measurements.

---

## 9. Reporting rules

- Never fabricate, interpolate, or visually invent a metric. If it was not produced by `DetectionEval` or by the agreed profiler reduction, it does not appear as a number.
- Empty tables stay empty (`—` or TBD). Placeholder figures must say `NO RESULTS — placeholder` on the canvas.
- Mini and val are never averaged together.
- Zoo numbers stay in a reference table, cited, not mixed into "our results."
- This protocol does not authorize Canvas submission.

---

## 10. Harness and commands

Code lives in this `experiments/` directory. Use the **isolated** eval virtualenv (Python 3.12, see the repo README). Do not install into `/workspace/cmpe249/venv`.

```bash
# Schema-valid dummy JSON for unit tests (no dataset required)
python experiments/dummy_predictions.py --mode fixture \
    --output /tmp/dummy_fixture.json

# GT-jittered or random boxes aligned to a real split (needs nuScenes on disk)
python experiments/dummy_predictions.py --mode gt_jitter \
    --dataroot /path/to/nuscenes --version v1.0-mini --eval-set mini_val \
    --output /tmp/dummy_mini_val.json --seed 0

# Official DetectionEval + manifest
python experiments/run_detection_eval.py \
    --result-path /path/to/submission.json \
    --dataroot /path/to/nuscenes \
    --version v1.0-mini \
    --eval-set mini_val \
    --output-dir experiments/results/_runs/some_run \
    --checkpoint-sha256 '<hex or path to the .pth>' \
    --run-config pillar_fp32 \
    --dummy   # required when the JSON is a harness test

# Tables and vector PDFs (empty inputs produce placeholders, not invented numbers)
python experiments/tables.py --runs-dir experiments/results/_runs --output-dir experiments/results
python experiments/plots.py  --runs-dir experiments/results/_runs --output-dir experiments/figures
```

Unit tests: `pytest` from the repo root, using the eval venv.

---

## 11. What eval needs from teammates

**Perception (target Nov 16–17 for mini, later for val).** One nuScenes submission JSON per matrix / ablation cell, boxes in the **global** frame, official class names, at most 500 boxes per sample, a result list for every sample token, plus the checkpoint SHA256 and the config that produced the dump. Full schema: `handoff/PREDICTION_DUMP_FORMAT.md`.

**ROS / Horse (target Nov 17–18, again Nov 23–25).** Profiler JSONL from the Python sidecar (`/perception/metrics`, `cmpe249_msgs/PerceptionMetrics`) with the v1 fields in `LOGGING_SCHEMA.md` (agreed with Horse, pending freeze).

**Docs / platform.** The team GitHub repo, once it exists, should receive this tree on `feat/eval`. Commits that land on GitHub must be made from a teammate's own GitHub identity. nuScenes-mini (and later val) must be placed on disk by whoever holds the nuscenes.org account; this role will not scrape or guess credentials.

---

## 12. Environment at protocol time (Nov 12, 2026, America/Los_Angeles)

| Item | Finding |
|---|---|
| Team project repo | **Does not exist yet.** This work is staged in `/workspace/cmpe249/eval_work` on branch `feat/eval`. `/workspace/cmpe249/repo` is the professor's `lkk688/DeepDataMiningLearning` clone (`main` @ `8418fc1`), not ours. |
| nuScenes-mini / val | **Not on the box.** No prediction dumps either. Official `DetectionEval` cannot be run end-to-end until mini metadata is present. |
| Shared venv `/workspace/cmpe249/venv` | Python 3.13, torch CPU, **no** `nuscenes-devkit`. Left untouched. |
| Eval venv | `/workspace/cmpe249/eval_work/.venv`, Python 3.12.16, `nuscenes-devkit==1.2.0`. |
| OpenPCDet | Cloned at `/workspace/cmpe249/third_party/OpenPCDet` (upstream `master`). Not modified by this role. |
| Smoke data | KITTI only under `/workspace/cmpe249/smokedata`. |

Until mini is on disk, only unit-level harness tests are run. Dummy outputs, if any, are labeled DUMMY/harness test and are not results.
