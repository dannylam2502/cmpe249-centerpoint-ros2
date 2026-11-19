# Experiment Matrix

**Project:** CMPE-249 FA26, CenterPoint + ROS 2 (Option 1, no training)  
**Role:** Evaluation / experiments lead  
**Date:** Tuesday, Nov 17, 2026 (America/Los_Angeles)  
**Status:** This file remains the planned matrix. Filled mini_val accuracy (A1-mini, A2-mini, A4-mini), in-ROS MSI latency (S1, S3), and the separate offline detector bench live in `RESULTS.md` and in the Nov 18 draft `experiments/results/draft_table_nov18.md`. Official val and all other cells are still `—`. `EVAL_PROTOCOL.md` §4–5 is the narrative companion.

A cell is filled only after this harness ingests a real prediction dump (perception) and, for system rows, a profiler log (ROS / Horse). Until then it stays `—`. Dummy / harness-test outputs never land here.

---

## 1. Accuracy: Pillar vs Voxel (primary comparison)

Preferred split: official `v1.0-trainval` / `val`. Fallback for the Nov 19 talk: `v1.0-mini` / `mini_val`, clearly labeled and **not zoo-comparable**. Voxel 0.075 is preferred; 0.1 is only filled if 0.075 weights or 8 GB VRAM block it.

Published OpenPCDet zoo numbers (official val, **not our results**) are shown only as a reference: Pillar 50.03 / 60.70, Voxel 0.1 56.03 / 64.54, Voxel 0.075 59.22 / 66.48 (mAP / NDS).

### 1.1 Official val (headline)

| ID | Model | Precision | Split | mAP | NDS | mATE | mASE | mAOE | mAVE | mAAE | Checkpoint SHA256 | Commit | Date | Machine | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | Pillar | FP32 | `v1.0-trainval` / `val` | — | — | — | — | — | — | — | — | — | — | — | TBD |
| A2 | Voxel 0.075 | FP32 | `v1.0-trainval` / `val` | — | — | — | — | — | — | — | — | — | — | — | TBD |
| A3 | Voxel 0.1 | FP32 | `v1.0-trainval` / `val` | — | — | — | — | — | — | — | — | — | — | — | TBD (only if A2 blocked) |

Per-class AP (10 classes) for each filled row will be added as a sub-table. No per-class values exist yet.

### 1.2 Mini val (development / talk only)

Caption on any use: `mini_val` is 2 scenes (`scene-0103`, `scene-0916`), commonly ~81 keyframe samples; numbers are noisy and **not zoo-comparable**.

| ID | Model | Precision | Split | mAP | NDS | mATE | mASE | mAOE | mAVE | mAAE | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1-mini | Pillar | FP32 | `v1.0-mini` / `mini_val` | — | — | — | — | — | — | — | TBD |
| A2-mini | Voxel 0.075 | FP32 | `v1.0-mini` / `mini_val` | — | — | — | — | — | — | — | TBD |
| A3-mini | Voxel 0.1 | FP32 | `v1.0-mini` / `mini_val` | — | — | — | — | — | — | — | TBD (only if A2 blocked) |

---

## 2. Accuracy: FP32 vs FP16 (fallback or additional comparison)

If the Nov 15 go/no-go finds that spconv / voxel cannot ship, **A1 vs A4 becomes the comparison** and A2/A3 stay empty with a written decision note. FP16 rows are still useful even if voxel ships.

| ID | Model | Precision | Split (preferred) | mAP | NDS | TP errors | Status |
|---|---|---|---|---|---|---|---|
| A4 | Pillar | FP16 | val (fallback: mini_val) | — | — | — | TBD |
| A5 | Voxel (the variant that shipped) | FP16 | val (fallback: mini_val) | — | — | — | TBD |
| A4-mini | Pillar | FP16 | `v1.0-mini` / `mini_val` | — | — | — | TBD |
| A5-mini | Voxel (shipped) | FP16 | `v1.0-mini` / `mini_val` | — | — | — | TBD |

---

## 3. System / latency matrix (ROS lead)

Option 1 requires different compute environments. Preferred: MSI GP65 (RTX 2070 8 GB) and course HPC, same protocol. If HPC is unavailable, report MSI FP32 vs FP16 (and/or Windows vs WSL) and describe them as same-machine variants.

Log contract: `LOGGING_SCHEMA.md` (v1, agreed with Horse, pending freeze). End-to-end and inference-only mean / p50 / p95; CPU process and system means; GPU util; GPU mem as peak minus idle baseline (MiB; device-wide on WSL); host RAM process and system peaks; cumulative `dropped_frames` from the run/summary record. On the MSI, CPU and host RAM describe the WSL VM, not Windows.

| ID | Model | Precision | Machine | e2e mean / p50 / p95 (ms) | infer mean / p50 / p95 (ms) | CPU proc % | CPU sys % | GPU util % | GPU mem peak−base (MiB) | RAM proc peak (MiB) | RAM sys used peak (MiB) | dropped frames | n (ex. warmup) | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | Pillar | FP32 | MSI GP65 / RTX 2070 8 GB | — | — | — | — | — | — | — | — | — | — | TBD |
| S2 | Pillar | FP16 | MSI GP65 / RTX 2070 8 GB | — | — | — | — | — | — | — | — | — | — | TBD |
| S3 | Voxel (shipped) | FP32 | MSI GP65 / RTX 2070 8 GB | — | — | — | — | — | — | — | — | — | — | TBD |
| S4 | Voxel (shipped) | FP16 | MSI GP65 / RTX 2070 8 GB | — | — | — | — | — | — | — | — | — | — | TBD |
| S5 | Pillar | FP32 | HPC (TBD) | — | — | — | — | — | — | — | — | — | — | TBD (HPC access unconfirmed) |
| S6 | Pillar | FP16 | HPC (TBD) | — | — | — | — | — | — | — | — | — | — | TBD |
| S7 | Voxel (shipped) | FP32 | HPC (TBD) | — | — | — | — | — | — | — | — | — | — | TBD |
| S8 | Voxel (shipped) | FP16 | HPC (TBD) | — | — | — | — | — | — | — | — | — | — | TBD |

---

## 4. Ablations (no training)

Inference-time or input-time changes against a **frozen** checkpoint. Default baseline is A1 (Pillar FP32) unless a note says otherwise. Perception produces one dump per cell.

### 4.1 Score threshold

| ID | Base | Threshold | Split | mAP | NDS | Status |
|---|---|---:|---|---|---|---|
| T1 | A1 | 0.05 | TBD | — | — | TBD |
| T2 | A1 | 0.10 | TBD | — | — | TBD |
| T3 | A1 | 0.20 | TBD | — | — | TBD |
| T4 | A1 | 0.30 | TBD | — | — | TBD |

Post-hoc thresholding is allowed only if the dump retains scores and was not already truncated below the 500-box cap in a way that hides lower-score boxes. Record that in the manifest.

### 4.2 Point range

| ID | Base | `POINT_CLOUD_RANGE` | Split | mAP | NDS | Status |
|---|---|---|---|---|---|---|
| R1 | A1 | config default (record the exact range) | TBD | — | — | TBD |
| R2 | A1 | documented tighter range (record it) | TBD | — | — | TBD |

Applied at inference, not inside DetectionEval.

### 4.3 nsweeps

| ID | Base | Sweeps | Split | mAP | NDS | Status |
|---|---|---:|---|---|---|---|
| N1 | A1 | checkpoint default (often 10; record the actual value) | TBD | — | — | TBD |
| N2 | A1 | 1 | TBD | — | — | TBD |

A 1-sweep run of a multi-sweep checkpoint is a deployment ablation, not a fair zoo comparison. Label it that way.

### 4.4 Input density (point subsampling)

| ID | Base | Keep fraction | Seed / method | Split | mAP | NDS | Status |
|---|---|---:|---|---|---|---|---|
| D1 | A1 | 100% | n/a | TBD | — | — | TBD |
| D2 | A1 | 50% | random, seed TBD | TBD | — | — | TBD |
| D3 | A1 | 25% | random, same seed family | TBD | — | — | TBD |

---

## 5. Decision gates

| When | Decision | Effect on this matrix |
|---|---|---|
| Sun Nov 15 integration meeting | Voxel vs FP16 fallback | If voxel is blocked, A2/A3 remain `—` with a written note; A1 vs A4 is the comparison. |
| After HPC access is confirmed or denied | Second machine | If denied, S5–S8 stay `—` and the caption says same-machine variants only. |
| When val is staged | Headline split | Move talk tables from mini to val; keep mini only as a clearly labeled appendix. |

---

## 6. Provenance (required on every filled cell)

Config (model, precision, score threshold, nsweeps, point range, voxel/pillar size, ablation knobs), checkpoint SHA256, git commit, split (`version` + `eval_set`), date in America/Los_Angeles, machine (hostname + GPU). See `EVAL_PROTOCOL.md` §8 and the run manifest written by the harness.
