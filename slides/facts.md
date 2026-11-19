# Verified facts sheet for the Nov 19 deck

**Compiled:** Tuesday, 17 November 2026, America/Los_Angeles, from artifacts dated Thursday, 12 November 2026 (America/Los_Angeles).  
**Presenter:** Quoc Dung Lam (sole author).  
**Purpose:** source-quoted numbers for `slides/outline.md`. Do not invent values. Do not present mini numbers as OpenPCDet zoo-comparable.

## How to read this sheet

- Every measured number below is copied from a file on this box. The **exact source path and JSON key** (or log field) is given. Do not cite a number without that path on the slide notes.
- **Split for all of our DetectionEval numbers:** nuScenes **v1.0-mini / mini_val** (2 scenes, 81 samples: `scene-0103` and `scene-0916`). Label every accuracy number on a slide as **nuScenes-mini / mini_val**. These are **not** zoo-comparable and are **not** official val.
- **Rounding policy:** exact source values are shown first. A slide-friendly form, when given, is rounded to **4 decimal places** for mAP / NDS / AP and to **1 decimal place** for milliseconds, and is marked “rounded.” Do not round away a disagreement; the A1 vs early Pillar FP32 NDS difference lives at the 8th decimal.
- Official comparison cells for the deck are the clean-commit Round 2 dumps: **A1-mini** (Pillar FP32), **A4-mini** (Pillar FP16), **A2-mini** (Voxel 0.075 FP32). Other Pillar FP32 runs are documented separately.

---

## Hardware and software (common to the MSI benches)

All `bench_mini.py` timing JSON files below record the same machine block unless noted.

| Item | Value | Source |
|---|---|---|
| Host | MSI (WSL2) | `machine.hostname` in every timing JSON; `results/README.md` |
| GPU | NVIDIA GeForce RTX 2070, compute capability `(7, 5)` / sm_75, 8 GB | `machine.gpu_name`, `device`, `capability` in timing JSON; `SETUP_WSL.md` “Verified on the MSI” |
| NVIDIA driver | 610.47 | `machine.driver` in timing JSON; `SETUP_WSL.md` |
| CUDA UMD / toolkit | UMD 13.3; toolkit 12.6.85 at `/usr/local/cuda` | `SETUP_WSL.md` (not in the timing JSON) |
| torch / torchvision | 2.4.1+cu121 / 0.19.1+cu121 | `machine.torch` and `torch` / `torch_cuda` (`12.1`) in timing JSON; `results/pip_freeze_pcdet_venv_msi.txt` (`torch==2.4.1+cu121`, `torchvision==0.19.1+cu121`) |
| spconv / cumm | spconv-cu121 2.3.8 / cumm-cu121 0.7.11 | `SETUP_WSL.md`; `pip_freeze_pcdet_venv_msi.txt` |
| torch-scatter | 2.1.2+pt24cu121 | `SETUP_WSL.md`; `pip_freeze_pcdet_venv_msi.txt` (`torch_scatter==2.1.2+pt24cu121`) |
| numpy / nuscenes-devkit | 1.23.5 / 1.2.0 | `SETUP_WSL.md`; pip freeze |
| OS | WSL2 Ubuntu 22.04.5 | `results/README.md`; `SETUP_WSL.md` |
| OpenPCDet pin | `233f849829b6ac19afb8af8837a0246890908755` | dump `*.manifest.json` key `openpcdet_commit`; `MODEL_CARD.md`; `CHECKPOINTS.md` |
| ROS 2 | Humble | `ros2_ws/README.md` (source `/opt/ros/humble/setup.bash`) |
| Batch | 1 | timing JSON key `batch` |
| Sweeps | 10 (OpenPCDet padding) | timing JSON key `nsweeps`; `results/README.md` |

`results/pip_freeze_round2.txt` is byte-identical to `results/pip_freeze_pcdet_venv_msi.txt` (`diff` is empty).

---

## How latency was measured (`bench_mini.py`)

Source of the method notes: `results/README.md` and the timing JSON keys themselves.

- Command shape (example from A1): `scripts/bench_mini.py --dataroot … --version v1.0-mini --eval-set mini_val --model {pillar|voxel} --precision {fp32|fp16} --warmup 10 [--preload] --out …` (`command` in each timing JSON).
- **Warmup:** `warmup_forwards_on_first_sample`: 10. Timing stats are over the `n_samples` evaluation frames after that warmup.
- **Stages** (`latency_ms.*`):
  - `load_ms`: 10-sweep point-cloud I/O.
  - `prep_ms`: voxelize + collate + host-to-device (`results/README.md`: “prep (voxelize+collate+H2D)”).
  - `forward_ms`: model forward with CUDA sync (`results/README.md`: “forward (cuda sync)”).
  - `post_ms`: device-to-host (`results/README.md`: “post (D2H)”).
  - `total_ms`: prep + forward + post — **model path only, no load I/O**. This is the number to quote as “inference / model-only” latency.
  - `total_with_load_ms` (later runs) or `e2e_ms` (earlier runs): load + model. **Offline only.** The A1 timing JSON `total_with_load_note` says: “offline-only breakdown: load I/O + model; with --preload, load_ms is measured during preload, not between model calls.”
- **`--preload` (`preload: true`):** points are already in RAM; model calls run back to back. Use the preload `total_ms` / `forward_ms` column for GPU compute latency.
- **Streaming (`preload: false`):** each frame is loaded from disk. Two dataroots appear:
  - `/mnt/d/datasets/nuscenes` — Windows drvfs. `results/README.md`: “Streaming run: GPU drops clocks while waiting ~1.7 s per frame on drvfs reads, which inflates forward time; use the preload column for GPU latency.”
  - `/home/quoc/data/nuscenes` — WSL ext4. This is the Round 2 “ext4 stream” column.
- These benches are **not** ROS node-internal publish-minus-receive latency. A separate preliminary ROS 2 run is in the ROS section below.
- VRAM notes, copied from every timing JSON `vram.note`: “torch peaks reset after warmup; include weights. nvidia-smi is whole-GPU (desktop + this process).”

---

## 1. Pillar FP32, official cell A1-mini (use this for the deck)

Clean re-dump. Prefer this over the earlier `pillar_fp32_mini` eval (see Disagreements).

| Field | Exact value | Source |
|---|---|---|
| Split | v1.0-mini / mini_val, 81 samples | `…/pillar_fp32_mini_A1/eval_mini_val/summary.json` keys `eval_set`, `dataset_version`; `summary.json` `label` = `MINI_VAL (v1.0-mini) — not comparable to full val`; manifest `sample_count` 81, `split` `v1.0-mini/mini_val` |
| Matrix cell | A1-mini | `A1-mini_pillar_fp32_v1.0-mini_mini_val.manifest.json` `matrix_cell_id` |
| Dump time | 2026-11-12 15:05:51 PST | manifest `timestamp_america_los_angeles` |
| Inference commit | `7cce4d79d04dd918be755748c3186571b5db2901`, `git_dirty` false | manifest `inference_git_commit`, `git_dirty` |
| Checkpoint | official zoo PointPillar `cbgs_dyn_pp_centerpoint.pth`, SHA256 `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a` | manifest `checkpoint_sha256`; `CHECKPOINTS.md` |
| Config | `cbgs_dyn_pp_centerpoint.yaml`; pillar size `[0.2, 0.2, 8.0]`; range `[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]` | manifest `config_path`, `voxel_or_pillar_size`, `POINT_CLOUD_RANGE` |
| Dump threshold | 0.05 (head override from 0.1 to 0.05) | manifest `dump_score_threshold`, `head_score_threshold_override` |
| Eval config | `detection_cvpr_2019` | `summary.json` `config` |

### Accuracy (official DetectionEval) — nuScenes-mini / mini_val, not zoo-comparable

Primary file: `/workspace/cmpe249/perception/results/pillar_fp32_mini_A1/eval_mini_val/metrics_summary.json`  
Same numbers also in `…/eval_mini_val/summary.json` (`mAP`, `NDS`, `tp_errors`, `mean_dist_aps`) and, bit-identical, `/workspace/cmpe249/eval_work/experiments/runs/A1-mini/metrics.json` (`metrics.mAP`, `metrics.NDS`, `metrics.tp_errors.*` under mATE/mASE/mAOE/mAVE/mAAE names). Stated bit-identical in `eval_work/experiments/RESULTS.md`.

| Metric | Exact | Rounded (4 dp) | Key |
|---|---|---|---|
| mAP | 0.4370646795505662 | 0.4371 | `mean_ap` (and `summary.json` `mAP`) |
| NDS | 0.4993474645211541 | 0.4993 | `nd_score` (and `summary.json` `NDS`) |
| mATE (`trans_err`) | 0.44449464284778645 | 0.4445 | `tp_errors.trans_err` |
| mASE (`scale_err`) | 0.4570046592302573 | 0.4570 | `tp_errors.scale_err` |
| mAOE (`orient_err`) | 0.5834187591408598 | 0.5834 | `tp_errors.orient_err` |
| mAVE (`vel_err`) | 0.38462714959045297 | 0.3846 | `tp_errors.vel_err` |
| mAAE (`attr_err`) | 0.32230354173193343 | 0.3223 | `tp_errors.attr_err` |

Per-class AP = `mean_dist_aps` (mean of the 0.5 / 1 / 2 / 4 m center-distance APs). Same keys in `summary.json` `mean_dist_aps` and eval_work `metrics.per_class_ap`.

| Class | Exact AP | Rounded (4 dp) |
|---|---|---|
| car | 0.8840130417615732 | 0.8840 |
| truck | 0.6907361466827961 | 0.6907 |
| bus | 0.9684989806938185 | 0.9685 |
| trailer | 0.0 | 0.0000 |
| construction_vehicle | 0.0 | 0.0000 |
| pedestrian | 0.874474674310881 | 0.8745 |
| motorcycle | 0.54825832087465 | 0.5483 |
| bicycle | 0.2683787713173577 | 0.2684 |
| traffic_cone | 0.1362868598645847 | 0.1363 |
| barrier | 0.0 | 0.0000 |

Trailer, construction_vehicle, and barrier AP are 0 because mini_val has **zero ground-truth boxes** of those classes at every DetectionEval filter stage (before filters: 0, 0, 0). Source: `eval_work/experiments/FAILURE_NOTES.md`. Official eval still assigned TP errors of 1.0 (and some NaNs) on those classes; that is the evaluator’s no-TP default, not a measured localization error against mini_val GT.

Eval finished: `eval.log` in this directory ends with the full per-class table and the summary JSON above. `eval_time` in `metrics_summary.json` is 3.0531678199768066 s ( Cap’s eval wall time, not model latency).

### Latency — preload (use this for GPU / model-only)

File: `/workspace/cmpe249/perception/results/pillar_fp32_mini_A1/timing_pillar_fp32_mini_val_preload.json`  
`preload`: true. `n_samples`: 81. Dataroot in `command`: `/home/quoc/data/nuscenes` (WSL ext4). `model_load_s`: 7.514492526999675.

| Stage (`latency_ms`) | mean | p50 | p95 | n |
|---|---|---|---|---|
| `load_ms` | 72.07305871587003 | 73.50708999911149 | 108.19368999909784 | 81 |
| `prep_ms` | 13.187283555722658 | 13.204998000219348 | 14.949740998417838 | 81 |
| `forward_ms` | 59.00282677762727 | 58.6595139993733 | 61.92505799845094 | 81 |
| `post_ms` | 0.24430872847769483 | 0.2358070014452096 | 0.2969369998027105 | 81 |
| **`total_ms` (model only)** | **72.43441906182763** | **72.53661899994768** | **76.68175199978577** | 81 |
| `total_with_load_ms` | 144.50747777769766 | 144.6521390007547 | 180.7999769989692 | 81 |

Slide-friendly (rounded 1 dp, ms): model-only total **72.4 / 72.5 / 76.7**; forward **59.0 / 58.7 / 61.9**.

There is **no** streaming timing file in `pillar_fp32_mini_A1/`. The Round 2 ext4 streaming numbers for Pillar FP32 live in `pillar_fp32_mini_streaming_ext4/` (section 2c).

### VRAM

Same A1 preload timing JSON, keys under `vram`:

| Key | Value |
|---|---|
| `weights_allocated_MiB_after_load` | 22.9931640625 |
| `torch_max_memory_allocated_MiB` | 342.15869140625 |
| `torch_max_memory_reserved_MiB` | 2174.0 |
| `nvidia_smi_baseline_used_MiB_before_load` | 467 |
| `nvidia_smi_peak_used_MiB_during_run` | 2761 |

Slide-friendly: torch peak allocated **342 MiB**, reserved **2174 MiB**, nvidia-smi whole-GPU peak **2761 MiB** (baseline 467 MiB). nvidia-smi includes the desktop.

---

## 2. Other Pillar FP32 runs (not the A1 official cell)

### 2a. Early dump + eval: `pillar_fp32_mini` (superseded for accuracy)

Eval **did finish**. Accuracy is almost, but not exactly, A1.

- Manifest: `/workspace/cmpe249/perception/results/pillar_fp32_mini/pillar_fp32_v1.0-mini_mini_val.manifest.json`
  - `timestamp_america_los_angeles`: 2026-11-12 14:50:47 PST
  - `matrix_cell_id`: `pillar_fp32` (not A1-mini)
  - `inference_git_commit`: `c4da4a39c9ee6cd31532199618eb237ed1f7799b`
  - **No `git_dirty` key** in this manifest.
  - Same checkpoint SHA256 and same split (81 samples, mini_val).
- Eval: `/workspace/cmpe249/perception/results/pillar_fp32_mini/eval_mini_val/metrics_summary.json`
  - `mean_ap`: **0.4370646795505662** (identical to A1)
  - `nd_score`: **0.4993474109504062** (A1 is 0.4993474645211541; difference ≈ 5.36e-8)
  - `tp_errors.trans_err`: 0.4444946133114408 (A1: 0.44449464284778645)
  - `tp_errors.orient_err`: 0.5834193486005851 (A1: 0.5834187591408598)
  - `mean_dist_aps` is identical to A1 for every class.
- Why they differ: `eval_work/experiments/runs/pillar_fp32_mini_val/SUPERSEDED.md` says this first dump came from a dirty perception tree (commit `c4da4a39…` plus an uncommitted detector config fix later committed as `44506f81…`) and is replaced by the clean A1 re-dump at `7cce4d79…` (`git_dirty=false`). “Do not use these numbers in RESULTS.md.” Use A1 on the slides. The NDS disagreement is real but far smaller than slide rounding.

### 2b. Timing only, streaming from `/mnt/d` (drvfs) — same folder `pillar_fp32_mini`

File: `/workspace/cmpe249/perception/results/pillar_fp32_mini/timing_pillar_fp32_mini_val.json`  
No `preload` key (command has no `--preload`). `n_samples`: 81. Dataroot: `/mnt/d/datasets/nuscenes`.

| Stage (`latency_ms`) | mean | p50 | p95 | n |
|---|---|---|---|---|
| `load_ms` | 1719.185954555609 | 1800.0133050009026 | 3004.2291789995943 | 81 |
| `prep_ms` | 30.183374567912573 | 27.47309100050188 | 50.058806999004446 | 81 |
| `forward_ms` | 221.67638614816642 | 233.08229699978256 | 374.30304900044575 | 81 |
| `post_ms` | 0.28691702472214176 | 0.23295300070458325 | 0.405396000132896 | 81 |
| `total_ms` | 252.14667774080112 | 268.61437399929855 | 404.30388799995853 | 81 |
| `e2e_ms` | 1971.3326322964103 | 2060.8706359980715 | 3422.8512680001586 | 81 |

Do **not** quote these forward / total numbers as GPU compute latency. `results/README.md` explains the clock drop during ~1.7 s drvfs reads.

VRAM in this file is the same torch peaks (342.15869140625 / 2174.0) and nvidia-smi peak 2761 / baseline 467.

### 2c. Timing only, preload from `/mnt/d` — same folder `pillar_fp32_mini`

File: `/workspace/cmpe249/perception/results/pillar_fp32_mini/timing_pillar_fp32_mini_val_preload.json`  
`preload`: true. `e2e_note`: “with --preload, load_ms is measured during preload, not between model calls.” Dataroot: `/mnt/d/datasets/nuscenes`. `n_samples`: 81.

| Stage (`latency_ms`) | mean | p50 | p95 | n |
|---|---|---|---|---|
| `load_ms` | 154.3133432344432 | 152.28139200007718 | 185.26273799943738 | 81 |
| `prep_ms` | 13.832103456737924 | 13.615325000500889 | 15.944639999361243 | 81 |
| `forward_ms` | 59.52414128392932 | 58.44999700093467 | 63.75416699847847 | 81 |
| `post_ms` | 0.24747244455800593 | 0.23051099924487062 | 0.3361950002727099 | 81 |
| `total_ms` | 73.60371718522525 | 72.33541900131968 | 79.8328360015148 | 81 |
| `e2e_ms` | 227.91706041966847 | 226.30731200115406 | 267.7929099991161 | 81 |

These are the preload numbers in the first table of `results/README.md` (that README already rounds: prep 13.8 / 13.6 / 15.9, forward 59.5 / 58.4 / 63.8, total 73.6 / 72.3 / 79.8, load 154.3 / 152.3 / 185.3). They are a **different run** from A1 preload (A1 used ext4 and is slightly faster: total mean 72.434… vs 73.604…). For the A1/A4/A2 comparison table, use the A1 preload file, not this one.

### 2d. Timing only, streaming from WSL ext4 — `pillar_fp32_mini_streaming_ext4`

**No eval** in this directory (timing only; no `eval.log`, no `metrics_summary.json`).

File: `/workspace/cmpe249/perception/results/pillar_fp32_mini_streaming_ext4/timing_pillar_fp32_mini_val.json`  
`preload`: false. Dataroot: `/home/quoc/data/nuscenes`. `n_samples`: 81. This is the “forward mean/p95, ext4 stream” / “total mean/p95, ext4 stream” column for Pillar FP32 in `results/README.md`.

| Stage (`latency_ms`) | mean | p50 | p95 | n |
|---|---|---|---|---|
| `load_ms` | 69.93076728388216 | 56.98262499936391 | 122.88217099921894 | 81 |
| `prep_ms` | 31.687593037161236 | 29.823890001352993 | 45.54583199933404 | 81 |
| `forward_ms` | 92.99026096286306 | 93.15696900011972 | 110.85038400051417 | 81 |
| `post_ms` | 0.2585323210591867 | 0.2380699988862034 | 0.38479500108223874 | 81 |
| `total_ms` | 124.93638632108348 | 123.46636499933084 | 141.62588200088067 | 81 |
| `total_with_load_ms` | 194.86715360496564 | 181.94098500134714 | 263.94636199802335 | 81 |

Slide-friendly (rounded 1 dp, ms): model-only total **124.9 / 123.5 / 141.6**; forward **93.0 / 93.2 / 110.9**. VRAM keys match A1 (torch alloc 342.15869140625, reserved 2174.0, smi peak 2761, baseline 467).

---

## 3. Pillar FP16, official cell A4-mini

Eval **did finish**. Same Pillar checkpoint and config as A1. Precision is CUDA AMP autocast around the forward, not TensorRT and not `model.half()` (`MODEL_CARD.md` “FP16 (precision='fp16')”; `GO_NO_GO.md` fallback definition).

- Manifest: `/workspace/cmpe249/perception/results/pillar_fp16_mini/A4-mini_pillar_fp16_v1.0-mini_mini_val.manifest.json`
  - `timestamp_america_los_angeles`: 2026-11-12 15:07:47 PST
  - `matrix_cell_id`: A4-mini; `precision`: fp16
  - `inference_git_commit`: `7cce4d79d04dd918be755748c3186571b5db2901`, `git_dirty` false
  - Same checkpoint SHA256 `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a`
  - Split: v1.0-mini / mini_val, `sample_count` 81

### Accuracy — nuScenes-mini / mini_val, not zoo-comparable

File: `/workspace/cmpe249/perception/results/pillar_fp16_mini/eval_mini_val/metrics_summary.json`  
Also `…/summary.json` and bit-identical `/workspace/cmpe249/eval_work/experiments/runs/A4-mini/metrics.json`.

| Metric | Exact | Rounded (4 dp) | Key |
|---|---|---|---|
| mAP | 0.4371171264659651 | 0.4371 | `mean_ap` |
| NDS | 0.49930772296783343 | 0.4993 | `nd_score` |
| mATE | 0.44452641056714476 | 0.4445 | `tp_errors.trans_err` |
| mASE | 0.45702763578614175 | 0.4570 | `tp_errors.scale_err` |
| mAOE | 0.5840982560195597 | 0.5841 | `tp_errors.orient_err` |
| mAVE | 0.3848273591083422 | 0.3848 | `tp_errors.vel_err` |
| mAAE | 0.3220287411703029 | 0.3220 | `tp_errors.attr_err` |

Per-class AP (`mean_dist_aps`):

| Class | Exact AP | Rounded (4 dp) |
|---|---|---|
| car | 0.8841825639673494 | 0.8842 |
| truck | 0.6911012486826589 | 0.6911 |
| bus | 0.9684789459061417 | 0.9685 |
| trailer | 0.0 | 0.0000 |
| construction_vehicle | 0.0 | 0.0000 |
| pedestrian | 0.8744540824527814 | 0.8745 |
| motorcycle | 0.5479785439085489 | 0.5480 |
| bicycle | 0.2683608313974022 | 0.2684 |
| traffic_cone | 0.13661504834476917 | 0.1366 |
| barrier | 0.0 | 0.0000 |

`eval.log` in this directory ends with this summary. Metrics match A1 to 4 decimals; they are not bit-identical (mAP differs at the 5th decimal: 0.43712 vs 0.43706). `MODEL_CARD.md` also records a 10-frame hook check: 594/594 fp32 boxes matched in fp16 within 0.5 m (`results/pillar_fp16_mini/fp16_check_pillar_mini_val.json` key `hooked_fp16_vs_fp32_total`: `n_ref_boxes` 594, `matched` 594, `unmatched_within_0.5m` 0).

### Latency — preload

File: `/workspace/cmpe249/perception/results/pillar_fp16_mini/timing_pillar_fp16_mini_val_preload.json`  
`preload`: true. `n_samples`: 81. Dataroot: `/home/quoc/data/nuscenes`. `model_load_s`: 8.702067491998605.

| Stage (`latency_ms`) | mean | p50 | p95 | n |
|---|---|---|---|---|
| `load_ms` | 83.45304109885255 | 83.78743799949007 | 120.70282400054566 | 81 |
| `prep_ms` | 15.366181678944956 | 14.697232998514664 | 19.490900998789584 | 81 |
| `forward_ms` | 66.29007390121707 | 62.824904000081006 | 90.096893000009 | 81 |
| `post_ms` | 0.35023674075843847 | 0.3143049998470815 | 0.5247330009297002 | 81 |
| **`total_ms`** | **82.00649232092047** | **77.47605599979579** | **111.48927899921546** | 81 |
| `total_with_load_ms` | 165.459533419773 | 164.82877700036624 | 203.4177319983428 | 81 |

Slide-friendly (rounded 1 dp, ms): model-only total **82.0 / 77.5 / 111.5**; forward **66.3 / 62.8 / 90.1**. FP16 was **not faster** than FP32 on this 2070 (forward mean 66.3 vs 59.0 ms preloaded). `MODEL_CARD.md` states the same.

### Latency — ext4 streaming

File: `/workspace/cmpe249/perception/results/pillar_fp16_mini/timing_pillar_fp16_mini_val.json`  
`preload`: false. `n_samples`: 81. Dataroot: `/home/quoc/data/nuscenes`.

| Stage (`latency_ms`) | mean | p50 | p95 | n |
|---|---|---|---|---|
| `load_ms` | 88.85131803691803 | 86.0804409985576 | 157.42873300041538 | 81 |
| `prep_ms` | 35.09195433340479 | 33.65961700001208 | 49.7648599994136 | 81 |
| `forward_ms` | 113.05544822212535 | 107.93435100094939 | 155.67823099991074 | 81 |
| `post_ms` | 0.33126960496937735 | 0.30744400100957137 | 0.5873200007044943 | 81 |
| `total_ms` | 148.4786721604995 | 142.7637600008893 | 189.5991370001866 | 81 |
| `total_with_load_ms` | 237.32999019741754 | 238.1568810014869 | 301.3339259996428 | 81 |

Slide-friendly (rounded 1 dp, ms): model-only total **148.5 / 142.8 / 189.6**; forward **113.1 / 107.9 / 155.7**.

### VRAM

Both FP16 timing files, keys under `vram`:

| Key | Value |
|---|---|
| `weights_allocated_MiB_after_load` | 22.9931640625 |
| `torch_max_memory_allocated_MiB` | 272.52490234375 |
| `torch_max_memory_reserved_MiB` | 1960.0 |
| `nvidia_smi_baseline_used_MiB_before_load` | 467 |
| `nvidia_smi_peak_used_MiB_during_run` | 2549 |

---

## 4. Voxel 0.075 FP32, official cell A2-mini (eval finished)

This is **not** a dump-only run. Official DetectionEval completed on all 81 mini_val samples.

- Manifest: `/workspace/cmpe249/perception/results/voxel0075_fp32_mini/A2-mini_voxel0075_fp32_v1.0-mini_mini_val.manifest.json`
  - `timestamp_america_los_angeles`: 2026-11-12 15:10:05 PST
  - `matrix_cell_id`: A2-mini; `model` / `detector`: voxel0075; `precision`: fp32
  - `inference_git_commit`: `7cce4d79d04dd918be755748c3186571b5db2901`, `git_dirty` false
  - Checkpoint SHA256 `147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182`
  - Config `cbgs_voxel0075_res3d_centerpoint.yaml`; voxel size `[0.075, 0.075, 0.2]`; range `[-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]`
  - Split: v1.0-mini / mini_val, `sample_count` 81

**Checkpoint provenance (must be said if voxel accuracy is shown):** official OpenPCDet Drive link `1XOHAWm1MPkCKr1gqmc3TWi5AYZgPsgxU` returned HTTP 404 on 2026-11-12. The file used is a community re-upload by hongbozheng on OpenPCDet issue #1704 (Drive id `1foAvIj8x-FQCRCv4_SzCUrBKIi20Pnox`). SHA256 is for the file actually downloaded, not byte-compared to an official original. Sources: `CHECKPOINTS.md`; `eval_work/experiments/RESULTS.md`.

### Accuracy — nuScenes-mini / mini_val, not zoo-comparable

File: `/workspace/cmpe249/perception/results/voxel0075_fp32_mini/eval_mini_val/metrics_summary.json`  
Also `…/summary.json` and bit-identical `/workspace/cmpe249/eval_work/experiments/runs/A2-mini/metrics.json`. `eval.log` ends with this summary.

| Metric | Exact | Rounded (4 dp) | Key |
|---|---|---|---|
| mAP | 0.5377745851268038 | 0.5378 | `mean_ap` |
| NDS | 0.562124567361704 | 0.5621 | `nd_score` |
| mATE | 0.4156601031166122 | 0.4157 | `tp_errors.trans_err` |
| mASE | 0.43766858254340335 | 0.4377 | `tp_errors.scale_err` |
| mAOE | 0.5265113057272407 | 0.5265 | `tp_errors.orient_err` |
| mAVE | 0.3817738589189271 | 0.3818 | `tp_errors.vel_err` |
| mAAE | 0.30601340171079483 | 0.3060 | `tp_errors.attr_err` |

Per-class AP (`mean_dist_aps`):

| Class | Exact AP | Rounded (4 dp) |
|---|---|---|
| car | 0.9022444928683788 | 0.9022 |
| truck | 0.805935633040512 | 0.8059 |
| bus | 0.9901691815272065 | 0.9902 |
| trailer | 0.0 | 0.0000 |
| construction_vehicle | 0.0 | 0.0000 |
| pedestrian | 0.9229518302217692 | 0.9230 |
| motorcycle | 0.7500946197880677 | 0.7501 |
| bicycle | 0.4970658203672725 | 0.4971 |
| traffic_cone | 0.5092842734548304 | 0.5093 |
| barrier | 0.0 | 0.0000 |

Same zero-GT caveat for trailer / construction_vehicle / barrier as A1/A4.

### Latency — preload

File: `/workspace/cmpe249/perception/results/voxel0075_fp32_mini/timing_voxel_fp32_mini_val_preload.json`  
`preload`: true. `n_samples`: 81. Dataroot: `/home/quoc/data/nuscenes`. `model_load_s`: 7.861511952998626.

| Stage (`latency_ms`) | mean | p50 | p95 | n |
|---|---|---|---|---|
| `load_ms` | 53.601952395071336 | 51.31500099923869 | 76.93055900017498 | 81 |
| `prep_ms` | 41.202414481328255 | 39.71627600003558 | 52.813771999353776 | 81 |
| `forward_ms` | 106.60156682736411 | 106.56849900078669 | 117.93528999987757 | 81 |
| `post_ms` | 0.24516101223492082 | 0.2260999990539858 | 0.358209001205978 | 81 |
| **`total_ms`** | **148.0491423209273** | **148.33452699895133** | **163.2654149998416** | 81 |
| `total_with_load_ms` | 201.65109471599862 | 202.7058900002885 | 233.17976199905388 | 81 |

Slide-friendly (rounded 1 dp, ms): model-only total **148.0 / 148.3 / 163.3**; forward **106.6 / 106.6 / 117.9**.

### Latency — ext4 streaming

File: `/workspace/cmpe249/perception/results/voxel0075_fp32_mini/timing_voxel_fp32_mini_val.json`  
`preload`: false. `n_samples`: 81. Dataroot: `/home/quoc/data/nuscenes`.

| Stage (`latency_ms`) | mean | p50 | p95 | n |
|---|---|---|---|---|
| `load_ms` | 55.238756024720466 | 55.1730890001636 | 83.4477930002322 | 81 |
| `prep_ms` | 97.87668829635493 | 100.19347500019649 | 124.42319899855647 | 81 |
| `forward_ms` | 115.1776417530606 | 114.65360100010002 | 128.84880499950668 | 81 |
| `post_ms` | 0.25828197523182617 | 0.24662500072736293 | 0.38805300027888734 | 81 |
| `total_ms` | 213.31261202464736 | 211.7670219995489 | 239.276816999336 | 81 |
| `total_with_load_ms` | 268.55136804936785 | 270.1133730006404 | 323.2164790006209 | 81 |

Slide-friendly (rounded 1 dp, ms): model-only total **213.3 / 211.8 / 239.3**; forward **115.2 / 114.7 / 128.8**.

### VRAM (full 81-sample A2 run)

Both A2 timing files, keys under `vram`:

| Key | Value |
|---|---|
| `weights_allocated_MiB_after_load` | 35.16357421875 |
| `torch_max_memory_allocated_MiB` | 415.3603515625 |
| `torch_max_memory_reserved_MiB` | 508.0 |
| `nvidia_smi_baseline_used_MiB_before_load` | 467 |
| `nvidia_smi_peak_used_MiB_during_run` | 1087 |

---

## 5. Voxel 0.075 FP32 smoke — NO eval

Directory: `/workspace/cmpe249/perception/results/voxel0075_fp32_smoke/`  
Contents: `bench.log`, `commands.txt`, `timing_voxel_fp32_mini_val_preload.json`, `timing_voxel_fp32_mini_val_preload_per_frame.jsonl` only. **No `eval.log`, no dump JSON, no `metrics_summary.json`.** Do not invent an mAP/NDS for this run.

File: `timing_voxel_fp32_mini_val_preload.json`  
`preload`: true. **`n_samples`: 10** (`command` includes `--limit 10`). Dataroot: `/mnt/d/datasets/nuscenes`. Same voxel checkpoint SHA256. `model_load_s`: 13.026038563000839.

| Stage (`latency_ms`) | mean | p50 | p95 | n |
|---|---|---|---|---|
| `load_ms` | 119.68503690040961 | 129.06320850015618 | 151.04428045042366 | 10 |
| `prep_ms` | 35.35507990000042 | 35.128352000356244 | 45.13505899976735 | 10 |
| `forward_ms` | 103.5058157000094 | 102.74574399954872 | 112.40001554979244 | 10 |
| `post_ms` | 0.24384520002058707 | 0.23209849950944772 | 0.343451000026107 | 10 |
| `total_ms` | 139.1047408000304 | 136.90047700038122 | 156.06918535077057 | 10 |
| `e2e_ms` | 258.78977770044 | 265.1729240005807 | 307.11346580119425 | 10 |

VRAM: `torch_max_memory_allocated_MiB` 404.53759765625; `torch_max_memory_reserved_MiB` 442.0; `nvidia_smi_peak_used_MiB_during_run` 1021; baseline 467; weights 35.16357421875. Slightly lower than the full 81-sample A2 peaks because this is a 10-frame `/mnt/d` smoke, not the official cell. `results/README.md` also records “558/558 params loaded.”

---

## Disagreements (same config, more than one run)

1. **Pillar FP32 accuracy: `pillar_fp32_mini` vs A1-mini.** mAP is identical (`0.4370646795505662`). NDS differs at the 8th decimal (`0.4993474109504062` vs `0.4993474645211541`). Logs/docs give the reason: different inference git state (dirty `c4da4a39…` vs clean `7cce4d79…`). Use A1. Documented in `SUPERSEDED.md`.
2. **Pillar FP32 preload latency: early `/mnt/d` preload vs A1 ext4 preload.** total_ms mean 73.6037… vs 72.4344…; forward 59.5241… vs 59.0028…. Same model and split; different dataroot and time of day. For the three-way comparison, use A1 (same ext4 dataroot and same clean commit as A4 and A2).
3. **Pillar FP32 streaming `/mnt/d` vs ext4.** load_ms mean 1719.2 vs 69.9; forward_ms mean 221.7 vs 93.0. `results/README.md` attributes the `/mnt/d` inflation to GPU clock drop while waiting on drvfs I/O. Quote ext4 streaming or preload, not drvfs streaming, as system-relevant latency.
4. **Voxel smoke (10 frames, `/mnt/d`, no eval) vs A2 (81 frames, ext4, eval finished).** Order of magnitude agrees (preload forward ~103.5 vs ~106.6 ms) but they are not interchangeable. Use A2 for the deck.
5. **A1 vs A4 metrics.** Same split and checkpoint; FP16 mAP/NDS match to 4 decimals but are not bit-identical. That is expected AMP error, not a failed eval.

---

## GO / NO-GO decision

Source file: `/workspace/cmpe249/perception/GO_NO_GO.md`.

The written question was: “Is CenterPoint-Voxel (0.075) the primary comparison, or do we fall back to Pillar FP32 vs AMP FP16?” Decision deadline: end of day Sunday, 15 November 2026, America/Los_Angeles. The file is the criterion **before** GPU time, and it includes a fill-in form.

**The form was never filled.** The block still reads:

```
Date (America/Los_Angeles):
Decision:  GO voxel 0.075  |  NO-GO, Pillar FP32 vs AMP FP16
torch / CUDA / spconv versions:
nvidia-smi peak during infer (MiB):
torch max_memory_allocated (MiB):
Loaded weights (loaded X/Y):
Frame used (mini token or sample_frame.npy, #sweeps):
M boxes / top classes:
Latency ms (warmup n, mean, p50, p95):
Notes / failure (paste the error, do not paraphrase away a crash):
Decided by:
```

There is no `GO_NO_GO_DECISION.md`. Do not invent a signed “GO” line.

Criteria, paraphrased closely from the file:

- GO requires all of: (1) spconv imports and runs on sm_75 (`torch.cuda.get_device_capability(0) == (7, 5)`, `spconv-cu121` or a documented fallback, no “no kernel image”); (2) voxel 0.075 checkpoint loads and SHA256 matches `CHECKPOINTS.md` (`147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182`); (3) one frame infers under the VRAM budget with sane finite boxes — peak allocated VRAM ≤ 4.0 GB (team budget); OOM or peak > 6.0 GB is an automatic no-go; (4) latency is measured after ≥10 warmup forwards; no fps gate, but a hang, crash, or typical forward > 1000 ms is a no-go.
- If all four pass: “the Nov 19 comparison is **Pillar vs Voxel 0.075**, both exposed through the same API and launch param.”
- If any gate fails: stop spending the week on the compiler; comparison becomes the same Pillar node, `precision='fp32'` vs `precision='fp16'` (CUDA AMP around the forward, not TensorRT, not `model.half()`, not Autoware).

What the later measurements show, mapped to those gates (this is evidence, not a filled decision):

- `capability: [7, 5]` in every timing JSON. `SETUP_WSL.md`: spconv-cu121 2.3.8, “SubMConv3d + SparseConv3d forward on cuda OK (FP32 and autocast FP16).”
- A2 checkpoint SHA256 matches `CHECKPOINTS.md`. Smoke log recorded 558/558 params loaded (`results/README.md`).
- Full 81-sample A2 run completed with no OOM. `vram.torch_max_memory_allocated_MiB` 415.3603515625; `nvidia_smi_peak_used_MiB_during_run` 1087 — both well under the 4.0 GB budget (and under 6.0 GB).
- Latency measured, warmup 10. A2 preload `forward_ms.mean` 106.60156682736411 ≪ 1000 ms.

`results/README.md` (Round 2 table) and `perception/docs/SLIDE_NOTES.md` subsequently treat Pillar vs Voxel 0.075 as the comparison and also report Pillar FP16 as a third cell. FP16 was therefore run as an extra measurement, not only as a fallback.

---

## Comparison table for slides

All accuracy is **nuScenes v1.0-mini / mini_val (81 samples), not comparable to OpenPCDet zoo val.** Latency is `bench_mini.py` model-only `latency_ms.total_ms` (prep + forward + post, no load, no ROS), 10 warmup forwards, batch 1, 10 sweeps, MSI RTX 2070. VRAM is from the same timing JSON. Blank + **missing** means that artifact is not on this box.

Exact values are in the sections above. The numeric cells below use the slide-friendly rounding declared at the top (4 dp for mAP/NDS, 1 dp for ms). nvidia-smi peaks are whole-GPU.

| | Pillar FP32 (A1-mini) | Pillar FP16 (A4-mini) | Voxel 0.075 FP32 (A2-mini) |
|---|---|---|---|
| Split | v1.0-mini / mini_val (81) | v1.0-mini / mini_val (81) | v1.0-mini / mini_val (81) |
| mAP | 0.4371 | 0.4371 | 0.5378 |
| NDS | 0.4993 | 0.4993 | 0.5621 |
| AP car / ped / bus / truck | 0.8840 / 0.8745 / 0.9685 / 0.6907 | 0.8842 / 0.8745 / 0.9685 / 0.6911 | 0.9022 / 0.9230 / 0.9902 / 0.8059 |
| AP moto / bike / cone | 0.5483 / 0.2684 / 0.1363 | 0.5480 / 0.2684 / 0.1366 | 0.7501 / 0.4971 / 0.5093 |
| AP trailer / constr. veh. / barrier | 0.0000 / 0.0000 / 0.0000 (no GT in mini_val) | 0.0000 / 0.0000 / 0.0000 (no GT in mini_val) | 0.0000 / 0.0000 / 0.0000 (no GT in mini_val) |
| mATE / mASE / mAOE / mAVE / mAAE | 0.4445 / 0.4570 / 0.5834 / 0.3846 / 0.3223 | 0.4445 / 0.4570 / 0.5841 / 0.3848 / 0.3220 | 0.4157 / 0.4377 / 0.5265 / 0.3818 / 0.3060 |
| Preload `total_ms` mean / p50 / p95 | 72.4 / 72.5 / 76.7 | 82.0 / 77.5 / 111.5 | 148.0 / 148.3 / 163.3 |
| Preload `forward_ms` mean / p50 / p95 | 59.0 / 58.7 / 61.9 | 66.3 / 62.8 / 90.1 | 106.6 / 106.6 / 117.9 |
| Ext4 stream `total_ms` mean / p95 | 124.9 / 141.6 | 148.5 / 189.6 | 213.3 / 239.3 |
| Ext4 stream `forward_ms` mean / p95 | 93.0 / 110.9 | 113.1 / 155.7 | 115.2 / 128.8 |
| torch `max_memory_allocated_MiB` | 342.16 | 272.52 | 415.36 |
| torch `max_memory_reserved_MiB` | 2174.0 | 1960.0 | 508.0 |
| nvidia-smi peak / baseline (MiB) | 2761 / 467 | 2549 / 467 | 1087 / 467 |
| Official nuScenes **val** mAP / NDS | **missing** (not run) | **missing** (not run) | **missing** (not run) |
| ROS 2 e2e / inference latency | prelim only (see ROS section); not ingested by eval_work | **missing** | **missing** |
| RViz / bag capture of this variant | one Pillar PNG (see assets); no bag | **missing** | **missing** |
| Checkpoint | official zoo SHA256 `955a3e38…` | same official zoo weights, AMP autocast | community re-upload SHA256 `147486b6…` (official link 404) |

Sources for the three columns: A1/A4/A2 `eval_mini_val/metrics_summary.json` and the preload / streaming timing JSON files cited above. Ext4 stream for Pillar FP32 is `pillar_fp32_mini_streaming_ext4/timing_pillar_fp32_mini_val.json` (timing-only folder, no separate A1 streaming file).

---

## Published reference numbers (OpenPCDet README, nuScenes val, not ours)

Verified against:

- Local tree: `/workspace/cmpe249/third_party/OpenPCDet/README.md`, section “NuScenes 3D Object Detection Baselines” (table starting at line 215), commit pinned by `CHECKPOINTS.md` / manifests as `233f849829b6ac19afb8af8837a0246890908755`.
- Fetched copy of the same commit: `https://raw.githubusercontent.com/open-mmlab/OpenPCDet/233f849829b6ac19afb8af8837a0246890908755/README.md`. The CenterPoint rows match the local file exactly.

The table header is `mATE | mASE | mAOE | mAVE | mAAE | mAP | NDS`. The section text says only “All models are trained with 8 GPUs and are available for download.” It does **not** print the word “val” on the CenterPoint rows. In the same README’s changelog, the TransFusion-L and BEVFusion rows of this same table are described as scores “on Nuscenes validation dataset.” Team docs (`MODEL_CARD.md` “Published zoo accuracy”; `eval_work/experiments/RESULTS.md`) treat the CenterPoint rows as official **val**, not test and not mini. On a slide, attribute them as **OpenPCDet README, nuScenes val, not our measurement** and keep them visually separate from mini_val.

README mATE/mASE/… are on a **percent** scale (e.g. 31.13). Our `tp_errors` are on a 0–1 scale. Do not put 31.13 next to 0.4445 without saying so.

| Config | mAP | NDS | mATE | mASE | mAOE | mAVE | mAAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| CenterPoint-PointPillar `cbgs_dyn_pp_centerpoint.yaml` | 50.03 | 60.70 | 31.13 | 26.04 | 42.92 | 23.90 | 19.14 |
| CenterPoint voxel 0.1 `cbgs_voxel01_res3d_centerpoint.yaml` | 56.03 | 64.54 | 30.11 | 25.55 | 38.28 | 21.94 | 18.87 |
| CenterPoint voxel 0.075 `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 | 66.48 | 28.80 | 25.43 | 37.27 | 21.55 | 18.24 |

---

## ROS 2 preliminary measurement (Pillar FP32 only)

Not a `bench_mini.py` number. Not ingested into `eval_work` (`RESULTS.md` still has an empty latency table and a placeholder accuracy-vs-latency figure). The JSON/JSONL logs themselves are **not** on this box; only the text report is.

Source: `/workspace/cmpe249/ros2_ws/logs/pillar_report.txt`.

Caveats, quoted from the report: `run.used_stub: False`; `run.precision: fp32`; `run.model: pillar`; `run.git_commit: a8b279dcf37ef2df75b0abe9e7b13adc95b26ba0 dirty: True`; `run.notes: perception_git=99df2c7099a9ad26f1a428b4df2b669d598ecec2 (clean, imported in place read-only)` — this is **not** perception `7cce4d79…`. Checkpoint SHA256 matches the official Pillar zoo file. `run.started_at: 2026-11-12T23:14:24.500Z` / `run.finished_at: 2026-11-12T23:17:00.545Z` (15:14–15:17 America/Los_Angeles). Publisher: `n=312 elapsed_s=155.999 achieved_hz=1.994 target_hz=2.0` (“Did not sustain target 2.0 Hz; achieved 1.994 Hz (not faked).”). `dropped_frames`: 13. `warmup_frames_excluded`: 10. `n_frames_total`: 278, `n_frames_warmup`: 10, non-warmup n=268. `used_stub frames: 0`. `PROFILER_VALIDATOR: PASS`. `gpu_mem_baseline_mib`: 498.0.

From the report `summary` JSON and the printed aggregates (non-warmup):

| Field | Value |
|---|---|
| `e2e_mean_ms` / `e2e_p50_ms` / `e2e_p95_ms` | 198.82344106417983 / 187.52670288085938 / 319.3743392944336 |
| `inference_mean_ms` / `inference_p50_ms` / `inference_p95_ms` | 115.38860480465107 / 108.95762634277344 / 178.42762908935435 |
| `sensor_to_publish_mean_ms` / p50 / p95 | 208.58679478204073 / 197.11080169677734 / 330.13196868896483 |
| `gpu_mem_mib_peak` / `gpu_mem_mib_peak_minus_baseline` | 2146.0 / 1648.0 |
| `cpu_process_percent_mean` / `cpu_system_percent_mean` / `gpu_util_percent_mean` | 39.97798696596668 / 13.297755249818985 / 19.66183924692252 |
| `host_ram_process_mib_peak` / `host_ram_system_used_mib_peak` | 1639.171875 / 1948.57421875 |
| `detection_hz_from_frames` | n=278, elapsed_s=144.653, hz=1.915 |

The MSI-side log paths cited in the report (`/home/quoc/cmpe249/ros2_ws/logs/msi_pillar_fp32_prelim.json` and `.jsonl`) were not copied onto this box. No rosbag / mcap / db3 was found anywhere under `/workspace`.

---

## Assets available

Box file mtimes under `/workspace` are almost all 2026-11-16 21:10–21:11 America/Los_Angeles (bulk sync). That is **not** a reliable capture date. “Newer than Nov 12” therefore matches nearly every image on the box, including unrelated marketing/proof files under `/workspace/proof` and `/workspace/marketing`, which are not this project. Below are the **project-relevant** figures and captures.

### Usable for the CenterPoint + ROS 2 talk

| Path | What it is | Notes |
|---|---|---|
| `/workspace/cmpe249/ros2_ws/docs/rviz_pillar_20261112_1516.png` | RViz capture, Pillar, 1476×997 RGBA | Filename date 2026-11-12 15:16; 388,640 bytes. Only RViz screenshot found. No matching voxel or FP16 capture. |
| `/workspace/cmpe249/eval_work/experiments/runs/per_class_ap_A1_A2_A4_mini_val.pdf` | Grouped per-class AP bar chart, A1 / A2 / A4 | Matplotlib title: “Per-class AP — nuScenes v1.0-mini, mini_val (2 scenes, 81 samples), NOT comparable to zoo val.” CreationDate Thu Nov 12 14:15:56 2026 PST. |
| `/workspace/cmpe249/eval_work/experiments/runs/accuracy_vs_latency_PLACEHOLDER.pdf` | Placeholder plot | Title/subject: “PLACEHOLDER: no real data.” Do not put this on a results slide. |
| `/workspace/cmpe249/eval_work/experiments/runs/pillar_fp32_mini_val/per_class_ap_mini_val.pdf` | Per-class AP for the **superseded** early Pillar FP32 run | Do not use; see `SUPERSEDED.md`. |
| `/workspace/cmpe249/cmpe249-centerpoint-ros2/paper/main.pdf` | IEEE paper skeleton PDF | Figures inside are still placeholders (`paper/figures/` has only a README). |
| `/workspace/cmpe249/cmpe249-centerpoint-ros2/video/storyboard.md` | 2-minute video storyboard (text) | No video file in that folder. |
| `/workspace/cmpe249/cmpe249-centerpoint-ros2/slides/outline.md` | 10-minute slide outline | Cells still marked TBD; this facts sheet is the fill-in source. |
| `/workspace/cmpe249/grades-proposal-comment.png` | Course proposal comment screenshot | Context only, not a result figure. |
| `/workspace/cmpe249/project-proposal-feedback.png` | Course proposal feedback screenshot | Context only. |
| `/workspace/cmpe249/QuocDungLam - CMPE249 - Project Proposal.pdf` | Submitted proposal | Context only. |

### Present on the box but not CenterPoint talk results

- **Track A (2D COCO / KITTI, different assignment):** heatmaps, qualitative JPGs, and four MP4s under `/workspace/cmpe249/trackA/` (e.g. `trackA/analysis/fig_heatmap.png`, `fig_perclass.png`, `fig_speed_accuracy.png`, `fig_kitti_recall_height.png`; `trackA/results/ngdet_cli_100/video_*.mp4`; `trackA/results/qual/qual_*.jpg`). Do not present these as CenterPoint / nuScenes results.
- **Course repo / third-party / dataset maps:** images under `/workspace/cmpe249/repo/`, `/workspace/cmpe249/third_party/OpenPCDet/docs/`, `/workspace/cmpe249/eval_data/nuscenes/maps/`, `/workspace/cmpe249/smokedata/`.
- **No rosbags, no mcap, no db3** under `/workspace`.
- **No recorded RViz clip or talk video** under `/workspace/cmpe249`.
- Expected paper figures still missing from `/workspace/cmpe249/cmpe249-centerpoint-ros2/paper/figures/`: `architecture.pdf`, `ros_graph.pdf`, `accuracy_vs_latency.pdf`, `system_resources.pdf`, `failure_collage.pdf`.

---

## Gaps (what the deck still lacks)

1. **No built slide deck** — only `slides/outline.md` (cells still “TBD”) and this facts sheet. Nothing has been submitted or published.
2. **No official nuScenes val (or larger honest split) DetectionEval.** Every accuracy number we have is mini_val, 81 samples, 2 scenes. Zoo val remains reference-only.
3. **No signed GO/NO-GO form** in `GO_NO_GO.md`, even though voxel clearly cleared the written gates and was fully evaluated.
4. **No ROS 2 latency for Pillar FP16 or Voxel**, and no eval_work-ingested sidecar log for any variant. The one Pillar FP32 ROS prelim is on a dirty `ros2_ws` tree and a different perception commit; the JSONL is not on this box.
5. **No rosbag and no recorded demo video** for the 1:30 talk slot or the 2-minute course video. Only one still RViz PNG, Pillar only. No voxel or FP16 capture, no second viewpoint.
6. **No qualitative CenterPoint failure collage** (miss / false-positive frames with cameras or BEV). `FAILURE_NOTES.md` has class counts only. Track A JPGs are the wrong task.
7. **`accuracy_vs_latency.pdf` and `system_resources.pdf` are missing** as real figures (the only accuracy-vs-latency PDF is watermarked “PLACEHOLDER: no real data”). `ros_graph.pdf` and `architecture.pdf` are also missing.
8. **No HPC / second-machine numbers.** The outline still lists this as an open setup question.
9. **No TensorRT / Autoware / VoxelNeXt measurements** (correctly off the critical path; say so if asked).
10. **GitHub repo still not created / skeleton not pushed** as of the last docs-lead status (local skeleton only). Mention only if the talk claims a public or shared repo.

When a slide would need one of the missing items, say “we have not measured that” or leave the cell blank — do not fill it from zoo numbers or from Track A.

## Required caveats (from Ricku/Kai, Nov 17)
- Voxel 0.075 checkpoint provenance: official OpenPCDet Drive link returns HTTP 404 (checked 2026-11-12; OpenPCDet issue #1767). Used community re-upload from issue #1704, SHA256 147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182; not byte-compared to an official original. Footnote every Voxel row. Full text: /workspace/cmpe249/perception/CHECKPOINTS.md.
- Headline metric = official 10-class nuScenes mAP/NDS, labeled "nuScenes v1.0-mini mini_val (81 samples), not comparable to official val/zoo results". 7-class mini mAP (excluding trailer, construction_vehicle, barrier: 0 GT in mini_val) is supplementary only.
- Other sources: perception/docs/SLIDE_NOTES.md (Cap, 6754b44); eval_work RESULTS.md (Ricku); Ricku's md+LaTeX table due Nov 18.

## Ricku draft table (Nov 17, 8:45 PM PT) — use for the deck's results slide
- Table: /workspace/cmpe249/eval_work/experiments/results/draft_table_nov18.md and .tex; plot (vector): eval_work/experiments/runs/accuracy_vs_latency_mini_val.pdf (feat/eval 0783405, local).
- Accuracy: mini_val at perception 7cce4d7. End-to-end ROS latency from Horse's clean MSI runs (feat/ros2 6e3de9a, perception 99df2c7):
  - Pillar FP32: mAP 0.4371, e2e p50/p95 188.81 / 327.44 ms
  - Voxel0075 FP32: mAP 0.5378, e2e p50/p95 240.55 / 349.13 ms
  - Pillar FP16: no ROS run yet (latency pending)
- 7-class supplementary mAP: 0.6244 / 0.7682 / 0.6245 (Pillar FP32 / Voxel / Pillar FP16).
- Required footnotes: mini, not comparable to val; Voxel weights are a community re-upload; cold-start runs that published under 2 Hz; ROS score threshold 0.1 vs offline 0.05; two different perception commits (accuracy 7cce4d7 vs ROS latency 99df2c7). The prelim dirty run is in the appendix only.
