# Results (living)

**Date:** Thursday, Nov 12, 2026 (America/Los_Angeles)  
**Status:** One official DetectionEval cell has been ingested: Pillar FP32 on `v1.0-mini` / `mini_val`. Every other cell is `—`. Nothing in this file is an estimate.

The planned matrix lives in `EXPERIMENT_MATRIX.md`. Regenerated table fragments can be written by `python experiments/tables.py`. Our independent harness outputs for this cell are in `experiments/runs/pillar_fp32_mini_val/`.

## Split label (read this first)

**nuScenes v1.0-mini, mini_val (2 scenes, 81 samples), NOT comparable to zoo val numbers.**

`mini_val` is `scene-0103` and `scene-0916` only. These numbers must never be placed next to OpenPCDet zoo val scores (the reference table at the bottom) as if they were the same split.

## Provenance caveat

Cap's dump sidecar records `inference_git_commit` `c4da4a39c9ee6cd31532199618eb237ed1f7799b`, but the code that actually ran also included a detector config fix later committed as `44506f81edcf9425403841ac284077ac6bff912d` (`fix(detector): resolve nested _BASE_CONFIG_ against the yaml's directory`). The perception tree was **dirty** at dump time (`git_dirty=true`). The sidecar has no `git_dirty` field.

Other dump provenance used for this row: `dump_score_threshold` 0.05; `head_score_threshold_override` original 0.1, set_to 0.05; checkpoint SHA-256 `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a`; OpenPCDet `233f849829b6ac19afb8af8837a0246890908755`; machine MSI / NVIDIA GeForce RTX 2070; dump timestamp 2026-11-12 14:50:47 America/Los_Angeles. DetectionEval was re-run by this harness on Thursday, Nov 12, 2026, 3:00:13 PM America/Los_Angeles, config `detection_cvpr_2019`.

## Detection metrics (official DetectionEval, `detection_cvpr_2019`)

Values are copied **unchanged** from our harness `metrics.json` (`mean_ap` / `nd_score` / `tp_errors` / `mean_dist_aps`). They are bit-identical to Cap's `eval_mini_val` output. Official DetectionEval also prints four-decimal summaries (mAP 0.4371, NDS 0.4993); those printed figures also match. Other matrix rows stay empty.

| Run | Model | Precision | Split | mAP | NDS | mATE | mASE | mAOE | mAVE | mAAE | Ckpt SHA256 | Commit | Date (PT) | Machine |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pillar_fp32 | pillar | fp32 | v1.0-mini / mini_val (2 scenes, 81 samples; NOT comparable to zoo val) | 0.4370646795505662 | 0.4993474109504062 | 0.4444946133114408 | 0.45700465384440336 | 0.5834193486005851 | 0.38462712925744913 | 0.3223035432348904 | 955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a | c4da4a39c9ee6cd31532199618eb237ed1f7799b (dirty; also included 44506f81edcf9425403841ac284077ac6bff912d) | 2026-11-12 14:50:47 | MSI / NVIDIA GeForce RTX 2070 |
| — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Per-class AP

Same source: our `metrics.json` `per_class_ap`. Vector bar chart: `experiments/runs/pillar_fp32_mini_val/per_class_ap_mini_val.pdf` (title states mini_val; not a zoo-val figure).

| Run | Split | car | truck | bus | trailer | construction_vehicle | pedestrian | motorcycle | bicycle | traffic_cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pillar_fp32 | v1.0-mini / mini_val (NOT comparable to zoo val) | 0.8840130417615732 | 0.6907361466827961 | 0.9684989806938185 | 0.0 | 0.0 | 0.874474674310881 | 0.54825832087465 | 0.2683787713173577 | 0.1362868598645847 | 0.0 |
| — | — | — | — | — | — | — | — | — | — | — | — |

## Latency and resources

See `LOGGING_SCHEMA.md` (v1, agreed with Horse, pending freeze). No Horse ROS sidecar log has been ingested. Cap delivered detector-internal `scripts/bench_mini.py` timings; those do not satisfy the v1 profiler contract and are **not** copied here. GPU mem is peak minus idle baseline. On the MSI, CPU and host RAM describe the WSL VM, not Windows.

| Run | Model | Precision | Machine | e2e mean | e2e p50 | e2e p95 | infer mean | infer p50 | infer p95 | CPU proc % | CPU sys % | GPU util % | GPU mem peak−base (MiB) | RAM proc peak (MiB) | RAM sys used peak (MiB) | dropped frames | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Published OpenPCDet zoo (reference only, official val, not our results)

| Config | mAP | NDS | Source |
|---|---:|---:|---|
| CenterPoint-PointPillar `cbgs_dyn_pp_centerpoint.yaml` | 50.03 | 60.70 | OpenPCDet README |
| CenterPoint voxel 0.1 `cbgs_voxel01_res3d_centerpoint.yaml` | 56.03 | 64.54 | OpenPCDet README |
| CenterPoint voxel 0.075 `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 | 66.48 | OpenPCDet README |
