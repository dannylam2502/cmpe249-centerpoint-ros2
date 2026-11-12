# Results (living)

**Date:** Thursday, Nov 12, 2026 (America/Los_Angeles)  
**Status:** Three official DetectionEval cells have been ingested from Cap's clean mini_val dumps (perception `7cce4d79d04dd918be755748c3186571b5db2901`, `git_dirty=false`): A1-mini (Pillar FP32), A2-mini (Voxel 0.075 FP32), A4-mini (Pillar FP16). Every other cell is `—`. Nothing in this file is an estimate.

The planned matrix lives in `EXPERIMENT_MATRIX.md`. Harness outputs are in `experiments/runs/A1-mini/`, `experiments/runs/A2-mini/`, and `experiments/runs/A4-mini/`. The earlier dirty-tree Pillar FP32 run in `experiments/runs/pillar_fp32_mini_val/` is **superseded** and is not used in the tables below (see that folder's `SUPERSEDED.md`).

## Split label (read this first)

**nuScenes v1.0-mini, mini_val (2 scenes, 81 samples), NOT comparable to zoo val numbers.**

`mini_val` is `scene-0103` and `scene-0916` only. These numbers must never be placed next to OpenPCDet zoo val scores (the reference table at the bottom) as if they were the same split.

## Provenance

All three dumps: `dump_score_threshold` 0.05; `head_score_threshold_override` original 0.1, set_to 0.05; OpenPCDet `233f849829b6ac19afb8af8837a0246890908755`; inference commit `7cce4d79d04dd918be755748c3186571b5db2901`, `git_dirty=false`; machine MSI / NVIDIA GeForce RTX 2070. Independent DetectionEval was run by this harness on Thursday, Nov 12, 2026 (A1 3:13:54 PM, A2 3:14:03 PM, A4 3:14:14 PM America/Los_Angeles), config `detection_cvpr_2019`, dataroot `/workspace/cmpe249/eval_data/nuscenes`. Our mAP, NDS, five TP errors, and 10-class AP are **bit-identical** to Cap's `eval_mini_val` output for every cell.

**A2-mini checkpoint:** community re-upload checkpoint, SHA256 `147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182`, not verified against official zoo. The official OpenPCDet zoo link in the README (`https://drive.google.com/file/d/1XOHAWm1MPkCKr1gqmc3TWi5AYZgPsgxU/view?usp=sharing`) returned HTTP 404 on Thursday, Nov 12, 2026 (America/Los_Angeles). OpenPCDet's README and the pinned `third_party/OpenPCDet` tree publish no SHA256. The file on this box at `/workspace/cmpe249/checkpoints/cbgs_voxel0075_res3d_centerpoint.pth` hashes to the same community value. Cap records the source as hongbozheng's re-upload on OpenPCDet issue #1704 (Drive id `1foAvIj8x-FQCRCv4_SzCUrBKIi20Pnox`).

**A1 / A4 checkpoint:** official zoo PointPillar weights, SHA256 `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a` (Drive id `1UvGm6mROMyJzeSRu7OD1leU_YWoAZG7v`).

## Detection metrics (official DetectionEval, `detection_cvpr_2019`)

Values are copied **unchanged** from our harness `metrics.json`. Official DetectionEval also prints four-decimal summaries (A1 mAP 0.4371 / NDS 0.4993; A2 mAP 0.5378 / NDS 0.5621; A4 mAP 0.4371 / NDS 0.4993). Other matrix rows stay empty.

| Run | Model | Precision | Split | mAP | NDS | mATE | mASE | mAOE | mAVE | mAAE | Ckpt SHA256 | Commit | Date (PT) | Machine |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1-mini | pillar | fp32 | v1.0-mini / mini_val (2 scenes, 81 samples; NOT comparable to zoo val) | 0.4370646795505662 | 0.4993474645211541 | 0.44449464284778645 | 0.4570046592302573 | 0.5834187591408598 | 0.38462714959045297 | 0.32230354173193343 | 955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a | 7cce4d79d04dd918be755748c3186571b5db2901 (git_dirty=false) | 2026-11-12 15:05:51 | MSI / NVIDIA GeForce RTX 2070 |
| A2-mini (community re-upload checkpoint, SHA256 147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182, not verified against official zoo) | voxel0075 | fp32 | v1.0-mini / mini_val (2 scenes, 81 samples; NOT comparable to zoo val) | 0.5377745851268038 | 0.562124567361704 | 0.4156601031166122 | 0.43766858254340335 | 0.5265113057272407 | 0.3817738589189271 | 0.30601340171079483 | 147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182 | 7cce4d79d04dd918be755748c3186571b5db2901 (git_dirty=false) | 2026-11-12 15:10:05 | MSI / NVIDIA GeForce RTX 2070 |
| A4-mini | pillar | fp16 | v1.0-mini / mini_val (2 scenes, 81 samples; NOT comparable to zoo val) | 0.4371171264659651 | 0.49930772296783343 | 0.44452641056714476 | 0.45702763578614175 | 0.5840982560195597 | 0.3848273591083422 | 0.3220287411703029 | 955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a | 7cce4d79d04dd918be755748c3186571b5db2901 (git_dirty=false) | 2026-11-12 15:07:47 | MSI / NVIDIA GeForce RTX 2070 |
| — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Per-class AP

Same source: our `metrics.json` `per_class_ap`. Grouped vector bar chart: `experiments/runs/per_class_ap_A1_A2_A4_mini_val.pdf` (title states mini_val; not a zoo-val figure). Trailer, construction_vehicle, and barrier are 0.0 on all three models because mini_val has **no ground-truth boxes** of those classes (see `FAILURE_NOTES.md`).

| Run | Split | car | truck | bus | trailer | construction_vehicle | pedestrian | motorcycle | bicycle | traffic_cone | barrier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1-mini | v1.0-mini / mini_val (2 scenes, 81 samples; NOT comparable to zoo val) | 0.8840130417615732 | 0.6907361466827961 | 0.9684989806938185 | 0.0 | 0.0 | 0.874474674310881 | 0.54825832087465 | 0.2683787713173577 | 0.1362868598645847 | 0.0 |
| A2-mini (community re-upload, not verified against official zoo) | v1.0-mini / mini_val (2 scenes, 81 samples; NOT comparable to zoo val) | 0.9022444928683788 | 0.805935633040512 | 0.9901691815272065 | 0.0 | 0.0 | 0.9229518302217692 | 0.7500946197880677 | 0.4970658203672725 | 0.5092842734548304 | 0.0 |
| A4-mini | v1.0-mini / mini_val (2 scenes, 81 samples; NOT comparable to zoo val) | 0.8841825639673494 | 0.6911012486826589 | 0.9684789459061417 | 0.0 | 0.0 | 0.8744540824527814 | 0.5479785439085489 | 0.2683608313974022 | 0.13661504834476917 | 0.0 |
| — | — | — | — | — | — | — | — | — | — | — | — |

## Latency and resources

See `LOGGING_SCHEMA.md` (v1, agreed with Horse, pending freeze). No Horse ROS sidecar log has been ingested, so there is no verified latency for an accuracy-vs-latency figure. The plot at `experiments/runs/accuracy_vs_latency_PLACEHOLDER.pdf` is a **PLACEHOLDER: no real data** figure. Cap's `bench_mini.py` timings are detector-internal and are not copied here. GPU mem is peak minus idle baseline. On the MSI, CPU and host RAM describe the WSL VM, not Windows.

| Run | Model | Precision | Machine | e2e mean | e2e p50 | e2e p95 | infer mean | infer p50 | infer p95 | CPU proc % | CPU sys % | GPU util % | GPU mem peak−base (MiB) | RAM proc peak (MiB) | RAM sys used peak (MiB) | dropped frames | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Published OpenPCDet zoo (reference only, official val, not our results)

| Config | mAP | NDS | Source |
|---|---:|---:|---|
| CenterPoint-PointPillar `cbgs_dyn_pp_centerpoint.yaml` | 50.03 | 60.70 | OpenPCDet README |
| CenterPoint voxel 0.1 `cbgs_voxel01_res3d_centerpoint.yaml` | 56.03 | 64.54 | OpenPCDet README |
| CenterPoint voxel 0.075 `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 | 66.48 | OpenPCDet README |
