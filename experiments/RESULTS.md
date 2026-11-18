# Results (living)

**Date:** Tuesday, Nov 17, 2026 (America/Los_Angeles)  
**Status:** Accuracy for A1-mini, A2-mini, and A4-mini is unchanged from the official DetectionEval ingest of Cap's clean mini_val dumps (perception `7cce4d79d04dd918be755748c3186571b5db2901`, `git_dirty=false`). Latency and resource numbers for Pillar FP32 and Voxel0075 FP32 are now filled from Horse's clean ROS runs at feat/ros2 `6e3de9acdcc05bcbdab07cb1c6bf72a817c8dd88` (`git_dirty=false`), perception `99df2c7099a9ad26f1a428b4df2b669d598ecec2`. Pillar FP16 ROS latency is pending. A preliminary dirty-tree Pillar run (`a8b279d`, `git_dirty=true`) is appendix-only and is not in the headline table. Nothing in this file is an estimate.

The planned matrix lives in `EXPERIMENT_MATRIX.md`. The Nov 18 draft accuracy-vs-latency table is `experiments/results/draft_table_nov18.md` (and `.tex`). The real vector figure is `experiments/runs/accuracy_vs_latency_mini_val.pdf`; the old `experiments/runs/accuracy_vs_latency_PLACEHOLDER.pdf` is kept under that name and is not a result. Harness outputs are in `experiments/runs/A1-mini/`, `A2-mini/`, `A4-mini/`, plus the ROS ingest folders `S1-msi_pillar_fp32_20261117T2027/`, `S3-msi_voxel0075_fp32_20261117T2030/`, and `PRELIM-msi_pillar_fp32_prelim/`. The earlier dirty-tree Pillar FP32 *accuracy* run in `experiments/runs/pillar_fp32_mini_val/` is **superseded** and is not used in the tables below (see that folder's `SUPERSEDED.md`).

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


## Supplementary 7-class mAP (mini_val only, not headline)

mini_val has **zero** ground-truth boxes of trailer, construction_vehicle, and barrier, so those three official APs are 0 and cap 10-class mAP at 0.7. The 7-class figure is the unweighted mean of the remaining per-class APs (car, truck, bus, pedestrian, motorcycle, bicycle, traffic_cone), computed from the `per_class_ap` block in each run's `metrics.json`. Official 10-class mAP remains the headline metric. This supplementary number is waiting on Kai's call; it is disclosed here, not substituted for official mAP.

| Run | 10-class mAP (headline) | 7-class mAP (supplementary) | Exact 7-class |
|---|---:|---:|---|
| A1-mini | 0.4371 | 0.6244 | 0.6243781136436659 |
| A2-mini (community re-upload, not verified against official zoo) | 0.5378 | 0.7682 | 0.7682494073240054 |
| A4-mini | 0.4371 | 0.6245 | 0.6244530378085217 |

## Latency and resources

See `LOGGING_SCHEMA.md` (v1 FROZEN Nov 12, 2026). Every latency and resource number below was **recomputed** by `experiments/profiler_stats.py` from Horse's raw JSONL frame and resource records (no separate sidecar; `record_type: resource` lines live in the `.jsonl`). The recomputed summaries match each run's own summary block (0 mismatches). v1 validator (bundled JSON, JSONL, and token-map join) is **PASS** for all three runs. GPU mem is peak minus the recorded idle baseline (device-wide on WSL). On the MSI, CPU and host RAM describe the WSL VM, not Windows. Cap's `bench_mini.py` timings are detector-internal and are not copied here.

Headline rows are the clean runs at feat/ros2 `6e3de9a` (`git_dirty=false`), perception `99df2c7`, recorded Tuesday, Nov 17, 2026 (America/Los_Angeles): voxel `msi_voxel0075_fp32_20261117T2030` started 8:22:53 PM PT (the "2030" in the run_id is only a label), pillar `msi_pillar_fp32_20261117T2027` started 8:28:28 PM PT. Both were keyframes at 2 Hz, nsweeps 10, score threshold 0.1, fp32/cuda, stopped by hand. Publisher stacking averaged 175.1 ms (pillar) and 191.4 ms (voxel), so publishing ran below 2 Hz. Each started cold on a freshly booted WSL VM.

Accuracy in the companion draft table comes from offline dumps at perception `7cce4d7`; latency comes from these ROS runs at perception `99df2c7`. Those are different perception commits; both are named. Offline dumps used score threshold 0.05; the ROS runs used 0.1. The pairing is disclosed, not adjusted.

The draft table (including the supplementary 7-class mAP, rate columns, footnotes, and the prelim appendix) is `experiments/results/draft_table_nov18.md` and `experiments/results/draft_table_nov18.tex`. The real two-point vector figure (10-class mAP vs e2e p50, whiskers to p95) is `experiments/runs/accuracy_vs_latency_mini_val.pdf`. The old placeholder file remains at `experiments/runs/accuracy_vs_latency_PLACEHOLDER.pdf` and is still watermarked `PLACEHOLDER: no real data`.

| Run | Model | Precision | Machine | e2e mean | e2e p50 | e2e p95 | infer mean | infer p50 | infer p95 | CPU proc % | CPU sys % | GPU util % | GPU mem peak−base (MiB) | RAM proc peak (MiB) | RAM sys used peak (MiB) | dropped frames | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 (`msi_pillar_fp32_20261117T2027`, feat/ros2 6e3de9a, dirty=false) | pillar | fp32 | MSI / NVIDIA GeForce RTX 2070 (WSL VM) | 203.59 | 188.81 | 327.44 | 112.89 | 104.27 | 221.15 | 41.96 | 13.14 | 18.77 | 1153 | 1626 | 1936 | 31 | 297 |
| S3 (`msi_voxel0075_fp32_20261117T2030`, feat/ros2 6e3de9a, dirty=false) | voxel0075 | fp32 | MSI / NVIDIA GeForce RTX 2070 (WSL VM) | 250.52 | 240.55 | 349.13 | 168.44 | 170.56 | 197.50 | 52.67 | 13.81 | 21.48 | 701 | 1942 | 2224 | 38 | 220 |
| A4-mini / S2 | pillar | fp16 | — | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) |

Rates, recorded for the same clean runs (not estimated): pillar detection 1.994 Hz, publish 1.881 Hz; voxel0075 detection 1.967 Hz, publish 1.894 Hz. Detection Hz is `(n_frames_total − 1) / (t_publish_last − t_publish_first)` including warmup. Publish Hz is `(n_published − 1) / elapsed_s` from the launch-log Publisher summary, recomputed from the logged n and elapsed_s.

**Voxel GPU mem vs Pillar.** Voxel0075's device-wide peak (1216 MiB, 701 above the 515 MiB baseline) is lower than Pillar's (1668 MiB, 1153 above the same 515 MiB baseline). This is a stable plateau, not a short-run or warmup artifact: 1299 of 1491 overlapping pillar samples and 1007 of 1116 overlapping voxel samples sit at the exact peak, after the first ~10–17 s of the measured window. Both runs started on a freshly booted WSL VM at the same 515 MiB baseline. Voxel uses *more* host RAM (process peak 1942 vs 1626 MiB). The table reports peak minus baseline, as required for device-wide WSL measurements.

**Pillar inference p95.** Pillar inference p95 (221.15 ms) is about 2× the mean (112.89 ms) and p50 (104.27 ms). This is not leftover warmup: warmup frames are excluded, the first warmup inference is 14098 ms (init), and later warmup frames are already ~82–114 ms. Of 297 measured frames, 268 fall in 70–140 ms and 26 form a separate slow cluster at 180–300 ms, spread through the run (gaps of 5–29 s, median ~8 s, not a fixed period). The spikes are not explained by `n_points`, `n_detections`, or `input_seq` gaps (the two frames after a drop are *faster* than average). Voxel's inference tail is much tighter (mean 168.44, p50 170.56, p95 197.50).

### Appendix: preliminary Pillar FP32 ROS run (not headline)

`msi_pillar_fp32_prelim`, feat/ros2 `a8b279d`, `git_dirty=true`, Thursday, Nov 12, 2026, 3:14–3:17 PM America/Los_Angeles. Validator PASS. 268 frames used, 10 warmup excluded. e2e 198.82 / 187.53 / 319.37 ms (mean / p50 / p95); inference 115.39 / 108.96 / 178.43 ms; dropped 13; GPU peak 2146 MiB, baseline 498 MiB, delta 1648 MiB; CPU 39.98% process / 13.30% system; publish 1.994 Hz. Kept out of the headline table; full row is in the draft table appendix.


## Published OpenPCDet zoo (reference only, official val, not our results)

| Config | mAP | NDS | Source |
|---|---:|---:|---|
| CenterPoint-PointPillar `cbgs_dyn_pp_centerpoint.yaml` | 50.03 | 60.70 | OpenPCDet README |
| CenterPoint voxel 0.1 `cbgs_voxel01_res3d_centerpoint.yaml` | 56.03 | 64.54 | OpenPCDet README |
| CenterPoint voxel 0.075 `cbgs_voxel0075_res3d_centerpoint.yaml` | 59.22 | 66.48 | OpenPCDet README |
