# Draft accuracy-vs-latency table (Nov 18, 2026; revised Nov 18)

**Status:** draft for the Nov 18 handoff / Nov 19 talk. Not a Canvas submission.
**Timezone:** America/Los_Angeles.
**Numbers:** every accuracy figure is from `experiments/runs/A{1,2,4}-mini/metrics.json` (official DetectionEval). Every in-ROS latency and resource figure is recomputed by `experiments/profiler_stats.py` from Horse's raw JSONL under `/workspace/cmpe249/ros2_ws/logs/`. Every offline bench figure is recomputed from Cap's `*_preload_per_frame.jsonl` under `/workspace/cmpe249/perception/results/`. In-ROS and offline numbers are never placed in the same column or row. Nothing here is estimated.

## Accuracy and in-ROS latency (MSI, RTX 2070, WSL)

*Accuracy paired with in-ROS latency (MSI, RTX 2070, WSL). Split is nuScenes v1.0-mini mini_val (2 scenes, 81 samples); not comparable to official val or OpenPCDet zoo numbers. Headline mAP is official 10-class DetectionEval (detection_cvpr_2019). 7-class mAP is supplementary. Accuracy is from offline dumps at perception 7cce4d7 (git_dirty=false). Latency and resources are from clean in-ROS runs at feat/ros2 6e3de9a (git_dirty=false), perception 99df2c7. These in-ROS numbers are not Cap's offline detector bench; that bench is in a separate table below. Pillar FP16 has no in-ROS run yet.*

| Model | Precision | 10-class mAP | NDS | 7-class mAP (suppl.) | in-ROS e2e mean (ms) | in-ROS e2e p50 (ms) | in-ROS e2e p95 (ms) | in-ROS infer mean (ms) | in-ROS infer p50 (ms) | in-ROS infer p95 (ms) | in-ROS det. Hz | in-ROS pub. Hz | in-ROS CPU proc % | in-ROS CPU sys % | in-ROS GPU util % | in-ROS GPU mem peak−base (MiB) | in-ROS RAM proc peak (MiB) | in-ROS RAM sys used peak (MiB) | in-ROS dropped | in-ROS n (ex. warmup) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pillar FP32 | FP32 | 0.4371 | 0.4993 | 0.6244 | 203.59 | 188.81 | 327.44 | 112.89 | 104.27 | 221.15 | 1.994 | 1.881 | 41.96 | 13.14 | 18.77 | 1153 | 1626 | 1936 | 31 | 297 |
| Voxel0075 FP32 | FP32 | 0.5378 | 0.5621 | 0.7682 | 250.52 | 240.55 | 349.13 | 168.44 | 170.56 | 197.50 | 1.967 | 1.894 | 52.67 | 13.81 | 21.48 | 701 | 1942 | 2224 | 38 | 220 |
| Pillar FP16 | FP16 | 0.4371 | 0.4993 | 0.6245 | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) | pending (no in-ROS run) |


### In-ROS footnotes

1. **Split.** nuScenes `v1.0-mini` / `mini_val` is 2 scenes (`scene-0103`, `scene-0916`), 81 samples. These scores are not comparable to official val or to the published OpenPCDet zoo table.
2. **Voxel0075 weights.** Community re-upload, SHA256 `147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182`, not verified against the official zoo file. The official OpenPCDet Drive link (`1XOHAWm1MPkCKr1gqmc3TWi5AYZgPsgxU`) returned HTTP 404. See `/workspace/cmpe249/perception/CHECKPOINTS.md`.
3. **Pillar weights.** Official zoo PointPillar, SHA256 `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a`.
4. **Two commits.** Accuracy comes from offline prediction dumps at perception `7cce4d79d04dd918be755748c3186571b5db2901` (`git_dirty=false`). In-ROS latency comes from ROS runs at feat/ros2 `6e3de9acdcc05bcbdab07cb1c6bf72a817c8dd88` (`git_dirty=false`) with perception `99df2c7099a9ad26f1a428b4df2b669d598ecec2` (clean, imported in place read-only). Those are different perception commits; both are named here on purpose.
5. **In-ROS timer definitions** (from `centerpoint_ros/detector_node.py`, `_on_cloud`). `inference_ms` wraps only `self._predictor.predict(points)`, from `t_inf_start` to `t_inf_end` on the steady clock. `e2e_ms` runs from the receive callback (`t_receive` at the start of `_on_cloud`) to publish (`t_publish` after `Detection3DArray`, velocity, and markers are published), so it includes PointCloud2 unpacking (`self._unpack` / `unpack_for_predictor`), postprocessing (score filter plus building `Detection3DArray` and markers), and the publish calls. These are not the same timers as the offline bench.
6. **Shared machine, unverified.** During the in-ROS runs the publisher, metrics logger, and RViz shared the MSI, and RViz shared the GPU. That is a plausible but unverified cause of the higher in-ROS numbers relative to the offline detector bench. It is not treated as a measured explanation.
7. **ROS run caveats (both clean runs).** Each started on a freshly booted WSL VM with a cold page cache (detector load ~150 s pillar, ~137 s voxel; publisher was already looping, first detected `input_seq` is ~235). Publisher mean `stack_ms` was 175.1 ms (pillar) and 191.4 ms (voxel), so publishing ran below the 2 Hz keyframe target (see in-ROS pub. Hz). Each run was stopped by hand, so frame counts differ. Shutdown tracebacks in the launch logs come from Ctrl-C / RViz teardown, not from inference.
8. **WSL resources.** On the MSI, CPU and host RAM describe the WSL VM, not Windows. `gpu_mem_mib` is device-wide, so the table shows peak minus the recorded idle baseline (both clean runs: baseline 515 MiB).
9. **10-class vs 7-class.** Official mAP averages all 10 classes, including three with 0 GT in mini_val (their AP is 0, which caps mini mAP at 0.7). The 7-class figure is supplementary only and is the unweighted mean of car, truck, bus, pedestrian, motorcycle, bicycle, and traffic_cone APs.
10. **Displayed precision.** mAP / NDS / 7-class mAP are shown to four decimals (DetectionEval's usual print). Exact values are in `metrics.json`, `profiler_stats.json`, and the offline-bench stats files. Latency is shown to two decimals; rates to three.
11. **Rates.** `in-ROS det. Hz` is `(n_frames_total - 1) / (t_publish_last - t_publish_first)` on the steady clock, including warmup frames. `in-ROS pub. Hz` is the publisher convention `(n_published - 1) / elapsed_s` from the launch-log Publisher summary, recomputed from the logged n and elapsed_s (not copied from the pre-rounded achieved_hz token).
12. **Score threshold mismatch, recorded not adjusted.** Offline dumps used `dump_score_threshold` 0.05; in-ROS runs used launch default 0.1. Accuracy and in-ROS latency are still paired in this table, with that difference disclosed. No number was adjusted to hide it.

## Offline detector bench (not in ROS)

*Offline detector bench (not in ROS), same clean mini_val dumps as A1/A2/A4. Source: Cap's --preload benches in perception/results (points in RAM, model calls back to back). Warmup is 10 untimed forwards on the first sample (and 10 more after the preload pass); those timings are not in the JSONL. n=81 timed mini_val samples. total_ms is prep+forward+post and excludes disk load; this is the field Cap quoted as about 72 ms (Pillar) and 148 ms (Voxel). total_with_load_ms is offline-only (load I/O + model) and is not ROS e2e. Perception 7cce4d7, git_dirty=false, MSI / RTX 2070. Pillar FP16 is included here because this offline bench is real and clean; it still has no in-ROS row above.*

| Model | Precision | Split | n (ex. warmup) | offline total_ms mean | offline total_ms p50 | offline total_ms p95 | offline forward_ms mean | offline forward_ms p50 | offline forward_ms p95 | offline prep_ms mean | offline post_ms mean | offline total_with_load_ms mean (I/O+model; not ROS e2e) | Commit | dirty | Machine |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pillar FP32 | FP32 | v1.0-mini / mini_val | 81 | 72.43 | 72.54 | 76.68 | 59.00 | 58.66 | 61.93 | 13.19 | 0.24 | 144.51 | 7cce4d79 | false | MSI / NVIDIA GeForce RTX 2070 |
| Voxel0075 FP32 | FP32 | v1.0-mini / mini_val | 81 | 148.05 | 148.33 | 163.27 | 106.60 | 106.57 | 117.94 | 41.20 | 0.25 | 201.65 | 7cce4d79 | false | MSI / NVIDIA GeForce RTX 2070 |
| Pillar FP16 | FP16 | v1.0-mini / mini_val | 81 | 82.01 | 77.48 | 111.49 | 66.29 | 62.82 | 90.10 | 15.37 | 0.35 | 165.46 | 7cce4d79 | false | MSI / NVIDIA GeForce RTX 2070 |


### Offline bench footnotes

1. **Timers** (from `perception/scripts/bench_mini.py`). `load_ms`: keyframe + (MAX_SWEEPS−1) padded sweeps read and aggregated (disk + numpy); with `--preload` this is measured during preload, not between model calls. `prep_ms`: `DatasetTemplate.prepare_data` + collate + host-to-device copy. `forward_ms`: `det._forward(batch)` (same code path as `predict()`), with `torch.cuda.synchronize()` before and after. `post_ms`: pred dict to numpy (device-to-host). `total_ms`: prep + forward + post (model latency; excludes disk load). `total_with_load_ms`: load + total (offline-only I/O + model; not ROS e2e).
2. **What Cap quoted.** The “about 72 ms Pillar / 148 ms Voxel” figures are the preload `total_ms` means. Recomputed from the per-frame JSONL they are 72.43441906182763 ms (Pillar FP32) and 148.0491423209273 ms (Voxel0075 FP32), which match Cap's timing JSON and the results README values 72.4 / 148.0. They are not in-ROS inference or e2e.
3. **Provenance.** All three benches: `--preload --warmup 10`, dataroot `/home/quoc/data/nuscenes`, eval_set `mini_val`, batch 1, nsweeps 10, perception `7cce4d79d04dd918be755748c3186571b5db2901`, `git_dirty=false`, machine MSI / NVIDIA GeForce RTX 2070, Thursday, Nov 12, 2026 (America/Los_Angeles). Commands are in each `timing_*_preload.json`.

## Appendix: preliminary in-ROS Pillar FP32 run (dirty tree, not headline)

*APPENDIX ONLY. Preliminary in-ROS Pillar FP32 run at feat/ros2 a8b279d, git_dirty=true. Same accuracy cell (A1-mini) as the headline Pillar FP32 row. Not a headline result; included so the dirty-tree run is not silently dropped. Recorded Thursday, Nov 12, 2026, 3:14–3:17 PM America/Los_Angeles.*

| Model | Precision | 10-class mAP | NDS | 7-class mAP (suppl.) | in-ROS e2e mean (ms) | in-ROS e2e p50 (ms) | in-ROS e2e p95 (ms) | in-ROS infer mean (ms) | in-ROS infer p50 (ms) | in-ROS infer p95 (ms) | in-ROS det. Hz | in-ROS pub. Hz | in-ROS CPU proc % | in-ROS CPU sys % | in-ROS GPU util % | in-ROS GPU mem peak−base (MiB) | in-ROS RAM proc peak (MiB) | in-ROS RAM sys used peak (MiB) | in-ROS dropped | in-ROS n (ex. warmup) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pillar FP32 (PRELIM, dirty tree a8b279d) | FP32 | 0.4371 | 0.4993 | 0.6244 | 198.82 | 187.53 | 319.37 | 115.39 | 108.96 | 178.43 | 1.915 | 1.994 | 39.98 | 13.30 | 19.66 | 1648 | 1639 | 1949 | 13 | 268 |


Prelim provenance: ros2_ws `a8b279dcf37ef2df75b0abe9e7b13adc95b26ba0`, `git_dirty=true` (uncommitted change was the notes launch arg, later committed as 6e3de9a). Perception `99df2c7` (clean). Validator PASS. GPU baseline 498 MiB, peak 2146 MiB. This row stays here, not above. These are still in-ROS numbers, not the offline bench.

## Exact recomputed values (unrounded)

Official 10-class DetectionEval (from `metrics.json`):

- **A1-mini:** mAP `0.4370646795505662`, NDS `0.4993474645211541`, 7-class mAP `0.6243781136436659`
- **A2-mini:** mAP `0.5377745851268038`, NDS `0.562124567361704`, 7-class mAP `0.7682494073240054`
- **A4-mini:** mAP `0.4371171264659651`, NDS `0.49930772296783343`, 7-class mAP `0.6244530378085217`

In-ROS latency/resource (recomputed from JSONL; matches each run's summary block):

- **msi_pillar_fp32_20261117T2027** (validator PASS, summary mismatches 0): n=297 used / 10 warmup / 307 total; in-ROS inference mean/p50/p95 = 112.88522361986566 / 104.2718276977539 / 221.14872436523436; in-ROS e2e mean/p50/p95 = 203.58931701351898 / 188.80743408203125 / 327.44010009765617; det. Hz (all frames, n−1 over publish span) = 1.9935691290935935; pub. Hz (recomputed) = 1.8814116528696478 (n=571, elapsed_s=302.964); dropped=31 (input_seq audit=31); GPU peak=1668.0 baseline=515.0 delta=1153.0; CPU proc/sys mean = 41.96109993293092 / 13.14225352112676.
- **msi_voxel0075_fp32_20261117T2030** (validator PASS, summary mismatches 0): n=220 used / 10 warmup / 230 total; in-ROS inference mean/p50/p95 = 168.44032849398528 / 170.5637664794922 / 197.5035858154297; in-ROS e2e mean/p50/p95 = 250.51780700683594 / 240.5488052368164 / 349.1277084350584; det. Hz (all frames, n−1 over publish span) = 1.9665152819303895; pub. Hz (recomputed) = 1.8944672517042673 (n=504, elapsed_s=265.51); dropped=38 (input_seq audit=38); GPU peak=1216.0 baseline=515.0 delta=701.0; CPU proc/sys mean = 52.671505376344086 / 13.813799283154122.
- **msi_pillar_fp32_prelim** (validator PASS, summary mismatches 0): n=268 used / 10 warmup / 278 total; in-ROS inference mean/p50/p95 = 115.38860480465107 / 108.95762634277344 / 178.42762908935435; in-ROS e2e mean/p50/p95 = 198.82344106417983 / 187.52670288085938 / 319.3743392944336; det. Hz (all frames, n−1 over publish span) = 1.9149309994146624; pub. Hz (recomputed) = 1.9936025230930967 (n=312, elapsed_s=155.999); dropped=13 (input_seq audit=13); GPU peak=2146.0 baseline=498.0 delta=1648.0; CPU proc/sys mean = 39.97798696596669 / 13.297755249818973.

Offline detector bench (recomputed from `*_preload_per_frame.jsonl`; matches each timing JSON):

- **A1-mini Pillar FP32** (preload=True, warmup_forwards_on_first_sample=10, n=81, identity_mismatches=0, summary mismatches 0, commit 7cce4d79d04dd918be755748c3186571b5db2901, git_dirty=False): total_ms mean/p50/p95 = 72.43441906182763 / 72.53661899994768 / 76.68175199978577; forward_ms mean/p50/p95 = 59.00282677762727 / 58.6595139993733 / 61.92505799845094; prep_ms mean = 13.187283555722658; post_ms mean = 0.24430872847769483; load_ms mean = 72.07305871587003; total_with_load_ms mean/p50/p95 = 144.50747777769766 / 144.6521390007547 / 180.7999769989692 (offline-only; not ROS e2e).
- **A2-mini Voxel0075 FP32** (preload=True, warmup_forwards_on_first_sample=10, n=81, identity_mismatches=0, summary mismatches 0, commit 7cce4d79d04dd918be755748c3186571b5db2901, git_dirty=False): total_ms mean/p50/p95 = 148.0491423209273 / 148.33452699895133 / 163.2654149998416; forward_ms mean/p50/p95 = 106.60156682736411 / 106.56849900078669 / 117.93528999987757; prep_ms mean = 41.202414481328255; post_ms mean = 0.24516101223492082; load_ms mean = 53.601952395071336; total_with_load_ms mean/p50/p95 = 201.65109471599862 / 202.7058900002885 / 233.17976199905388 (offline-only; not ROS e2e).
- **A4-mini Pillar FP16** (preload=True, warmup_forwards_on_first_sample=10, n=81, identity_mismatches=0, summary mismatches 0, commit 7cce4d79d04dd918be755748c3186571b5db2901, git_dirty=False): total_ms mean/p50/p95 = 82.00649232092047 / 77.47605599979579 / 111.48927899921546; forward_ms mean/p50/p95 = 66.29007390121707 / 62.824904000081006 / 90.096893000009; prep_ms mean = 15.366181678944956; post_ms mean = 0.35023674075843847; load_ms mean = 83.45304109885255; total_with_load_ms mean/p50/p95 = 165.459533419773 / 164.82877700036624 / 203.4177319983428 (offline-only; not ROS e2e).
