# Draft accuracy-vs-latency table (Nov 18, 2026)

**Status:** draft for the Nov 18 handoff / Nov 19 talk. Not a Canvas submission.
**Timezone:** America/Los_Angeles.
**Numbers:** every accuracy figure is from `experiments/runs/A{1,2,4}-mini/metrics.json` (official DetectionEval). Every latency and resource figure is recomputed by `experiments/profiler_stats.py` from Horse's raw JSONL frames and resource records under `/workspace/cmpe249/ros2_ws/logs/`. Nothing here is estimated.

## Headline (clean ROS runs at feat/ros2 `6e3de9a`)

*Draft accuracy-vs-latency table for the Nov 18 handoff. Split is nuScenes v1.0-mini mini_val (2 scenes, 81 samples); not comparable to official val or OpenPCDet zoo numbers. Headline mAP is official 10-class DetectionEval (detection_cvpr_2019). 7-class mAP is supplementary (mean of the seven classes with mini_val GT; excludes trailer, construction_vehicle, and barrier). Accuracy is from offline dumps at perception 7cce4d7 (git_dirty=false). Latency and resources are from clean ROS runs at feat/ros2 6e3de9a (git_dirty=false), perception 99df2c7, MSI / RTX 2070 under WSL. Pillar FP16 has no ROS run yet.*

| Model | Precision | 10-class mAP | NDS | 7-class mAP (suppl.) | e2e mean (ms) | e2e p50 (ms) | e2e p95 (ms) | infer mean (ms) | infer p50 (ms) | infer p95 (ms) | det. Hz | pub. Hz | CPU proc % | CPU sys % | GPU util % | GPU mem peak−base (MiB) | RAM proc peak (MiB) | RAM sys used peak (MiB) | dropped | n (ex. warmup) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pillar FP32 | FP32 | 0.4371 | 0.4993 | 0.6244 | 203.59 | 188.81 | 327.44 | 112.89 | 104.27 | 221.15 | 1.994 | 1.881 | 41.96 | 13.14 | 18.77 | 1153 | 1626 | 1936 | 31 | 297 |
| Voxel0075 FP32 | FP32 | 0.5378 | 0.5621 | 0.7682 | 250.52 | 240.55 | 349.13 | 168.44 | 170.56 | 197.50 | 1.967 | 1.894 | 52.67 | 13.81 | 21.48 | 701 | 1942 | 2224 | 38 | 220 |
| Pillar FP16 | FP16 | 0.4371 | 0.4993 | 0.6245 | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) | pending (no ROS run) |


### Footnotes

1. **Split.** nuScenes `v1.0-mini` / `mini_val` is 2 scenes (`scene-0103`, `scene-0916`), 81 samples. These scores are not comparable to official val or to the published OpenPCDet zoo table.
2. **Voxel0075 weights.** Community re-upload, SHA256 `147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182`, not verified against the official zoo file. The official OpenPCDet Drive link (`1XOHAWm1MPkCKr1gqmc3TWi5AYZgPsgxU`) returned HTTP 404. See `/workspace/cmpe249/perception/CHECKPOINTS.md`.
3. **Pillar weights.** Official zoo PointPillar, SHA256 `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a`.
4. **Two commits.** Accuracy comes from offline prediction dumps at perception `7cce4d79d04dd918be755748c3186571b5db2901` (`git_dirty=false`). Latency comes from ROS runs at feat/ros2 `6e3de9acdcc05bcbdab07cb1c6bf72a817c8dd88` (`git_dirty=false`) with perception `99df2c7099a9ad26f1a428b4df2b669d598ecec2` (clean, imported in place read-only). Those are different perception commits; both are named here on purpose.
5. **ROS run caveats (both clean runs).** Each started on a freshly booted WSL VM with a cold page cache (detector load ~150 s pillar, ~137 s voxel; publisher was already looping, first detected `input_seq` is ~235). Publisher mean `stack_ms` was 175.1 ms (pillar) and 191.4 ms (voxel), so publishing ran below the 2 Hz keyframe target (see pub. Hz). Each run was stopped by hand, so frame counts differ. Shutdown tracebacks in the launch logs come from Ctrl-C / RViz teardown, not from inference.
6. **WSL resources.** On the MSI, CPU and host RAM describe the WSL VM, not Windows. `gpu_mem_mib` is device-wide, so the table shows peak minus the recorded idle baseline (both clean runs: baseline 515 MiB).
7. **10-class vs 7-class.** Official mAP averages all 10 classes, including three with 0 GT in mini_val (their AP is 0, which caps mini mAP at 0.7). The 7-class figure is supplementary only and is the unweighted mean of car, truck, bus, pedestrian, motorcycle, bicycle, and traffic_cone APs.
8. **Displayed precision.** mAP / NDS / 7-class mAP are shown to four decimals (DetectionEval's usual print). Exact values are in `metrics.json` and `profiler_stats.json`. Latency is shown to two decimals; rates to three.
9. **Rates.** `det. Hz` is `(n_frames_total - 1) / (t_publish_last - t_publish_first)` on the steady clock, including warmup frames. `pub. Hz` is the publisher convention `(n_published - 1) / elapsed_s` from the launch-log Publisher summary, recomputed from the logged n and elapsed_s (not copied from the pre-rounded achieved_hz token).
10. **Score threshold mismatch, recorded not adjusted.** Offline dumps used `dump_score_threshold` 0.05; ROS runs used launch default 0.1. Accuracy and latency are still paired in this draft table, with that difference disclosed. No number was adjusted to hide it.

## Appendix: preliminary Pillar FP32 run (dirty tree, not headline)

*APPENDIX ONLY. Preliminary Pillar FP32 ROS run at feat/ros2 a8b279d, git_dirty=true. Same accuracy cell (A1-mini) as the headline Pillar FP32 row. Not a headline result; included so the dirty-tree run is not silently dropped. Recorded Thursday, Nov 12, 2026, 3:14–3:17 PM America/Los_Angeles.*

| Model | Precision | 10-class mAP | NDS | 7-class mAP (suppl.) | e2e mean (ms) | e2e p50 (ms) | e2e p95 (ms) | infer mean (ms) | infer p50 (ms) | infer p95 (ms) | det. Hz | pub. Hz | CPU proc % | CPU sys % | GPU util % | GPU mem peak−base (MiB) | RAM proc peak (MiB) | RAM sys used peak (MiB) | dropped | n (ex. warmup) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pillar FP32 (PRELIM, dirty tree a8b279d) | FP32 | 0.4371 | 0.4993 | 0.6244 | 198.82 | 187.53 | 319.37 | 115.39 | 108.96 | 178.43 | 1.915 | 1.994 | 39.98 | 13.30 | 19.66 | 1648 | 1639 | 1949 | 13 | 268 |


Prelim provenance: ros2_ws `a8b279dcf37ef2df75b0abe9e7b13adc95b26ba0`, `git_dirty=true` (uncommitted change was the notes launch arg, later committed as 6e3de9a). Perception `99df2c7` (clean). Validator PASS. GPU baseline 498 MiB, peak 2146 MiB. This row stays here, not above.

## Exact recomputed values (unrounded)

Official 10-class DetectionEval (from `metrics.json`):

- **A1-mini:** mAP `0.4370646795505662`, NDS `0.4993474645211541`, 7-class mAP `0.6243781136436659`
- **A2-mini:** mAP `0.5377745851268038`, NDS `0.562124567361704`, 7-class mAP `0.7682494073240054`
- **A4-mini:** mAP `0.4371171264659651`, NDS `0.49930772296783343`, 7-class mAP `0.6244530378085217`

ROS latency/resource (recomputed from JSONL; matches each run's summary block):

- **msi_pillar_fp32_20261117T2027** (validator PASS, summary mismatches 0): n=297 used / 10 warmup / 307 total; inference mean/p50/p95 = 112.88522361986566 / 104.2718276977539 / 221.14872436523436; e2e mean/p50/p95 = 203.58931701351898 / 188.80743408203125 / 327.44010009765617; det. Hz (all frames, n−1 over publish span) = 1.9935691290935935; pub. Hz (recomputed) = 1.8814116528696478 (n=571, elapsed_s=302.964); dropped=31 (input_seq audit=31); GPU peak=1668.0 baseline=515.0 delta=1153.0; CPU proc/sys mean = 41.96109993293092 / 13.14225352112676.
- **msi_voxel0075_fp32_20261117T2030** (validator PASS, summary mismatches 0): n=220 used / 10 warmup / 230 total; inference mean/p50/p95 = 168.44032849398528 / 170.5637664794922 / 197.5035858154297; e2e mean/p50/p95 = 250.51780700683594 / 240.5488052368164 / 349.1277084350584; det. Hz (all frames, n−1 over publish span) = 1.9665152819303895; pub. Hz (recomputed) = 1.8944672517042673 (n=504, elapsed_s=265.51); dropped=38 (input_seq audit=38); GPU peak=1216.0 baseline=515.0 delta=701.0; CPU proc/sys mean = 52.671505376344086 / 13.813799283154122.
- **msi_pillar_fp32_prelim** (validator PASS, summary mismatches 0): n=268 used / 10 warmup / 278 total; inference mean/p50/p95 = 115.38860480465107 / 108.95762634277344 / 178.42762908935435; e2e mean/p50/p95 = 198.82344106417983 / 187.52670288085938 / 319.3743392944336; det. Hz (all frames, n−1 over publish span) = 1.9149309994146624; pub. Hz (recomputed) = 1.9936025230930967 (n=312, elapsed_s=155.999); dropped=13 (input_seq audit=13); GPU peak=2146.0 baseline=498.0 delta=1648.0; CPU proc/sys mean = 39.97798696596669 / 13.297755249818973.
