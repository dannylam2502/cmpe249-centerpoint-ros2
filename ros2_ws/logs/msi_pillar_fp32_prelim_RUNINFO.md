# msi_pillar_fp32_prelim — run info (PRELIMINARY)

**Status: preliminary.** Recorded from uncommitted code (`git_dirty: true`). Use for draft tables only; the paper number should come from a clean rerun at `feat/ros2` 6e3de9a or later.

- Machine: MSI GP65 (`msi-gp65`), RTX 2070 8 GB, i7-10750H, WSL2 Ubuntu 22.04, ROS 2 Humble. `resource_scope: wsl_vm` (CPU/RAM figures describe the WSL VM, not Windows).
- When: started 2026-11-12T23:14:24.500Z, finished 2026-11-12T23:17:00.545Z (Nov 12, 3:14–3:17 PM PT).
- ros2_ws git_commit: `a8b279dcf37ef2df75b0abe9e7b13adc95b26ba0`, **git_dirty: true**. The uncommitted change was the `notes` launch arg + perception-SHA note in `tools/run_pillar_fp32.sh` (committed next as 6e3de9a). The detector, publisher and logger code paths match a8b279d/6e3de9a.
- Perception (Cap): `perception_git=99df2c7099a9ad26f1a428b4df2b669d598ecec2 (clean, imported in place read-only)`.
- Launcher: `tools/run_pillar_fp32.sh` (defaults, `RUN_ID=msi_pillar_fp32_prelim`), started via `setsid` with output to `logs/launch_pillar_fp32.log`; stopped by closing RViz then SIGINT to the launch group after ~156 s.

## Launch args (`ros2 launch cmpe249_bringup centerpoint.launch.py`)

| arg | value |
|---|---|
| model / eval_model | pillar / pillar |
| precision / device | fp32 / cuda |
| ckpt_pillar | /home/quoc/cmpe249/checkpoints/cbgs_dyn_pp_centerpoint.pth (same bytes as /mnt/d/cmpe249/checkpoints/…) |
| checkpoint_sha256 | 955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a |
| cfg_pillar | /home/quoc/cmpe249/perception/perception/configs/cbgs_dyn_pp_centerpoint.yaml |
| score_threshold | 0.1 (launch default; recorded in run config) |
| nsweeps | 10 |
| data_root | /home/quoc/data/nuscenes (v1.0-mini, 404 LIDAR_TOP keyframes loaded) |
| keyframes_only / rate | true / 2.0 Hz (achieved 1.994 Hz, n=312 published in 156.0 s) |
| force_stub / allow_stub / fail_soft / allow_synthetic | false / false / false / false |
| detector_python | /home/quoc/.venvs/pcdet/bin/python |
| warmup_frames / sample_hz | 10 / 10.0 |
| machine_id / resource_scope | msi-gp65 / wsl_vm |
| rviz / metrics_logger | true / true |

## Files (box: /workspace/cmpe249/ros2_ws/logs/)

| file | bytes | sha256 |
|---|---|---|
| msi_pillar_fp32_prelim.jsonl | 812264 | 24b7fe69a3d61842ae58f7d7587a546d3b96ead3b7a4f0897de90dd645ebb739 |
| msi_pillar_fp32_prelim_tokens.jsonl | 56468 | fc96598334a183270d6d38abc77fa17f95e71069e6cd03009739ddbac67c6dc9 |
| msi_pillar_fp32_prelim.json | 994747 | c5246d805cdce74f2690da2bd91ffb801e62b549856f32093fb96f641ab47824 |
| launch_pillar_fp32.log | 22684 | 05b3078728a8562e5d4bf9e4d7aaac5e10fb7c2ec012c8a848230bba98fef965 |

No separate resources sidecar file: resource samples (1482) are records inside the `.jsonl` (`record_type: resource`) and `resource_samples` in the bundled `.json`. Hashes match the MSI originals.

## Validator (schema v1, eval_work experiments/schemas.py; identical at 8c20a2e and feat/eval HEAD 48377c1)

- `validate_profiler_file(.json)`: 0 errors
- token map: 312 lines, 0 errors; all 278 frames join to a token line (exact stamp, run_id match)
- `.jsonl`: run 1, frame 278, resource 1482, summary 1; 0 record errors
- **PASS**

## Summary (from the run's own summary record; 268 non-warmup frames, 10 warmup excluded)

inference_ms mean 115.39 / p50 108.96 / p95 178.43; e2e_ms mean 198.82 / p50 187.53 / p95 319.37; dropped_frames 13; gpu_mem baseline 498 MiB, peak 2146 MiB; cpu_process_percent mean 39.98, cpu_system_percent mean 13.30.
