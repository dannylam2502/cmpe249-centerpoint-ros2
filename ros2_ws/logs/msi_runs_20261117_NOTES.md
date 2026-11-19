# MSI runs, Nov 17 2026 (PT), feat/ros2 6e3de9a, git_dirty=False

Both launched with `/mnt/c/Users/tklqd/cmpe249-transfer/start_variant.sh` (same args as tools/run_pillar_fp32.sh except model/ckpt/cfg; exact command in `<run_id>_launch_cmd.txt`): fp32, cuda, keyframes_only=true, rate 2.0, nsweeps 10, score_threshold 0.1 (default), warmup 10, sample_hz 10, allow_stub/force_stub/fail_soft/allow_synthetic=false, data_root /home/quoc/data/nuscenes, perception 99df2c7 (clean). Stopped by closing RViz, then SIGINT to the launch group. The SIGINT shutdown leaves rclpy tracebacks in the launch logs (`publisher's context is invalid`, `ExternalShutdownException`); these come from shutdown, not inference.

| run_id | model | ckpt sha256 | frames total/warmup/used | validator v1 |
|---|---|---|---|---|
| msi_voxel0075_fp32_20261117T2030 | voxel0075 (ros param voxel) | 147486b6…a182 | 230/10/220 | PASS (0 errors, 230/230 frames join tokens) |
| msi_pillar_fp32_20261117T2027 | pillar | 955a3e38…6c2a | 307/10/297 | PASS (0 errors, 307/307 frames join tokens) |

Caveats:
- The voxel run_id stamp "2030" is a label only. The run actually started at 20:22 PT (04:22:53Z).
- Each run started on a freshly booted WSL VM with a cold page cache. The detector took about 137 s (voxel) and about 150 s (pillar) to load. The publisher was looping during that time, so the first detected input_seq is about 235.
- The publisher's mean stack_ms was 191 ms (voxel run) and 175 ms (pillar run), against 17 ms in the prelim run. Achieved publish rate was 1.894 and 1.881 Hz. The cause is probably cold disk reads of the sweeps, but that has not been verified.
- Frame counts don't match exactly (230 vs 307, prelim 278), because I stopped each run by hand.
- RViz screenshot: not captured. CopyFromScreen failed with "The handle is invalid" and wrote an all-black PNG, which I deleted. The Windows desktop was probably locked.
