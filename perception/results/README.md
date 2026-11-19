# MSI WSL RTX 2070 results, 2026-11-12 (America/Los_Angeles)

All numbers measured on the MSI (WSL2 Ubuntu 22.04.5, RTX 2070 8 GB sm_75,
driver 610.47, torch 2.4.1+cu121, spconv-cu121 2.3.8, OpenPCDet 233f849),
batch 1, FP32, 10 sweeps (OpenPCDet padding). Exact commands: `*/commands.txt`.

## pillar_fp32_mini (cbgs_dyn_pp_centerpoint, all 81 mini_val samples)

Latency, ms, 10 warmup forwards first. `--preload` = points in RAM, model calls back to back.

| stage | preload mean | p50 | p95 | streaming-from-/mnt/d mean | p50 | p95 |
|---|---|---|---|---|---|---|
| prep (voxelize+collate+H2D) | 13.8 | 13.6 | 15.9 | 30.2 | 27.5 | 50.1 |
| forward (cuda sync) | 59.5 | 58.4 | 63.8 | 221.7 | 233.1 | 374.3 |
| post (D2H) | 0.2 | 0.2 | 0.3 | 0.3 | 0.2 | 0.4 |
| **total model** | **73.6** | **72.3** | **79.8** | 252.1 | 268.6 | 404.3 |
| 10-sweep load from /mnt/d | 154.3* | 152.3* | 185.3* | 1719.2 | 1800.0 | 3004.2 |

\* warm page cache during preload. Streaming run: GPU drops clocks while waiting
~1.7 s per frame on drvfs reads, which inflates forward time; use the preload
column for GPU latency.

VRAM: torch max_memory_allocated 342 MiB, max_memory_reserved 2174 MiB,
nvidia-smi whole-GPU peak 2761 MiB (baseline 467 MiB before load).

Sanity (score >= 0.3, 81 frames): car 2077, pedestrian 2005, motorcycle 214,
bicycle 170, traffic_cone 170, truck 129, construction_vehicle 68, bus 44,
barrier 25, trailer 24. All finite. Car median dx/dy/dz 4.50/1.90/1.64 m,
dx 3.76-7.58 m. No frame empty.

Official DetectionEval (detection_cvpr_2019) on the 0.05-threshold dump,
**MINI_VAL (v1.0-mini, 81 samples, 2 scenes), not comparable to full val**:
mAP 0.4371, NDS 0.4993 (car AP 0.884, ped 0.874, bus 0.968, truck 0.691).

## voxel0075_fp32_smoke (community-reupload checkpoint, first 10 mini_val samples, preload)

forward 103.5 / 102.7 / 112.4 ms (mean/p50/p95), total 139.1 / 136.9 / 156.1 ms.
torch peak allocated 405 MiB, reserved 442 MiB, nvidia-smi peak 1021 MiB.
558/558 params loaded. Sanity: 70 cars (median 4.54/1.91/1.66 m), 433 peds, finite.

# Round 2 (2026-11-12 15:04-15:10 PST), MINI_VAL only

Dataroot `/home/quoc/data/nuscenes` (WSL ext4). Code `7cce4d7`, git_dirty false.
Commands: `round2.log` (and `commands_round2.txt` on the MSI). Dumps: A1-mini
(`pillar_fp32_mini_A1/`), A4-mini (`pillar_fp16_mini/`), A2-mini (`voxel0075_fp32_mini/`).

| | Pillar FP32 (A1-mini) | Pillar FP16 (A4-mini) | Voxel0075 FP32 (A2-mini) |
|---|---|---|---|
| mAP / NDS | 0.4371 / 0.4993 | 0.4371 / 0.4993 | 0.5378 / 0.5621 |
| AP car / ped / bus / truck | .8840 / .8745 / .9685 / .6907 | .8842 / .8745 / .9685 / .6911 | .9022 / .9230 / .9902 / .8059 |
| AP moto / bike / cone | .5483 / .2684 / .1363 | .5480 / .2684 / .1366 | .7501 / .4971 / .5093 |
| forward mean/p95, preload | 59.0 / 61.9 | 66.3 / 90.1 | 106.6 / 117.9 |
| total mean/p95, preload | 72.4 / 76.7 | 82.0 / 111.5 | 148.0 / 163.3 |
| forward mean/p95, ext4 stream | 93.0 / 110.9 | 113.1 / 155.7 | 115.2 / 128.8 |
| total mean/p95, ext4 stream | 124.9 / 141.6 | 148.5 / 189.6 | 213.3 / 239.3 |
| torch peak alloc / reserved MiB | 342 / 2174 | 273 / 1960 | 415 / 508 |
| nvidia-smi whole-GPU peak MiB | 2761 | 2549 | 1087 |

## Storage note (added 2026-11-18)
Large submission JSONs (>5 MB) are stored as `.json.gz`; `gunzip -k` restores them.
SHA256 of the uncompressed originals: `LARGE_JSON_SHA256.txt`.
`pillar_fp32_mini/` is the first, superseded A1 dump (dirty tree); the clean A1 is
`pillar_fp32_mini_A1/` at 7cce4d7, with metrics identical to the first run.
