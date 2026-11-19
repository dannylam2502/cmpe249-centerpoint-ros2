# runs/

Verified DetectionEval outputs (`A1-mini`, `A2-mini`, `A4-mini`) and ingested ROS
profiler stats (`S1-msi_pillar_fp32_20261117T2027`, `S3-msi_voxel0075_fp32_20261117T2030`,
`PRELIM-msi_pillar_fp32_prelim`).

Figures:

- `accuracy_vs_latency_mini_val.pdf` — real two-point vector plot of 10-class mAP vs in-ROS e2e p50 (whiskers to p95) from the clean 6e3de9a ROS runs and official mini_val DetectionEval. In-ROS only (MSI, RTX 2070, WSL); the offline detector bench is not plotted. Not zoo-comparable.
- `offline_bench_preload/` — recomputed mean/p50/p95 from Cap's --preload per-frame JSONL (A1/A2/A4). Offline only; not in-ROS.
- `accuracy_vs_latency_PLACEHOLDER.pdf` — leftover placeholder, watermarked `PLACEHOLDER: no real data`. Kept under that name so it cannot be mistaken for a result.
- `per_class_ap_A1_A2_A4_mini_val.pdf` — real per-class AP bar chart from the same official eval.

`pillar_fp32_mini_val/` is a superseded dirty-tree accuracy run; do not use it.
