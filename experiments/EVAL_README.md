# CMPE-249 eval work (`feat/eval`)

Evaluation / experiments lead tree for Quoc Dung Lam's SJSU CMPE-249 final project (CenterPoint + ROS 2, Option 1, no training).

This directory exists because **the team GitHub repo does not exist yet**. When it does, this tree should be merged onto branch `feat/eval`. Commits that land on GitHub must be made from a teammate's own GitHub identity; local commits here are a draft for that re-commit. Nothing was pushed. This work is box-only; nothing was installed or run on the MSI.

Do **not** put this work into `/workspace/cmpe249/repo` (that is the professor's `lkk688/DeepDataMiningLearning` clone).

## Documents

| Path | What |
|---|---|
| `experiments/EVAL_PROTOCOL.md` | Metrics, splits, provenance, failure-analysis plan |
| `experiments/EXPERIMENT_MATRIX.md` | Pillar vs Voxel, FP32 vs FP16, ablations, system matrix (all cells `—`) |
| `experiments/LOGGING_SCHEMA.md` | v1, agreed with Horse (pending freeze) — latency/resource log contract |
| `experiments/logging_schema/` | JSON Schema + empty JSON/JSONL/CSV templates |
| `experiments/handoff/PREDICTION_DUMP_FORMAT.md` | Perception dump contract |
| `experiments/RESULTS.md` | Living result tables (currently empty) |

## Harness

Isolated virtualenv (do **not** install into `/workspace/cmpe249/venv`):

```bash
# already created on this box:
#   /workspace/cmpe249/eval_work/.venv   (Python 3.12.16, nuscenes-devkit 1.2.0)
source .venv/bin/activate
pytest
python experiments/dummy_predictions.py --mode fixture --output /tmp/dummy_fixture.json
python experiments/tables.py --output-dir /tmp/eval_tables
python experiments/plots.py --output-dir /tmp/eval_figures --force-placeholder
```

`run_detection_eval.py` runs official `DetectionEval` (`detection_cvpr_2019`) when a dataroot and a submission JSON are provided. **nuScenes-mini is not on this box**, so official end-to-end eval has not been run. Dummy predictions are an internal schema/harness check only and are labeled `DUMMY/harness test`.

Default plot generation is still placeholder (all-NaN, watermarked `PLACEHOLDER: no real data`). The committed real two-point figure is in-ROS only: `experiments/runs/accuracy_vs_latency_mini_val.pdf` (axis labels say in-ROS, MSI / RTX 2070 / WSL). The old placeholder file is kept as `experiments/runs/accuracy_vs_latency_PLACEHOLDER.pdf`. The Nov 18 draft (`experiments/results/draft_table_nov18.md`) has a separate in-ROS table and an offline detector-bench table; regenerate with `python experiments/write_draft_nov18.py`.
