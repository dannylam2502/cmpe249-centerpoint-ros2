# FULL_VAL on SJSU CoE HPC: CenterPoint Pillar + Voxel 0.075

Goal: official OpenPCDet `tools/test.py` eval on **nuScenes v1.0-trainval val
(150 scenes, 6019 samples)**, official `DetectionEval` (`detection_cvpr_2019`),
for the same checkpoints and stock configs as the Nov 12 MINI_VAL runs
(OpenPCDet 233f849, perception code 7cce4d7). Everything this produces is
labelled **FULL_VAL** and goes to `$WORK/results/FULL_VAL/`, separate from the
MINI_VAL results in `perception/results/`.

## Status (as of 2026-12-02, America/Los_Angeles)

This job pack was prepared on the box and **was never submitted or run on the
SJSU CoE HPC**. Access did not come up: the SJSU login was rejected, so the
work is on hold. **No FULL_VAL mAP/NDS numbers exist.** Do not invent or
report any. All runtimes below are **estimates**, not measurements.

The optional OpenPCDet source tarball used as a clone fallback is not in this
repo (tarballs are excluded). `setup_hpc.sh` clones OpenPCDet @ 233f849 when
git/GitHub is reachable from the head node.

`$WORK` = `/data/cmpe249-fa26/students/$USER` ($USER = SJSU ID).

## Files

| file | where it runs | what it does |
|---|---|---|
| `common.sh` | sourced | paths, pins, SHA256s |
| `setup_hpc.sh` | head node, light | clone OpenPCDet@233f849 (or unpack the tarball), verify stock cfg SHA256, venv over the shared env, pip-install only missing deps (torch/spconv/numpy pinned by a constraints file), numpy alias hook, symlink nuScenes, check infos/ckpts, print next commands |
| `build_ops.sbatch` | `defq` CPU node | compile OpenPCDet CUDA ops with the class CUDA 11.8 toolkit for `sm_60;sm_80`, check every `.so` has `sm_60`, import test |
| `make_infos.sbatch` + `make_val_infos.py` | `defq` CPU node | write `nuscenes_infos_10sweeps_val.pkl` (val only, 10 sweeps) with OpenPCDet's own `fill_trainval_infos` |
| `eval_fullval.sbatch <pillar\|voxel0075>` | `gpuqs`, 1× P100 | preflight (ckpt/cfg SHA256, 6019 infos, sm_60, one `nms_gpu` kernel), `tools/test.py`, collect `summary_FULL_VAL.json`, print mAP/NDS |
| `UPLOAD_LIST.md` | | checkpoints to copy from the MSI, sizes, SHA256, rsync commands |

## Step order

1. MSI: connect SJSU VPN. Upload per `UPLOAD_LIST.md` (2 checkpoints, ~57 MiB, + this folder).
2. Head node: `ssh <SJSU_ID>@coe-hpc1.sjsu.edu`, read `/data/cmpe249-fa26/README.md` once, then
   `bash /data/cmpe249-fa26/students/$USER/hpc/setup_hpc.sh` (~5-15 min, mostly pip). Re-run any time; it is idempotent.
   If nuScenes is not auto-found: `NUSC_ROOT=/data/cmpe249-fa26/datasets/<dir> bash .../setup_hpc.sh`.
3. Submit the two CPU jobs together, then both GPU jobs with a dependency so they queue right away
   (setup prints these exact lines with only the jobs still needed):
   ```bash
   cd /data/cmpe249-fa26/students/$USER
   B=$(sbatch --parsable hpc/build_ops.sbatch)
   I=$(sbatch --parsable hpc/make_infos.sbatch)
   sbatch --dependency=afterok:$B:$I hpc/eval_fullval.sbatch pillar
   sbatch --dependency=afterok:$B:$I --time=01:30:00 --job-name=fullval-voxel0075 hpc/eval_fullval.sbatch voxel0075
   squeue -u $USER --start
   ```
4. Watch: `tail -f logs/fullval-pillar-<jobid>.out`. Result:
   `results/FULL_VAL/<model>_fp32_<jobid>/summary_FULL_VAL.json` (+ `metrics_summary.json`,
   `log_eval_*.txt`, `test_py.log`, `commands.txt`, link to `results_nusc.json`).
   The job exits non-zero and says "do not report as FULL_VAL" if the results do not cover 6019 samples.
5. If a GPU job dies with CUDA OOM: resubmit with `BATCH_SIZE=2 sbatch ...` (env is exported by sbatch).
   Use `--gres=gpu:a100:1` only if `BATCH_SIZE=1` still does not fit (course rule).

## Answers to the setup questions

- **Does the ops build need a GPU node?** No. The guide provides the CUDA 11.8 toolkit at
  `/data/cmpe249-fa26/envs/cuda-11.8`; with `TORCH_CUDA_ARCH_LIST` set, nvcc cross-compiles
  without a GPU, so `build_ops.sbatch` runs on `defq` and holds no GPU. The first kernel launch is
  tested in the GPU job's preflight (`nms_gpu`), which fails in seconds if the build is wrong.
- **Infos/GT DB on the HPC?** The guide does not mention OpenPCDet infos for the class copy (it only
  shows mmdet3d `create_data.py`, whose `nuscenes_infos_val.pkl` is a different format).
  `setup_hpc.sh` searches `datasets/` for `nuscenes_infos_10sweeps_val.pkl` and links it if present;
  otherwise `make_infos.sbatch` writes val only. The GT database is training-only and is skipped.
- **Why val-only infos?** OpenPCDet's `create_nuscenes_infos` walks all 34,149 samples and then builds
  the GT database. `make_val_infos.py` calls the same commit's `fill_trainval_infos` on the 6,019 val
  samples only (logic tested on the box against a mock nuScenes, not on real data).
- **Why the read-only copy is not written to:** `OpenPCDet/data/nuscenes/v1.0-trainval/` is a real
  directory whose entries are symlinks into the class copy; infos are written beside the links.
- **Internet:** the guide says git/GitHub works from the head node (and via proxy `172.16.1.2:3128`
  from compute nodes). Only `setup_hpc.sh` (head node) needs it. Fallback tarball in `UPLOAD_LIST.md`.

## Runtime estimate (P100) - ESTIMATE, NOT A MEASUREMENT

Basis, all measured on the MSI RTX 2070 at batch 1, FP32, MINI_VAL, preload: Pillar 72.4 ms/frame
model total (59.0 forward), Voxel 148.0 ms/frame (106.6 forward); with ext4 streaming of 10 sweeps,
124.9 and 213.3 ms. Assumptions: P100 FP32 throughput is roughly on par with the 2070 (± ~2× for
spconv on Pascal), 7 data-loader workers hide most of the 10-sweep reads (~7 MB per sample, ~40 GB
per model over `/data`), nuScenes trainval tables load in ~0.5-1.5 min (the guide's log shows 35 s
load + 8 s indexing on this cluster), and DetectionEval on 6019 samples takes a few minutes.

| step | estimate |
|---|---|
| upload (~57 MiB over VPN) | 1-5 min |
| `setup_hpc.sh` (pip installs, links) | 5-15 min |
| `build_ops.sbatch` (CPU, parallel with infos) | 5-20 min |
| `make_infos.sbatch`, val only (guide's mmdet3d run on this cluster: 34,149 samples in 1,898 s ≈ 18/s → ~6 min for 6,019, plus table load) | 7-25 min |
| Pillar: 6019 × 60-120 ms = 6-12 min + model/infos load ~1-2 min + eval/JSON 4-9 min | **~12-25 min** |
| Voxel 0.075: 6019 × 120-300 ms = 12-30 min + 1-2 + 4-9 min | **~18-40 min** |

Recommended `--time`: Pillar `01:00:00` (default in the script), Voxel `01:30:00`, about 2× the
upper estimate so a slow node does not kill the run, but short enough to start sooner than the
template's 4 h. Both GPU jobs can run at the same time on two P100s.

Critical path once the VPN works: ~25-60 min of setup/CPU work + queue wait + ~20-40 min of GPU
(both models in parallel), so roughly **45-100 min plus whatever the queue adds**. If the
presentation deadline gets close, Pillar alone is the safer target.

## Sanity bounds (published, not ours)

OpenPCDet README zoo numbers at 233f849, official val: Pillar mAP 50.03 / NDS 60.70, Voxel 0.075
mAP 59.22 / NDS 66.48. FULL_VAL results far below these mean something is wrong (wrong infos,
sweeps missing, numpy shim, a bad Voxel file). The Voxel file is a community re-upload, so a
mismatch there is possible and worth reporting as-is.

## Not the same runner as MINI_VAL

The Nov 12 MINI_VAL numbers came from our `perception/scripts/dump_submission.py` (own 10-sweep
loader, head threshold lowered to the 0.05 dump threshold) + `eval_nuscenes.py`. FULL_VAL here uses
OpenPCDet `tools/test.py` (cfg `SCORE_THRESH` 0.1, OpenPCDet's dataloader, batch 4), which is the
"official OpenPCDet eval" asked for. So FULL_VAL vs MINI_VAL differs in split **and** runner; report
them as separate rows. An apples-to-apples run of our runner on full val would be
`dump_submission.py --version v1.0-trainval --eval-set val` (needs the perception repo uploaded as
a git checkout because the dump refuses a dirty/unknown tree, single-process loading, likely 1-2.5 h;
not prepared for tonight).

## Known differences vs the MSI environment

- torch 2.1.2+cu118 / spconv 2.3.8 cu118 (shared env) vs torch 2.4.1+cu121 / spconv-cu121 2.3.8 on the MSI.
- numpy 1.26 (shared env) vs 1.23.5 on the MSI. OpenPCDet@233f849 uses `np.int`/`np.float`/`np.bool`
  (Pillar's BEV backbone hits `np.int`). Instead of downgrading numpy under compiled packages,
  `setup_hpc.sh` adds a small import hook in the venv (`_pcdet_np_alias.py` + `.pth`) that restores those
  aliases right after numpy loads. OpenPCDet source is unchanged.
- `TORCH_CUDA_ARCH_LIST="6.0;8.0"` (P100 + A100 fallback). Kai's brief said 6.0; the guide's example uses
  `6.0;7.0;8.0;8.6;9.0`. Override in the env if wanted.

## What was checked on the box (not on the HPC)

- `bash -n` on every script; `shellcheck` clean apart from informational notes.
- `setup_hpc.sh` run twice end to end against a fake class dir with stub torch/spconv
  (tarball fallback, cfg SHA256, venv, numpy hook, symlinks, ckpt SHA256, printed commands): exit 0 both times.
  This caught two bugs that are now fixed: `git ls-remote` hanging forever behind an unreachable proxy, and a
  `.pth` numpy shim that ran before the shared env's numpy was importable.
- `make_val_infos.py` against a mock nuScenes: keeps only val-scene samples, paths relative to the symlinked root.
- The result collector in `eval_fullval.sbatch` on fake metrics (to test parsing only; no numbers).
