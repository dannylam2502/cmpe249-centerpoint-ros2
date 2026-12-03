# What to upload to the HPC (from the MSI)

Destination root: `/data/cmpe249-fa26/students/<SJSU_ID>/` (called `$WORK`).
Sizes and SHA256 below were **measured on the box copies** in
`/workspace/cmpe249/checkpoints/` on 2026-11-19 (America/Los_Angeles). They match
`SHA256SUMS` recorded 2026-11-12. Check the MSI copies with `sha256sum` before
uploading; the Voxel hash on the MSI was already confirmed as `147486b6…a182`.

## Required

| # | MSI path | HPC destination | Bytes | SHA256 |
|---|---|---|---|---|
| 1 | `/mnt/d/cmpe249/checkpoints/cbgs_dyn_pp_centerpoint.pth` (Pillar, official zoo file) | `$WORK/checkpoints/` | 24,151,945 (23.0 MiB) | `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a` |
| 2 | `/mnt/d/cmpe249/checkpoints/cbgs_voxel0075_res3d_centerpoint.pth` (Voxel 0.075, community re-upload, see perception/CHECKPOINTS.md) | `$WORK/checkpoints/` | 36,003,981 (34.3 MiB) | `147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182` |
| 3 | this folder (`hpc/`: `common.sh`, `setup_hpc.sh`, `build_ops.sbatch`, `make_infos.sbatch`, `make_val_infos.py`, `eval_fullval.sbatch`, docs) | `$WORK/hpc/` | ~40 KB | n/a |

Total checkpoints: 60,155,926 bytes (~57.4 MiB).

Assumption: the MSI Pillar file has the same name as the box copy. If it does
not, rename it on upload; the job checks the SHA256, not the name.

## Configs

None to upload. The job uses the stock OpenPCDet@233f849 configs
`tools/cfgs/nuscenes_models/cbgs_dyn_pp_centerpoint.yaml` and
`cbgs_voxel0075_res3d_centerpoint.yaml` (+ `dataset_configs/nuscenes_dataset.yaml`).
Our `perception/perception/configs/*.yaml` differ from them only in the
`_BASE_CONFIG_` path (checked with `diff` on the box). `setup_hpc.sh` and the
eval job refuse to run if the SHA256 of the stock files differs.

## Optional (only if the head node cannot reach GitHub)

| MSI/box path | HPC destination | Bytes | SHA256 |
|---|---|---|---|
| `hpc/upload/OpenPCDet-233f849.tar.gz` (`git archive 233f849` + `.opcd_commit` marker) | `$WORK/upload/` | 2,038,476 | `22c87da9c8b93c7f367394348b912bbf57cd1a5491592d5be90778748a234272` |

`setup_hpc.sh` uses it automatically when `git ls-remote` to GitHub fails.

## Commands (run on the MSI after the SJSU VPN is up)

```bash
ID=<SJSU_ID>                      # e.g. 0123456789
H=$ID@coe-hpc1.sjsu.edu
W=/data/cmpe249-fa26/students/$ID

sha256sum /mnt/d/cmpe249/checkpoints/cbgs_dyn_pp_centerpoint.pth \
          /mnt/d/cmpe249/checkpoints/cbgs_voxel0075_res3d_centerpoint.pth
ssh $H "mkdir -p $W/checkpoints $W/hpc $W/upload $W/logs"
rsync -avP /mnt/d/cmpe249/checkpoints/cbgs_dyn_pp_centerpoint.pth \
           /mnt/d/cmpe249/checkpoints/cbgs_voxel0075_res3d_centerpoint.pth \
           $H:$W/checkpoints/
rsync -avP --exclude upload/ ~/cmpe249/hpc/ $H:$W/hpc/        # wherever hpc/ was copied on the MSI
# optional fallback:
# rsync -avP ~/cmpe249/hpc/upload/OpenPCDet-233f849.tar.gz $H:$W/upload/
ssh $H "cd $W/checkpoints && sha256sum *.pth"
```

`scp` works the same if `rsync` is missing on either side:
`scp /mnt/d/cmpe249/checkpoints/cbgs_dyn_pp_centerpoint.pth /mnt/d/cmpe249/checkpoints/cbgs_voxel0075_res3d_centerpoint.pth $H:$W/checkpoints/`.
Each `ssh`/`rsync` asks for the SJSU password.
