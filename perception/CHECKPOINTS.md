# Checkpoint pins and hashes

Weights live **outside this git repo**, in `../checkpoints/` on the shared layout
(or `$CHECKPOINT_DIR`). Do not commit `.pth` files.

OpenPCDet pin used when these files were fetched:
`233f849829b6ac19afb8af8837a0246890908755` (2025-10-08 03:56:40 America/Los_Angeles;
git date `2025-10-08 18:56:40 +0800`). Zoo numbers and official Drive URLs are
from that commit's README "NuScenes 3D Object Detection Baselines" table.

## CenterPoint-PointPillar (official, downloaded)

| | |
|---|---|
| Config | `cbgs_dyn_pp_centerpoint.yaml` |
| File | `cbgs_dyn_pp_centerpoint.pth` |
| Official URL | https://drive.google.com/file/d/1UvGm6mROMyJzeSRu7OD1leU_YWoAZG7v/view?usp=sharing |
| Bytes | 24,151,945 (README: "model-23M") |
| SHA256 | `955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a` |
| Format | Torch zip (`PK`), file date 2022-02-06 |
| Check | Zip member names include `vfe.pfn_layers.*` and `backbone_2d.*`, no `backbone_3d.*`, consistent with DynPillarVFE + BaseBEVBackbone |

Downloaded with `gdown` from the official file id `1UvGm6mROMyJzeSRu7OD1leU_YWoAZG7v` on 2026-11-12. This is the official zoo link.

## CenterPoint voxel 0.075 (official link dead; community re-upload used)

| | |
|---|---|
| Config | `cbgs_voxel0075_res3d_centerpoint.yaml` |
| File | `cbgs_voxel0075_res3d_centerpoint.pth` |
| Official URL | https://drive.google.com/file/d/1XOHAWm1MPkCKr1gqmc3TWi5AYZgPsgxU/view?usp=sharing |
| Official status | **Dead.** `curl -I` of the official `uc?export=download&id=1XOHAWm1MPkCKr1gqmc3TWi5AYZgPsgxU` URL returned **HTTP 404** from `drive.usercontent.google.com` on 2026-11-12. OpenPCDet issue [#1767](https://github.com/open-mmlab/OpenPCDet/issues/1767) (opened 2026-05-26) reports the same official 0.075 and 0.1 links as broken. |
| File actually saved | Community re-upload posted by **hongbozheng** on OpenPCDet issue [#1704](https://github.com/open-mmlab/OpenPCDet/issues/1704), link refreshed 2026-02-24: https://drive.google.com/file/d/1foAvIj8x-FQCRCv4_SzCUrBKIi20Pnox/view?usp=sharing |
| Bytes | 36,003,981 (README: "model-34M"; 36,003,981 B = 34.33 MiB) |
| SHA256 | `147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182` |
| Format | Torch zip (`PK`) |
| Check | Zip member names include `backbone_3d.conv_input.*` / `conv1` / `conv2` / `conv3`, consistent with VoxelResBackBone8x |

**Provenance caveat.** This SHA256 is for the file we actually downloaded from the community link, not from the official zoo URL (that URL 404s). We did not byte-compare against an official original, because no official copy was reachable. A later comment on #1704 (2026-02-24) said the refreshed link worked. Treat this as the team's working 0.075 weight file, and re-verify accuracy on nuScenes-mini / val before calling numbers "zoo-comparable."

A public S3 path `https://basicai-asset.s3.us-west-2.amazonaws.com/xtreme1/model/cbgs_voxel0075_centerpoint_nds_6648.pth` also appears in a third-party Dockerfile. It was **not** downloaded and is **not** hashed here.

The official voxel 0.1 link (`1Cz-J1c3dw7JAWc25KRG1XQj8yCaOlexQ`) was not downloaded (out of scope once 0.075 was obtained via the community re-upload). Issue #1767 reports that official 0.1 link as broken too.

## Verify

```bash
cd /path/to/checkpoints
sha256sum -c SHA256SUMS
```

`SHA256SUMS` is also kept next to the weights on the shared box
(`/workspace/cmpe249/checkpoints/SHA256SUMS`).
