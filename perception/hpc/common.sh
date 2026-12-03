# shellcheck shell=bash
# Shared paths for the CMPE-249 CenterPoint FULL_VAL job on SJSU CoE HPC.
# Sourced by setup_hpc.sh and every *.sbatch here. Override any variable by
# exporting it before running/submitting.

CLASS_DIR="${CLASS_DIR:-/data/cmpe249-fa26}"
WORK="${WORK:-${CLASS_DIR}/students/${USER}}"
HPC_DIR="${HPC_DIR:-${WORK}/hpc}"                       # these scripts, uploaded
SHARED_ENV="${SHARED_ENV:-${CLASS_DIR}/envs/mmdet3d-cu118}"
SHARED_PY="${SHARED_ENV}/bin/python"
CUDA_HOME_118="${CUDA_HOME_118:-${CLASS_DIR}/envs/cuda-11.8}"  # from the HPC guide
VENV="${VENV:-${WORK}/venv-pcdet}"
OPCD="${OPCD:-${WORK}/OpenPCDet}"
OPCD_COMMIT="233f849829b6ac19afb8af8837a0246890908755"
OPCD_URL="https://github.com/open-mmlab/OpenPCDet.git"
OPCD_TARBALL="${OPCD_TARBALL:-${WORK}/upload/OpenPCDet-233f849.tar.gz}"  # fallback if no git
CKPT_DIR="${CKPT_DIR:-${WORK}/checkpoints}"
LOG_DIR="${LOG_DIR:-${WORK}/logs}"
RESULTS_DIR="${RESULTS_DIR:-${WORK}/results/FULL_VAL}"
# Writable nuScenes root seen by OpenPCDet: a real directory whose entries are
# symlinks into the read-only class copy. Infos are written here.
NUSC_LINK_DIR="${OPCD}/data/nuscenes/v1.0-trainval"
VAL_INFO="${NUSC_LINK_DIR}/nuscenes_infos_10sweeps_val.pkl"
# Read-only class copy. Leave empty to auto-detect under ${CLASS_DIR}/datasets.
NUSC_ROOT="${NUSC_ROOT:-}"

PROXY="${PROXY:-http://172.16.1.2:3128}"
# P100 = sm_60. 8.0 added so the same build also runs if an A100 is ever needed.
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-6.0;8.0}"

# Official stock configs at 233f849 (identical to perception/perception/configs
# except _BASE_CONFIG_ path). SHA256 measured on the box checkout 2026-11-19.
CFG_PILLAR="cfgs/nuscenes_models/cbgs_dyn_pp_centerpoint.yaml"
CFG_VOXEL="cfgs/nuscenes_models/cbgs_voxel0075_res3d_centerpoint.yaml"
SHA_CFG_PILLAR="8dcfb307e934274ca014e8a7be29040d15a714233979e47aa4ea214b4ed2fb38"
SHA_CFG_VOXEL="bb8d6575f9a96cc935c4b5a428557f9210434ab2f8f775fe85720d1e2069d7ab"
SHA_CFG_DATASET="a9a561d3da8a05e0537da55c15817b19dd5ff60c968a562d9475bc71094e1036"

CKPT_PILLAR="${CKPT_DIR}/cbgs_dyn_pp_centerpoint.pth"
CKPT_VOXEL="${CKPT_DIR}/cbgs_voxel0075_res3d_centerpoint.pth"
SHA_CKPT_PILLAR="955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a"
SHA_CKPT_VOXEL="147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182"

EXPECTED_VAL_SAMPLES=6019

log() { printf '[%s] %s\n' "$(date '+%F %T %Z')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

use_venv() {
  [[ -x "${VENV}/bin/python" ]] || die "venv ${VENV} missing; run setup_hpc.sh first"
  export VIRTUAL_ENV="${VENV}"
  export PATH="${VENV}/bin:${PATH}"
  export HF_HOME="${WORK}/cache/huggingface" TORCH_HOME="${WORK}/cache/torch"
  export NUMBA_CACHE_DIR="${WORK}/cache/numba"
  export PYTHONNOUSERSITE=1
}
