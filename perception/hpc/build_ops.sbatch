#!/bin/bash
# Build OpenPCDet@233f849 CUDA ops for sm_60 (P100) + sm_80 against the shared
# torch 2.1.2+cu118 env, with the class CUDA 11.8 toolkit. nvcc cross-compiles
# for the listed archs without a GPU, so this runs on a CPU node (defq) and
# does not hold a GPU. Submit from anywhere:  sbatch build_ops.sbatch
#SBATCH --job-name=pcdet-build-ops
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/data/cmpe249-fa26/students/%u/logs/%x-%j.out
#SBATCH --error=/data/cmpe249-fa26/students/%u/logs/%x-%j.err
set -euo pipefail
HPC_DIR="${HPC_DIR:-/data/cmpe249-fa26/students/${USER}/hpc}"
# shellcheck source=common.sh
source "${HPC_DIR}/common.sh"
log "job ${SLURM_JOB_ID:-local} on $(hostname)"
use_venv

export CUDA_HOME="${CUDA_HOME_118}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-8}"
export FORCE_CUDA=1
nvcc --version | tail -n2
gcc --version | head -n1
gcc_major="$(gcc -dumpversion | cut -d. -f1)"
if (( gcc_major > 11 )); then
  log "WARNING: gcc ${gcc_major} > 11; CUDA 11.8 nvcc supports gcc <= 11. If the build fails, 'module avail gcc' and load gcc 9-11."
fi
log "TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"

cd "${OPCD}"
# --no-deps: never let pip touch torch/spconv/numpy from the shared env.
python -m pip install --no-build-isolation --no-deps -v -e . 2>&1 | tail -n 40

log "checking built ops"
shopt -s nullglob
sos=(pcdet/ops/*/*.so pcdet/ops/*/*/*.so)
((${#sos[@]})) || die "no .so built under pcdet/ops"
for so in "${sos[@]}"; do
  archs="$(cuobjdump --list-elf "${so}" 2>/dev/null | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' ')"
  echo "  ${so}: ${archs:-<none>}"
  [[ "${archs}" == *sm_60* ]] || die "${so} has no sm_60 code"
done

# Import test on CPU (loads the .so files; no kernel launch).
cd "${OPCD}/tools"
python - <<'PY'
import numpy as np, torch
assert np.int is int
import pcdet, pcdet.datasets  # imports argo2 (av2 + kornia torchscript) and SharedArray
from pcdet.models import build_network
from pcdet.ops.iou3d_nms import iou3d_nms_cuda
import spconv, torch_scatter
print("pcdet", pcdet.__version__, "| torch", torch.__version__, "| spconv", spconv.__version__)
print("imports ok")
PY
log "build ok"
