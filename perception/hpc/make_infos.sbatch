#!/bin/bash
# Generate OpenPCDet val infos (10 sweeps, v1.0-trainval, 6019 samples) on a
# CPU node. No GPU. Can run at the same time as build_ops.sbatch.
#SBATCH --job-name=pcdet-val-infos
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/cmpe249-fa26/students/%u/logs/%x-%j.out
#SBATCH --error=/data/cmpe249-fa26/students/%u/logs/%x-%j.err
set -euo pipefail
HPC_DIR="${HPC_DIR:-/data/cmpe249-fa26/students/${USER}/hpc}"
# shellcheck source=common.sh
source "${HPC_DIR}/common.sh"
log "job ${SLURM_JOB_ID:-local} on $(hostname)"
use_venv
[[ -f "${NUSC_LINK_DIR}/v1.0-trainval/sample.json" ]] || die "${NUSC_LINK_DIR} not linked; run setup_hpc.sh"
if [[ -s "${VAL_INFO}" && "${FORCE:-0}" != 1 ]]; then log "already present: ${VAL_INFO} (FORCE=1 to redo)"; exit 0; fi
start=$(date +%s)
python "${HPC_DIR}/make_val_infos.py" --opcd "${OPCD}" --root "${NUSC_LINK_DIR}" --max-sweeps 10 --expected "${EXPECTED_VAL_SAMPLES}"
log "val infos done in $(( $(date +%s) - start )) s (measured, this job)"
