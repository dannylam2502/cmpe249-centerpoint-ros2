#!/bin/bash
# FULL_VAL: official OpenPCDet tools/test.py on nuScenes v1.0-trainval val
# (150 scenes, 6019 samples), official DetectionEval detection_cvpr_2019.
# One model per job, so each job is short and starts sooner, and a Voxel
# failure cannot cost the Pillar number. Based on examples/gpu_job.sbatch.
#
#   sbatch eval_fullval.sbatch pillar
#   sbatch --time=01:30:00 --job-name=fullval-voxel0075 eval_fullval.sbatch voxel0075
#
# Env overrides: BATCH_SIZE (default 4 = cfg BATCH_SIZE_PER_GPU), WORKERS.
#SBATCH --job-name=fullval-pillar
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:p100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/cmpe249-fa26/students/%u/logs/%x-%j.out
#SBATCH --error=/data/cmpe249-fa26/students/%u/logs/%x-%j.err
set -euo pipefail
HPC_DIR="${HPC_DIR:-/data/cmpe249-fa26/students/${USER}/hpc}"
# shellcheck source=common.sh
source "${HPC_DIR}/common.sh"

MODEL="${1:-pillar}"
case "${MODEL}" in
  pillar)    CFG="${CFG_PILLAR}"; CKPT="${CKPT_PILLAR}"; SHA_CKPT="${SHA_CKPT_PILLAR}"; SHA_CFG="${SHA_CFG_PILLAR}" ;;
  voxel0075|voxel) MODEL=voxel0075; CFG="${CFG_VOXEL}"; CKPT="${CKPT_VOXEL}"; SHA_CKPT="${SHA_CKPT_VOXEL}"; SHA_CFG="${SHA_CFG_VOXEL}" ;;
  *) die "model must be pillar or voxel0075, got '${MODEL}'" ;;
esac
BATCH_SIZE="${BATCH_SIZE:-4}"
WORKERS="${WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-8} - 1 ))}"
JOB="${SLURM_JOB_ID:-local$$}"
TAG="FULL_VAL_${JOB}"
OUT="${RESULTS_DIR}/${MODEL}_fp32_${JOB}"
mkdir -p "${OUT}"
T0=$(date +%s)
log "FULL_VAL ${MODEL} job ${JOB} on $(hostname); out ${OUT}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "${OUT}/gpu.csv"

export http_proxy="${PROXY}" https_proxy="${PROXY}"   # template; this job needs no internet
use_venv

# ---- preflight: fail in seconds, not after the queue wait --------------------
[[ -f "${CKPT}" ]] || die "checkpoint missing: ${CKPT} (see UPLOAD_LIST.md)"
got="$(sha256sum "${CKPT}" | cut -d' ' -f1)"; [[ "${got}" == "${SHA_CKPT}" ]] || die "ckpt SHA256 ${got} != ${SHA_CKPT}"
got="$(sha256sum "${OPCD}/tools/${CFG}" | cut -d' ' -f1)"; [[ "${got}" == "${SHA_CFG}" ]] || die "cfg SHA256 ${got} != ${SHA_CFG}"
[[ -s "${VAL_INFO}" ]] || die "val infos missing: ${VAL_INFO} (sbatch make_infos.sbatch)"
opcd_head="$(git -C "${OPCD}" rev-parse HEAD 2>/dev/null || cat "${OPCD}/.opcd_commit" 2>/dev/null || echo unknown)"
[[ "${opcd_head}" == "${OPCD_COMMIT}"* ]] || die "OpenPCDet at ${opcd_head}, expected ${OPCD_COMMIT}"
python - "${VAL_INFO}" "${EXPECTED_VAL_SAMPLES}" <<'PY'
import pickle, sys, torch
import numpy as np
assert np.int is int, "numpy alias shim missing (setup_hpc.sh step 3)"
n = len(pickle.load(open(sys.argv[1], "rb")))
assert n == int(sys.argv[2]), f"val infos have {n} samples, expected {sys.argv[2]}"
assert torch.cuda.is_available(), "no CUDA device"
cap = torch.cuda.get_device_capability(0)
print("device", torch.cuda.get_device_name(0), "cap", cap, "| torch", torch.__version__, "| val infos", n)
assert f"sm_{cap[0]}{cap[1]}" in torch.cuda.get_arch_list(), "torch lacks kernels for this GPU"
import spconv, torch_scatter, pcdet.datasets
from pcdet.ops.iou3d_nms import iou3d_nms_cuda
# one tiny kernel from the built ops: catches "no kernel image" before the long run
from pcdet.ops.iou3d_nms.iou3d_nms_utils import nms_gpu
b = torch.tensor([[0, 0, 0, 2, 2, 2, 0], [0.1, 0, 0, 2, 2, 2, 0]], dtype=torch.float32, device="cuda")
keep, _ = nms_gpu(b, torch.tensor([0.9, 0.8], device="cuda"), thresh=0.5)
print("nms_gpu on device ok, kept", keep.tolist())
PY

cat > "${OUT}/commands.txt" <<CMD
cd ${OPCD}/tools
python test.py --cfg_file ${CFG} --ckpt ${CKPT} --batch_size ${BATCH_SIZE} --workers ${WORKERS} --extra_tag ${TAG} --eval_tag FULL_VAL
CMD

# ---- the eval ---------------------------------------------------------------
cd "${OPCD}/tools"
T1=$(date +%s)
python test.py --cfg_file "${CFG}" --ckpt "${CKPT}" --batch_size "${BATCH_SIZE}" \
  --workers "${WORKERS}" --extra_tag "${TAG}" --eval_tag FULL_VAL 2>&1 | tee "${OUT}/test_py.log"
T2=$(date +%s)
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "${OUT}/gpu_mem_after.txt" || true

# ---- collect ----------------------------------------------------------------
stem="$(basename "${CFG}" .yaml)"
EVAL_ROOT="${OPCD}/output/nuscenes_models/${stem}/${TAG}"
metrics="$(find "${EVAL_ROOT}" -name metrics_summary.json | head -n1)"
[[ -n "${metrics}" ]] || die "no metrics_summary.json under ${EVAL_ROOT}"
res_dir="$(dirname "${metrics}")"
cp "${metrics}" "${OUT}/metrics_summary.json"
find "${EVAL_ROOT}" -name 'log_eval_*.txt' -exec cp {} "${OUT}/" \;
ln -sfn "${res_dir}/results_nusc.json" "${OUT}/results_nusc.json"
ln -sfn "${EVAL_ROOT}" "${OUT}/openpcdet_output"

python - "${OUT}" "${MODEL}" "${CKPT}" "${SHA_CKPT}" "${CFG}" "${opcd_head}" "${BATCH_SIZE}" "${JOB}" \
         "$((T2 - T1))" "$((T2 - T0))" "${EXPECTED_VAL_SAMPLES}" <<'PY'
import json, re, socket, sys, glob, time
out, model, ckpt, sha, cfg, commit, bs, job, t_test, t_job, expected = sys.argv[1:]
m = json.load(open(f"{out}/metrics_summary.json"))
res = json.load(open(f"{out}/results_nusc.json"))
n = len(res["results"])
log = open(f"{out}/test_py.log", errors="replace").read()
spe = re.findall(r"sec_per_example: ([0-9.]+)", log)
summary = {
    "label": "FULL_VAL (official nuScenes v1.0-trainval val, 6019 samples) - not MINI_VAL",
    "dataset_version": "v1.0-trainval", "eval_set": "val", "config": "detection_cvpr_2019",
    "n_samples_in_results": n, "n_expected": int(expected),
    "mAP": m["mean_ap"], "NDS": m["nd_score"],
    "tp_errors": m.get("tp_errors"), "mean_dist_aps": m.get("mean_dist_aps"),
    "model": model, "precision": "fp32", "cfg": cfg, "checkpoint": ckpt, "checkpoint_sha256": sha,
    "openpcdet_commit": commit, "runner": "OpenPCDet tools/test.py", "batch_size": int(bs),
    "head_score_thresh": "cfg default (0.1)",
    "sec_per_example_reported_by_openpcdet": float(spe[-1]) if spe else None,
    "wall_seconds_test_py": int(t_test), "wall_seconds_job": int(t_job),
    "host": socket.gethostname(), "slurm_job_id": job,
    "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
}
json.dump(summary, open(f"{out}/summary_FULL_VAL.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
if n != int(expected):
    print(f"WARNING: results cover {n} samples, expected {expected}; do not report as FULL_VAL", file=sys.stderr)
    sys.exit(3)
print(f"\nFULL_VAL {model} fp32: mAP {m['mean_ap']:.4f}  NDS {m['nd_score']:.4f}  ({n} samples)")
PY
log "done: ${OUT}/summary_FULL_VAL.json; test.py $((T2 - T1)) s, job $((T2 - T0)) s"
