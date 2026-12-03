#!/bin/bash
# setup_hpc.sh - idempotent HPC setup for the CenterPoint FULL_VAL eval.
#
# Run on the HPC head node (coe-hpc1 or coe-hpc3) from anywhere:
#     bash /data/cmpe249-fa26/students/$USER/hpc/setup_hpc.sh
#
# Light work only (git, venv, pip, symlinks). It does NOT compile CUDA ops,
# generate infos, or submit anything; it prints the sbatch commands for that.
# Safe to re-run: every step checks before acting.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HPC_DIR="${HPC_DIR:-${HERE}}"
# shellcheck source=common.sh
source "${HPC_DIR}/common.sh"

[[ -d "${CLASS_DIR}" ]] || die "${CLASS_DIR} not found: run this on the SJSU CoE HPC head node"
[[ -x "${SHARED_PY}" ]] || die "shared env python ${SHARED_PY} not found"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then log "note: running inside Slurm job ${SLURM_JOB_ID}"; fi

# Internet for git/pip: the guide's proxy. Harmless on the head node.
export http_proxy="${http_proxy:-${PROXY}}" https_proxy="${https_proxy:-${PROXY}}"

# ---- 1. folders --------------------------------------------------------------
mkdir -p "${WORK}" "${LOG_DIR}" "${RESULTS_DIR}" "${CKPT_DIR}" "${WORK}/upload" \
         "${WORK}/cache/torch" "${WORK}/cache/huggingface" "${WORK}/cache/numba"
log "WORK=${WORK}"

# ---- 2. OpenPCDet at 233f849 ---------------------------------------------------
if [[ ! -d "${OPCD}/pcdet" ]]; then
  if timeout 45 git ls-remote "${OPCD_URL}" HEAD >/dev/null 2>&1; then
    log "cloning OpenPCDet into ${OPCD}"
    git clone --filter=blob:none "${OPCD_URL}" "${OPCD}" || git clone "${OPCD_URL}" "${OPCD}"
    git -C "${OPCD}" checkout -q "${OPCD_COMMIT}"
  elif [[ -f "${OPCD_TARBALL}" ]]; then
    log "no GitHub access; unpacking ${OPCD_TARBALL}"
    mkdir -p "${OPCD}"
    tar -xzf "${OPCD_TARBALL}" -C "${OPCD}"
  else
    die "no GitHub access and no ${OPCD_TARBALL}. Upload it (see UPLOAD_LIST.md, optional item)."
  fi
fi
if git -C "${OPCD}" rev-parse HEAD >/dev/null 2>&1; then
  head_now="$(git -C "${OPCD}" rev-parse HEAD)"
  if [[ "${head_now}" != "${OPCD_COMMIT}" ]]; then
    if [[ -n "$(git -C "${OPCD}" status --porcelain --untracked-files=no)" ]]; then
      die "${OPCD} is at ${head_now} with local changes; fix by hand"
    fi
    log "checking out ${OPCD_COMMIT} (was ${head_now})"
    git -C "${OPCD}" fetch -q origin "${OPCD_COMMIT}" 2>/dev/null || git -C "${OPCD}" fetch -q origin
    git -C "${OPCD}" checkout -q "${OPCD_COMMIT}"
  fi
  log "OpenPCDet HEAD $(git -C "${OPCD}" rev-parse HEAD)"
else
  [[ -f "${OPCD}/.opcd_commit" ]] && grep -q "${OPCD_COMMIT}" "${OPCD}/.opcd_commit" \
    || die "${OPCD} is not a git checkout and has no .opcd_commit marker for ${OPCD_COMMIT}"
  log "OpenPCDet from tarball, marker says ${OPCD_COMMIT}"
fi
# setup.py's get_git_commit_number() calls git; without .git it falls back to 0000000.

# The stock configs must be byte-identical to what the MINI_VAL runs used.
check_sha() { # file expected
  local got; got="$(sha256sum "$1" | cut -d' ' -f1)"
  [[ "${got}" == "$2" ]] || die "SHA256 mismatch for $1: ${got} != $2"
}
check_sha "${OPCD}/tools/${CFG_PILLAR}" "${SHA_CFG_PILLAR}"
check_sha "${OPCD}/tools/${CFG_VOXEL}" "${SHA_CFG_VOXEL}"
check_sha "${OPCD}/tools/cfgs/dataset_configs/nuscenes_dataset.yaml" "${SHA_CFG_DATASET}"
log "stock nuScenes CenterPoint configs match 233f849 SHA256"

# ---- 3. venv on top of the shared env ----------------------------------------
if [[ -x "${VENV}/bin/python" ]] && ! "${VENV}/bin/python" -m pip --version >/dev/null 2>&1; then
  log "venv ${VENV} has no pip; recreating"; rm -rf "${VENV}"
fi
if [[ ! -x "${VENV}/bin/python" ]]; then
  log "creating venv ${VENV} (--system-site-packages over ${SHARED_ENV})"
  "${SHARED_PY}" -m venv --system-site-packages "${VENV}"
fi
PY="${VENV}/bin/python"
timeout 120 "${PY}" -m pip install -q --timeout 20 -U pip wheel setuptools 2>/dev/null || log "warning: pip self-upgrade failed (continuing)"

# Pin everything the shared env already provides that must not move.
CONSTRAINTS="${VENV}/constraints-shared-env.txt"
"${SHARED_PY}" -m pip list --format=freeze 2>/dev/null \
  | grep -iE '^(torch|torchvision|torchaudio|numpy|spconv[-a-z0-9]*|cumm[-a-z0-9]*|mmcv|mmengine|mmdet|mmdet3d|opencv[-a-z]*|scipy|pandas|nuscenes-devkit|av2)==' \
  > "${CONSTRAINTS}" || true
log "constraints from shared env: $(tr '\n' ' ' < "${CONSTRAINTS}")"
grep -q '^torch==2\.1\.2' "${CONSTRAINTS}" || log "warning: shared env torch is not 2.1.2 ($(grep '^torch==' "${CONSTRAINTS}" || echo none))"

# Install only what is missing (import-name:pip-name). torch/spconv are never touched.
need=()
for pair in easydict:easydict tensorboardX:tensorboardX SharedArray:SharedArray numba:numba \
            llvmlite:llvmlite pyquaternion:pyquaternion skimage:'scikit-image<0.22' \
            cv2:opencv-python-headless tqdm:tqdm yaml:pyyaml pandas:pandas av2:av2 \
            nuscenes:nuscenes-devkit kornia:'kornia==0.6.12'; do
  mod="${pair%%:*}"; pkg="${pair#*:}"
  "${PY}" -c "import ${mod}" >/dev/null 2>&1 || need+=("${pkg}")
done
if ((${#need[@]})); then
  log "pip installing missing: ${need[*]}"
  "${PY}" -m pip install -c "${CONSTRAINTS}" "${need[@]}"
else
  log "all OpenPCDet python deps already importable"
fi
if ! "${PY}" -c "import torch_scatter" >/dev/null 2>&1; then
  log "installing torch-scatter 2.1.2 wheel for torch 2.1 + cu118 (PyG index)"
  "${PY}" -m pip install -c "${CONSTRAINTS}" torch-scatter==2.1.2 \
      -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
fi
"${PY}" - <<'PYCHK'
import torch, spconv, numpy
print("torch", torch.__version__, "cuda", torch.version.cuda, "archs", torch.cuda.get_arch_list())
print("spconv", spconv.__version__, "numpy", numpy.__version__)
assert torch.__version__.startswith("2.1.2") and torch.version.cuda == "11.8", "torch moved: expected 2.1.2+cu118"
assert "sm_60" in torch.cuda.get_arch_list(), "torch has no sm_60 kernels"
import torch_scatter; print("torch_scatter", torch_scatter.__version__)
PYCHK

# OpenPCDet@233f849 still uses np.int/np.float/np.bool (removed in numpy 1.24;
# Pillar's BaseBEVBackbone hits np.int). The MSI pinned numpy 1.23.5; here the
# shared env has numpy 1.26 and downgrading would break its compiled packages,
# so add the old aliases at interpreter start instead. No OpenPCDet source edit.
SITE="$("${PY}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
# Done with a tiny import hook loaded from a .pth: it patches numpy right after
# numpy is imported, whatever the sys.path order (venv .pth files run before
# the shared env's site-packages are on sys.path, and a sitecustomize.py can be
# shadowed by one in the stdlib dir).
rm -f "${SITE}/zz_pcdet_numpy_aliases.pth"
if [[ -f "${SITE}/sitecustomize.py" ]] && grep -q pcdet-numpy-aliases "${SITE}/sitecustomize.py"; then rm -f "${SITE}/sitecustomize.py"; fi
cat > "${SITE}/_pcdet_np_alias.py" <<'HOOK'
"""pcdet-numpy-aliases (setup_hpc.sh): OpenPCDet@233f849 needs np.int/np.float/np.bool."""
import importlib.abc
import importlib.util
import sys


def _patch(mod):
    for name, typ in (("int", int), ("float", float), ("bool", bool)):
        if name not in mod.__dict__:
            setattr(mod, name, typ)


class _NumpyAliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "numpy":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec("numpy")
        if spec is None or spec.loader is None:
            return spec
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            _patch(module)

        spec.loader.exec_module = exec_module
        return spec


if "numpy" in sys.modules:
    _patch(sys.modules["numpy"])
elif not any(isinstance(f, _NumpyAliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _NumpyAliasFinder())
HOOK
echo "import _pcdet_np_alias" > "${SITE}/zz_pcdet_np_alias.pth"
"${PY}" -c "import numpy as np; assert np.int is int; print('numpy alias shim ok')"

# ---- 4. nuScenes symlinks (no copying) ----------------------------------------
if [[ -z "${NUSC_ROOT}" ]]; then
  for c in "${CLASS_DIR}"/datasets/nuscenes "${CLASS_DIR}"/datasets/nuScenes \
           "${CLASS_DIR}"/datasets/nuscenes/v1.0-trainval "${CLASS_DIR}"/datasets/nuScenes/v1.0-trainval \
           "${CLASS_DIR}"/datasets/*/v1.0-trainval "${CLASS_DIR}"/datasets/*; do
    if [[ -f "${c}/v1.0-trainval/sample.json" && -d "${c}/samples/LIDAR_TOP" ]]; then NUSC_ROOT="${c}"; break; fi
  done
fi
[[ -n "${NUSC_ROOT}" ]] || die "could not find nuScenes v1.0-trainval under ${CLASS_DIR}/datasets (need <root>/v1.0-trainval/sample.json and <root>/samples/LIDAR_TOP). Set NUSC_ROOT=... and re-run. Contents: $(ls "${CLASS_DIR}/datasets" 2>&1 | tr '\n' ' ')"
NUSC_ROOT="$(readlink -f "${NUSC_ROOT}")"
log "nuScenes root: ${NUSC_ROOT}"
[[ -d "${NUSC_ROOT}/sweeps/LIDAR_TOP" ]] || die "${NUSC_ROOT}/sweeps/LIDAR_TOP missing: the 10-sweep models need sweeps"
mkdir -p "${NUSC_LINK_DIR}"
[[ -L "${NUSC_LINK_DIR}" ]] && die "${NUSC_LINK_DIR} is a symlink; it must be a real dir (infos are written into it)"
for entry in "${NUSC_ROOT}"/*; do
  name="$(basename "${entry}")"
  case "${name}" in nuscenes_infos_*|nuscenes_dbinfos_*|gt_database*) continue;; esac
  ln -sfn "${entry}" "${NUSC_LINK_DIR}/${name}"
done
log "linked $(find "${NUSC_LINK_DIR}" -maxdepth 1 -type l | wc -l) entries into ${NUSC_LINK_DIR}"
n_lidar="$(find -L "${NUSC_LINK_DIR}/samples/LIDAR_TOP" -maxdepth 1 -name '*.bin' | wc -l)"
log "samples/LIDAR_TOP .bin count: ${n_lidar} (full trainval = 34149)"

# ---- 5. OpenPCDet val infos -------------------------------------------------
# OpenPCDet needs its own nuscenes_infos_10sweeps_val.pkl (mmdet3d's
# nuscenes_infos_val.pkl is a different format). Reuse one if the class dir has it.
if [[ ! -s "${VAL_INFO}" ]]; then
  found="$(find "${CLASS_DIR}/datasets" -maxdepth 4 -name 'nuscenes_infos_10sweeps_val.pkl' 2>/dev/null | head -n1 || true)"
  if [[ -n "${found}" ]]; then
    log "reusing existing OpenPCDet val infos ${found} (check they are 10-sweep v1.0-trainval)"
    ln -sfn "${found}" "${VAL_INFO}"
  fi
fi
if [[ -s "${VAL_INFO}" ]]; then
  log "val infos present: ${VAL_INFO}"; INFOS_TODO=0
else
  log "val infos missing -> submit make_infos.sbatch (CPU, defq)"; INFOS_TODO=1
fi

# ---- 6. ops + checkpoints status --------------------------------------------
if ls "${OPCD}"/pcdet/ops/iou3d_nms/iou3d_nms_cuda*.so >/dev/null 2>&1; then
  log "CUDA ops already built"; OPS_TODO=0
else
  log "CUDA ops not built -> submit build_ops.sbatch (CPU, defq; nvcc needs no GPU)"; OPS_TODO=1
fi
for pair in "${CKPT_PILLAR}:${SHA_CKPT_PILLAR}" "${CKPT_VOXEL}:${SHA_CKPT_VOXEL}"; do
  f="${pair%%:*}"; s="${pair#*:}"
  if [[ -f "${f}" ]]; then check_sha "${f}" "${s}"; log "ckpt ok: ${f}"; else log "ckpt NOT uploaded yet: ${f}"; fi
done

echo
echo "==== next steps (nothing was submitted) ===="
echo "cd ${WORK}"
deps=()
if ((OPS_TODO)); then echo "B=\$(sbatch --parsable ${HPC_DIR}/build_ops.sbatch)   # CPU, ~5-20 min (estimate)"; deps+=('$B'); fi
if ((INFOS_TODO)); then echo "I=\$(sbatch --parsable ${HPC_DIR}/make_infos.sbatch)  # CPU, ~7-25 min (estimate)"; deps+=('$I'); fi
dep=""
if ((${#deps[@]})); then dep="--dependency=afterok:$(IFS=:; echo "${deps[*]}") "; fi
echo "sbatch ${dep}${HPC_DIR}/eval_fullval.sbatch pillar"
echo "sbatch ${dep}--time=01:30:00 --job-name=fullval-voxel0075 ${HPC_DIR}/eval_fullval.sbatch voxel0075"
echo "squeue -u \$USER --start"
