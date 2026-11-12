#!/usr/bin/env bash
# Idempotent install of the OpenPCDet + PyTorch + spconv stack for
# WSL2 Ubuntu 22.04 on the MSI RTX 2070 (sm_75).
#
# Run this AFTER the ROS / platform lead has Ubuntu 22.04, NVIDIA WSL
# (nvidia-smi sees the 2070), and a CUDA toolkit with nvcc. It does not
# install ROS 2, does not install WSL, and does not touch the Windows driver.
#
# Usage:
#   ./scripts/install_wsl.sh
#   ./scripts/install_wsl.sh --install-build-deps   # apt: build-essential, python3.10-dev, ...
#   ./scripts/install_wsl.sh --dry-run
#
# Environment (all optional):
#   OPENPCDET_ROOT, CHECKPOINT_DIR, PCDET_VENV, CUDA_HOME
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CMPE_ROOT="$(cd "${REPO_DIR}/.." && pwd)"

OPENPCDET_ROOT="${OPENPCDET_ROOT:-${CMPE_ROOT}/third_party/OpenPCDet}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${CMPE_ROOT}/checkpoints}"
PCDET_VENV="${PCDET_VENV:-${HOME}/.venvs/pcdet}"
PINNED_COMMIT="233f849829b6ac19afb8af8837a0246890908755"

TORCH_PIN="2.4.1"
TORCHVISION_PIN="0.19.1"
SPCONV_PIN="spconv-cu121==2.3.8"
SCATTER_PIN="torch-scatter==2.1.2"
SCATTER_FIND_LINKS="https://data.pyg.org/whl/torch-2.4.0+cu121.html"
TORCH_INDEX="https://download.pytorch.org/whl/cu121"
PYTHON_BIN="python3.10"

INSTALL_BUILD_DEPS=0
DRY_RUN=0

usage() {
  cat <<'USAGE'
install_wsl.sh — OpenPCDet + torch 2.4.1+cu121 + spconv-cu121 2.3.8

  --install-build-deps  apt-get install build-essential python3.10-dev
                        python3.10-venv ninja-build (sudo). Never installs
                        ROS 2, CUDA toolkit, or WSL.
  --dry-run             Print checks and planned actions; install nothing.
  -h, --help            Show this help.
USAGE
}

log() { printf '>> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

run() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'dry-run:'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

have_cmd() { command -v "$1" >/dev/null 2>&1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-build-deps) INSTALL_BUILD_DEPS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

# --- preflight (always, including dry-run) ---------------------------------

if [[ -f /etc/os-release ]]; then
  # shellcheck source=/dev/null
  . /etc/os-release
  if [[ "${ID:-}" != "ubuntu" || "${VERSION_ID:-}" != "22.04" ]]; then
    log "warning: expected Ubuntu 22.04, found ${PRETTY_NAME:-unknown}. Continuing anyway."
  fi
else
  log "warning: no /etc/os-release; cannot confirm Ubuntu 22.04"
fi

if ! have_cmd "${PYTHON_BIN}"; then
  die "need ${PYTHON_BIN} on PATH (Ubuntu 22.04 default). This script will not install Python."
fi

PY_VER="$("${PYTHON_BIN}" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [[ "${PY_VER}" != "3.10" ]]; then
  die "need Python 3.10 (got ${PY_VER}). Do not use 3.11+ with the pinned wheels."
fi

if ! have_cmd nvidia-smi; then
  die "nvidia-smi not found. CUDA-in-WSL is a platform step; this script will not install the driver."
fi

# Ubuntu's NVIDIA CUDA packages put nvcc in /usr/local/cuda/bin, which is
# not on PATH for non-interactive shells (e.g. `wsl -- bash script.sh`).
if ! have_cmd nvcc && [[ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]]; then
  export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:${PATH}"
fi
if ! have_cmd nvcc; then
  die "nvcc not found. OpenPCDet's CUDA extensions need a CUDA toolkit in this distro (12.1 matches the wheels). This script will not install the toolkit."
fi

if [[ -z "${CUDA_HOME:-}" ]]; then
  if [[ -d /usr/local/cuda ]]; then
    export CUDA_HOME=/usr/local/cuda
  else
    NVCC_BIN="$(command -v nvcc)"
    export CUDA_HOME
    CUDA_HOME="$(cd "$(dirname "${NVCC_BIN}")/.." && pwd)"
  fi
fi
[[ -x "${CUDA_HOME}/bin/nvcc" ]] || die "CUDA_HOME=${CUDA_HOME} has no bin/nvcc"

log "python      = $("${PYTHON_BIN}" --version 2>&1)"
log "nvidia-smi  = $(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || echo 'query failed')"
log "nvcc        = $(nvcc --version | tail -n 1)"
log "CUDA_HOME   = ${CUDA_HOME}"
log "venv        = ${PCDET_VENV}"
log "OpenPCDet   = ${OPENPCDET_ROOT}"
log "checkpoints = ${CHECKPOINT_DIR}"

# --- optional compiler packages (explicit flag only) -----------------------

need_apt=()
for pkg_cmd in gcc g++ make; do
  if ! have_cmd "${pkg_cmd}"; then
    need_apt+=(build-essential)
    break
  fi
done
if ! "${PYTHON_BIN}" -c 'import sysconfig, pathlib; p=pathlib.Path(sysconfig.get_path("include"))/"Python.h"; raise SystemExit(0 if p.is_file() else 1)' 2>/dev/null; then
  need_apt+=(python3.10-dev)
fi
# `import venv` succeeds on stock Ubuntu even without python3.10-venv; the
# missing piece is ensurepip, which `python3.10 -m venv` needs to seed pip.
if ! "${PYTHON_BIN}" -c 'import venv, ensurepip' 2>/dev/null; then
  need_apt+=(python3.10-venv)
fi
if ! have_cmd ninja && ! have_cmd ninja-build; then
  need_apt+=(ninja-build)
fi

# unique
if [[ "${#need_apt[@]}" -gt 0 ]]; then
  dedup=()
  seen=" "
  for p in "${need_apt[@]}"; do
    if [[ "${seen}" != *" ${p} "* ]]; then
      dedup+=("${p}")
      seen+=" ${p} "
    fi
  done
  need_apt=("${dedup[@]}")
fi

if [[ "${#need_apt[@]}" -gt 0 ]]; then
  if [[ "${INSTALL_BUILD_DEPS}" -eq 1 ]]; then
    log "apt-get install ${need_apt[*]}"
    run sudo apt-get update
    run sudo apt-get install -y "${need_apt[@]}"
  else
    die "missing build packages: ${need_apt[*]}. Re-run with --install-build-deps, or install them yourself. (Will not install ROS or CUDA.)"
  fi
fi

# --- OpenPCDet checkout ----------------------------------------------------

if [[ ! -d "${OPENPCDET_ROOT}/.git" ]]; then
  log "cloning OpenPCDet into ${OPENPCDET_ROOT}"
  run mkdir -p "$(dirname "${OPENPCDET_ROOT}")"
  run git clone https://github.com/open-mmlab/OpenPCDet.git "${OPENPCDET_ROOT}"
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  current="$(git -C "${OPENPCDET_ROOT}" rev-parse HEAD)"
  if [[ "${current}" != "${PINNED_COMMIT}" ]]; then
    log "checking out pinned commit ${PINNED_COMMIT} (was ${current})"
    git -C "${OPENPCDET_ROOT}" fetch --depth 1 origin "${PINNED_COMMIT}" || \
      git -C "${OPENPCDET_ROOT}" fetch origin
    git -C "${OPENPCDET_ROOT}" checkout "${PINNED_COMMIT}"
  else
    log "OpenPCDet already at ${PINNED_COMMIT}"
  fi
else
  log "dry-run: would ensure OpenPCDet is at ${PINNED_COMMIT}"
fi

# --- venv + wheels ---------------------------------------------------------

# A venv created while ensurepip was missing has bin/python but no pip.
if [[ -x "${PCDET_VENV}/bin/python" ]] && ! "${PCDET_VENV}/bin/python" -m pip --version >/dev/null 2>&1; then
  log "removing broken venv ${PCDET_VENV} (no pip)"
  run rm -rf "${PCDET_VENV}"
fi
if [[ ! -x "${PCDET_VENV}/bin/python" ]]; then
  log "creating venv ${PCDET_VENV}"
  run mkdir -p "$(dirname "${PCDET_VENV}")"
  run "${PYTHON_BIN}" -m venv "${PCDET_VENV}"
else
  log "reusing venv ${PCDET_VENV}"
fi

VENV_PY="${PCDET_VENV}/bin/python"
VENV_PIP=("${VENV_PY}" -m pip)

run "${VENV_PIP[@]}" install -U pip wheel

# Torch: install only if the pin is missing.
need_torch=1
if [[ "${DRY_RUN}" -eq 0 ]]; then
  if "${VENV_PY}" -c 'import torch,sys; sys.exit(0 if torch.__version__.startswith("2.4.1") and "+cu121" in torch.__version__ else 1)' 2>/dev/null; then
    need_torch=0
    log "torch already ${TORCH_PIN}+cu121"
  fi
fi
if [[ "${need_torch}" -eq 1 ]]; then
  log "installing torch==${TORCH_PIN} torchvision==${TORCHVISION_PIN} from cu121 index"
  run "${VENV_PIP[@]}" install "torch==${TORCH_PIN}" "torchvision==${TORCHVISION_PIN}" --index-url "${TORCH_INDEX}"
fi

# numpy 1.23.5: OpenPCDet @233f849 still calls np.int (removed in numpy 1.24)
# in BaseBEVBackbone when UPSAMPLE_STRIDES has a value < 1, which the Pillar
# config uses. scikit-image 0.22+ needs numpy>=1.24, so cap it.
# av2 + pandas: pcdet/datasets/__init__.py imports the Argoverse2 dataset
# unconditionally. kornia 0.6.12: av2 pulls kornia 0.8.x, whose
# quaternion_to_rotation_matrix fails torch.jit.script under torch 2.4
# (pcdet argo2 so3.py scripts it at import time); 0.7.3 fails the same way.
# nuscenes-devkit: mini/val iteration and the official DetectionEval.
NUMPY_PIN="numpy==1.23.5"
CONSTRAINTS="$(mktemp)"
echo "${NUMPY_PIN}" > "${CONSTRAINTS}"
log "installing ${NUMPY_PIN} and OpenPCDet Python deps"
run "${VENV_PIP[@]}" install -c "${CONSTRAINTS}" "${NUMPY_PIN}" \
  llvmlite numba tensorboardX easydict pyyaml 'scikit-image<0.22' tqdm \
  SharedArray opencv-python pyquaternion \
  av2 pandas 'kornia==0.6.12' nuscenes-devkit

need_spconv=1
if [[ "${DRY_RUN}" -eq 0 ]]; then
  if "${VENV_PY}" -c 'import spconv,sys; sys.exit(0 if spconv.__version__ == "2.3.8" else 1)' 2>/dev/null; then
    need_spconv=0
    log "spconv already 2.3.8"
  fi
fi
if [[ "${need_spconv}" -eq 1 ]]; then
  log "installing ${SPCONV_PIN} (PyPI wheel, not a source build)"
  run "${VENV_PIP[@]}" install -c "${CONSTRAINTS}" "${SPCONV_PIN}"
fi

need_scatter=1
if [[ "${DRY_RUN}" -eq 0 ]]; then
  if "${VENV_PY}" -c 'import torch_scatter' 2>/dev/null; then
    need_scatter=0
    log "torch_scatter already importable"
  fi
fi
if [[ "${need_scatter}" -eq 1 ]]; then
  log "installing ${SCATTER_PIN} from ${SCATTER_FIND_LINKS}"
  run "${VENV_PIP[@]}" install -c "${CONSTRAINTS}" "${SCATTER_PIN}" -f "${SCATTER_FIND_LINKS}"
fi

# --- OpenPCDet CUDA extensions --------------------------------------------

log "python setup.py develop in ${OPENPCDET_ROOT}"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  (
    cd "${OPENPCDET_ROOT}"
    CUDA_HOME="${CUDA_HOME}" "${VENV_PY}" setup.py develop
  )
else
  log "dry-run: would run setup.py develop with CUDA_HOME=${CUDA_HOME}"
fi

# perception package (stub + wrapper; safe to install without GPU tests)
if [[ -f "${REPO_DIR}/pyproject.toml" ]]; then
  log "pip install -e '${REPO_DIR}[test]'"
  run "${VENV_PIP[@]}" install -c "${CONSTRAINTS}" -e "${REPO_DIR}[test]"
fi

# --- verify (skip the GPU asserts in dry-run) ------------------------------

if [[ "${DRY_RUN}" -eq 1 ]]; then
  log "dry-run complete. No packages were installed."
  exit 0
fi

log "verifying imports"
"${VENV_PY}" - <<'PY'
import sys
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("error: torch is not seeing CUDA", file=sys.stderr)
    sys.exit(2)
print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
cap = torch.cuda.get_device_capability(0)
if cap != (7, 5):
    print(f"warning: expected sm_75 (7, 5), got {cap}", file=sys.stderr)
import spconv
print("spconv", spconv.__version__)
import torch_scatter
print("torch_scatter", torch_scatter.__version__)
import pcdet.datasets  # imports argo2 (av2 + kornia torchscript)
from pcdet.models import build_network
print("pcdet.models.build_network ok", build_network)
from pcdet.ops.iou3d_nms import iou3d_nms_cuda
print("iou3d_nms_cuda ok")
import numpy
assert numpy.__version__ == "1.23.5", numpy.__version__
PY

if [[ -d "${CHECKPOINT_DIR}" && -f "${CHECKPOINT_DIR}/SHA256SUMS" ]]; then
  log "verifying checkpoint SHA256 in ${CHECKPOINT_DIR}"
  (cd "${CHECKPOINT_DIR}" && sha256sum -c SHA256SUMS)
else
  log "no ${CHECKPOINT_DIR}/SHA256SUMS to verify; see CHECKPOINTS.md"
fi

log "done. Activate with: source ${PCDET_VENV}/bin/activate"
log "export OPENPCDET_ROOT=${OPENPCDET_ROOT}"
log "export CHECKPOINT_DIR=${CHECKPOINT_DIR}"
