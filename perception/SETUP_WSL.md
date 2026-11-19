# WSL Ubuntu 22.04 + RTX 2070 (sm_75) setup for OpenPCDet

This is the perception stack only. It assumes the ROS / platform lead has
already installed **WSL2 Ubuntu 22.04** on the MSI, and that `nvidia-smi`
inside WSL sees the RTX 2070. It does **not** install ROS 2, WSL, or the
Windows NVIDIA driver.

The recommended command path is `scripts/install_wsl.sh` (idempotent; do not
run it on a machine without the GPU / nvcc). Pins below were checked on
2026-11-12; each line says whether it was **verified** (a file or PyPI wheel
was fetched or its HTTP metadata was read) or **assumed** (not exercised on
the 2070).

## Recommended pins

| Component | Pin | Status |
|---|---|---|
| Distro | Ubuntu 22.04 LTS (WSL2) | Required by the team plan. Not installed on the MSI as of the Nov 12 audit. |
| Python | **3.10** (Ubuntu 22.04 default) | Use 3.10, not 3.12/3.13. The box that prepared this repo has 3.13; do not copy that venv to WSL. |
| GPU | RTX 2070 8 GB, **sm_75** (Turing) | From the MSI audit. |
| Host driver (Windows) | 610.47, CUDA UMD 13.3 (audit) | A 13.3 driver can run a 12.1 runtime. **Assumed**, not re-checked inside WSL. |
| PyTorch | `torch==2.4.1+cu121`, `torchvision==0.19.1+cu121` | **Verified** 2026-11-12: `https://download.pytorch.org/whl/cu121/torch-2.4.1%2Bcu121-cp310-cp310-linux_x86_64.whl` returned HTTP 200, `Content-Length: 798942091`. Matching torchvision wheel also HTTP 200, 7,073,962 bytes. |
| spconv | `spconv-cu121==2.3.8` | **Verified** on PyPI 2026-11-12: wheel `spconv_cu121-2.3.8-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` is in the 2.3.8 release (76,345,529 bytes). |
| torch-scatter | `torch-scatter==2.1.2+pt24cu121` | **Verified** 2026-11-12: `https://data.pyg.org/whl/torch-2.4.0+cu121.html` lists `torch_scatter-2.1.2+pt24cu121-cp310-cp310-linux_x86_64.whl`. Required by DynPillarVFE. |
| NumPy | `>=1.23,<2` | **Assumed** safer for OpenPCDet / numba at this pin. Not import-tested against this OpenPCDet commit with NumPy 2. |
| OpenPCDet | commit `233f849829b6ac19afb8af8837a0246890908755` | **Verified** by cloning `https://github.com/open-mmlab/OpenPCDet` (shallow) on 2026-11-12. Message: "Merge pull request #1675 from dmund95/fix_multi_gpu_training". Git date `2025-10-08 18:56:40 +0800` (03:56:40 America/Los_Angeles). |
| OpenPCDet build | `python setup.py develop` (needs **nvcc**) | **Not run** on the shared box (no GPU, no nvcc). The official `docs/INSTALL.md` is the procedure. |

## Why this combo, and what was not chosen

- The official OpenPCDet INSTALL.md only claims tests up to PyTorch 1.10 /
  Ubuntu 21.04. We still need a 2026-available wheel set that includes
  **spconv** for the voxel model and **torch-scatter** for the pillar model.
- `spconv-cu121` 2.3.8, `torch` 2.4.1+cu121, and `torch-scatter` pt24cu121
  all publish **cp310 manylinux/linux** wheels. That is the reason for 12.1
  and Python 3.10, not because 12.1 is the driver's native toolkit.
- PyPI also has `spconv-cu118`, `spconv-cu124`, and `spconv-cu126` 2.3.8
  wheels for cp310 (**verified** listing). Those are fallbacks if 12.1 is a
  problem. They were **not** selected as the default.
- The existing Windows venv on the MSI has `torch 2.14.1+cu126`. Latest
  PyPI torch on 2026-11-12 was `2.15.0` and requires Python `>=3.11`.
  **Do not** default to that stack in WSL: ABI compatibility of
  `spconv-cu126==2.3.8` with torch 2.14 / 2.15 is **unverified**, and
  OpenPCDet's CUDA extensions are even less likely to build cleanly
  against a brand-new torch. If someone tries it, say so in the go/no-go
  note; it is not the written plan.
- Building `spconv` from source against CUDA 13.3 is the risk the project
  plan called out. The pip wheel exists, so prefer the wheel. Compiling
  OpenPCDet's own ops (`iou3d_nms`, etc.) still needs a CUDA toolkit with
  **nvcc** and `CUDA_HOME` in the WSL distro. Installing that toolkit is a
  platform step, not something this package does silently.

## Manual steps (or use the script)

```bash
# 0. Preconditions (ROS / platform lead). Abort if any fail:
#    - . /etc/os-release  →  Ubuntu 22.04
#    - python3.10 --version
#    - nvidia-smi         →  RTX 2070
#    - nvcc --version     →  a 12.x toolkit is enough; 12.1 matches the wheels

git clone https://github.com/open-mmlab/OpenPCDet.git third_party/OpenPCDet
git -C third_party/OpenPCDet checkout 233f849829b6ac19afb8af8837a0246890908755

python3.10 -m venv ~/.venvs/pcdet
source ~/.venvs/pcdet/bin/activate
python -m pip install -U pip wheel

python -m pip install torch==2.4.1 torchvision==0.19.1 \
    --index-url https://download.pytorch.org/whl/cu121

python -m pip install 'numpy>=1.23,<2' \
    llvmlite numba tensorboardX easydict pyyaml scikit-image tqdm \
    SharedArray opencv-python pyquaternion

python -m pip install spconv-cu121==2.3.8

python -m pip install torch-scatter==2.1.2 \
    -f https://data.pyg.org/whl/torch-2.4.0+cu121.html

# CUDA extensions (iou3d_nms and friends). Needs nvcc:
cd third_party/OpenPCDet
python setup.py develop

export OPENPCDET_ROOT="$(pwd)"
export CHECKPOINT_DIR="/path/to/cmpe249/checkpoints"  # see CHECKPOINTS.md
cd ../../perception
python -m pip install -e '.[test]'
python -m pytest
```

Confirm after install:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
# expect: 2.4.1+cu121  True  NVIDIA GeForce RTX 2070  (7, 5)
python -c "import spconv; print(spconv.__version__)"
python -c "import torch_scatter; print(torch_scatter.__version__)"
python -c "from pcdet.models import build_network; print('pcdet ok')"
```

Capability `(7, 5)` is sm_75. If torch is CPU-only or capability is wrong, stop
and fix CUDA-in-WSL before touching voxel / spconv.

## Pillar vs voxel dependencies

- **Pillar** (`model='pillar'`): no spconv at inference preprocess
  (`transform_points_to_voxels_placeholder`). Still needs **torch-scatter**
  (DynPillarVFE) and the OpenPCDet **nms_gpu** CUDA extension.
- **Voxel** (`model='voxel'`): needs **spconv** (VoxelResBackBone8x and
  voxelization via `Point2VoxelCPU3d` / cumm). Same nms_gpu extension.

If `python setup.py develop` fails, the real `CenterPointDetector` will not
run. `StubDetector` does not need any of this and is enough for ROS wiring.

## Checkpoints

Do not accept nuScenes dataset terms to get these weights; they are public
model zoos on Google Drive. See [CHECKPOINTS.md](CHECKPOINTS.md) for URLs,
SHA256, and the official-vs-community note on the 0.075 voxel file.

## Verified on the MSI (2026-11-12, America/Los_Angeles)

`scripts/install_wsl.sh --install-build-deps` ran end to end in WSL2
Ubuntu 22.04.5 (driver 610.47 / CUDA UMD 13.3, toolkit 12.6.85 at
`/usr/local/cuda`, RTX 2070 sm_75) and its verify block passed. Full
`pip freeze`: `results/pip_freeze_pcdet_venv_msi.txt` (box copy).

What actually got installed, and what changed from the pins above:

| Component | Installed | Note |
|---|---|---|
| torch / torchvision | 2.4.1+cu121 / 0.19.1+cu121 | As pinned. `torch.cuda.get_arch_list()` includes sm_75. |
| spconv / cumm | spconv-cu121 2.3.8 / cumm-cu121 0.7.11 | As pinned. SubMConv3d + SparseConv3d forward on cuda OK (FP32 and autocast FP16). |
| torch-scatter | 2.1.2+pt24cu121 | As pinned. |
| OpenPCDet ops | built with nvcc 12.6 against torch cu121 | **No change needed.** torch's cpp_extension accepted 12.6 vs 12.1 (same major); it auto-targeted `compute_75/sm_75`. `TORCH_CUDA_ARCH_LIST` was not set. |
| numpy | **1.23.5** (was `>=1.23,<2`) | OpenPCDet @233f849 `BaseBEVBackbone` calls `np.int` (removed in 1.24) when `UPSAMPLE_STRIDES` < 1, and the Pillar config hits that path. |
| scikit-image | **0.21.0** (`<0.22`, new cap) | 0.25 needs numpy>=1.24. |
| av2, pandas | 0.3.6, 2.3.3 (**new**) | `pcdet/datasets/__init__.py` imports the Argoverse2 dataset unconditionally. |
| kornia | **0.6.12** (new pin) | av2 pulls 0.8.x; 0.8.2 and 0.7.3 both fail `torch.jit.script` under torch 2.4 when pcdet's argo2 `so3.py` is imported. |
| nuscenes-devkit | 1.2.0 (**new**) | Split iteration for dumps and official `DetectionEval`. |
| apt | `python3.10-venv`, `ninja-build` | `build-essential` and `python3.10-dev` were already present. |

Script bugs fixed: `import venv` succeeded without `python3.10-venv`
(ensurepip was missing), nvcc was not on PATH for `wsl -- bash script.sh`,
and a pip-less venv from a failed run was reused.

Data layout on the MSI: nuScenes mini + map expansion extracted on D: at
`/mnt/d/datasets/nuscenes` (`samples/ sweeps/ maps/ v1.0-mini/`), symlinked
as `~/cmpe249/third_party/OpenPCDet/data/nuscenes/v1.0-mini`. Checkpoints at
`/mnt/d/cmpe249/checkpoints` (symlinked as `~/cmpe249/checkpoints`), SHA256
verified. Code lives in the Linux fs at `~/cmpe249`. Reading 10-sweep
frames from `/mnt/d` (drvfs) is slow (~1.7 s/frame on a cold read), so
`scripts/bench_mini.py --preload` is the GPU-latency number; copy the data
into the ext4 vhdx only if a live loop needs it.
