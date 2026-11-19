#!/bin/bash
# Real CenterPoint-Voxel0075 FP32 bring-up on the MSI (needs the 2070).
# Source Humble + this workspace, run the detector under the pcdet venv,
# and use Cap's perception tree (read-only) — never ros2_ws/third_party/perception.
#
# Do not start this while Cap is using the GPU for evals.
set -euo pipefail

WS="${ROS2_WS:-$HOME/cmpe249/ros2_ws}"
PCDET_PY="${PCDET_PY:-$HOME/.venvs/pcdet/bin/python}"
# Official Nov 17 MSI logged run msi_voxel0075_fp32_20261117T2030 used this
# /mnt/d checkpoint (launch_cmd + run record). SHA-256 from that run record.
CKPT="${CKPT:-/mnt/d/cmpe249/checkpoints/cbgs_voxel0075_res3d_centerpoint.pth}"
CFG="${CFG:-$HOME/cmpe249/perception/perception/configs/cbgs_voxel0075_res3d_centerpoint.yaml}"
DATA="${DATA:-$HOME/data/nuscenes}"
# SHA-256 of /mnt/d/cmpe249/checkpoints/cbgs_voxel0075_res3d_centerpoint.pth
SHA="${SHA:-147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182}"
OUT="${OUT:-$WS/logs}"
RUN_ID="${RUN_ID:-msi_voxel0075_fp32}"
PERCEPTION_ROOT="${PERCEPTION_ROOT:-$HOME/cmpe249/perception}"
if [ -d "$PERCEPTION_ROOT/.git" ]; then
  PERCEPTION_SHA=$(git -C "$PERCEPTION_ROOT" rev-parse HEAD)
  PERCEPTION_DIRTY=$(git -C "$PERCEPTION_ROOT" status --porcelain)
else
  PERCEPTION_SHA="unknown"
  PERCEPTION_DIRTY=""
fi
if [ -n "$PERCEPTION_DIRTY" ]; then
  PERCEPTION_NOTE="perception_git=$PERCEPTION_SHA (dirty, imported in place read-only)"
else
  PERCEPTION_NOTE="perception_git=$PERCEPTION_SHA (clean, imported in place read-only)"
fi
NOTES="${NOTES:-$PERCEPTION_NOTE}"

if [ ! -x "$PCDET_PY" ]; then
  echo "pcdet venv python not found: $PCDET_PY" >&2
  exit 1
fi
if [ ! -f "$CKPT" ]; then
  echo "checkpoint not found: $CKPT" >&2
  exit 1
fi
if [ ! -f "$CFG" ]; then
  echo "cfg not found: $CFG" >&2
  exit 1
fi
got=$(sha256sum "$CKPT" | awk '{print $1}')
if [ "$got" != "$SHA" ]; then
  echo "SHA256 mismatch for $CKPT" >&2
  echo "  got:      $got" >&2
  echo "  expected: $SHA" >&2
  exit 1
fi

set +u
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
set -u

# Drop the temporary third_party perception copy if a previous shell added it.
if [ -n "${PYTHONPATH:-}" ]; then
  PYTHONPATH=$(printf '%s\n' "$PYTHONPATH" | tr ':' '\n' | grep -v '/ros2_ws/third_party/perception' | paste -sd: -)
  export PYTHONPATH
fi

echo "perception $PERCEPTION_NOTE"
mkdir -p "$OUT"
cd "$WS"

exec ros2 launch cmpe249_bringup centerpoint.launch.py \
  data_root:="$DATA" \
  model:=voxel \
  eval_model:=voxel0075 \
  precision:=fp32 \
  device:=cuda \
  force_stub:=false \
  allow_stub:=false \
  fail_soft:=false \
  allow_synthetic:=false \
  keyframes_only:=true \
  rate:=2.0 \
  nsweeps:=10 \
  ckpt_voxel0075:="$CKPT" \
  cfg_voxel0075:="$CFG" \
  checkpoint_sha256:="$SHA" \
  detector_python:="$PCDET_PY" \
  perception_module:=perception \
  rviz:=true \
  metrics_logger:=true \
  warmup_frames:=10 \
  sample_hz:=10.0 \
  machine_id:=msi-gp65 \
  resource_scope:=wsl_vm \
  run_id:="$RUN_ID" \
  output_dir:="$OUT" \
  notes:="$NOTES"
