# perception

Python inference API for the SJSU CMPE-249 project **Real-Time 3D Object
Detection for Autonomous Driving Using CenterPoint and ROS 2** (Option 1:
apply and evaluate, no training).

This directory is its **own git repo** (`feat/perception`). Checkpoints and
the OpenPCDet checkout live *beside* it, not inside it.

## What you can use today (no GPU)

```bash
python -m pip install -e '.[test]'   # numpy + pytest
python -m pytest
```

```python
import numpy as np
from perception import StubDetector, LABEL_NAMES

points = np.load("samples/sample_frame.npy")          # (N, 5)
out = StubDetector().predict(points)
# out["boxes"]: (M, 9) x,y,z,dx,dy,dz,yaw,vx,vy in the LiDAR frame
# out["scores"], out["labels"] (0-based), out["label_names"]
```

`samples/expected_stub.json` is the frozen stub output for that frame.
`perception.sweeps.load_nuscenes_lidar` aggregates a nuScenes
`LIDAR_TOP *.pcd.bin` plus optional previous sweeps (numpy only).

ROS mapping, velocity (Detection3D has no velocity field), and PointCloud2
layout: **[IO_SPEC.md](IO_SPEC.md)**.

Eval submission JSON (global frame, nuScenes wlh size order): `python scripts/dump_submission.py --format-check` writes `samples/format_check_submission.json`. Real splits: see IO_SPEC.md and `scripts/dump_submission.py --help`. This package will not download nuScenes or accept dataset terms.

## Real CenterPoint (needs the MSI WSL GPU stack)

```python
from perception import CenterPointDetector

det = CenterPointDetector(model="pillar", ckpt=".../cbgs_dyn_pp_centerpoint.pth",
                          precision="fp32", device="cuda")
out = det.predict(points)   # same dict as the stub
```

`model='voxel'` is the 0.075 sparse CenterPoint (needs spconv). See
[SETUP_WSL.md](SETUP_WSL.md), [MODEL_CARD.md](MODEL_CARD.md),
[CHECKPOINTS.md](CHECKPOINTS.md), and [GO_NO_GO.md](GO_NO_GO.md).

Install on WSL (after Ubuntu + CUDA toolkit exist, not before):
`scripts/install_wsl.sh`. Do not run that script on a CPU-only machine.

## Layout

```
perception/                 # import package
  constants.py              # frozen box / class convention
  stub.py                   # StubDetector
  sweeps.py                 # nuScenes .pcd.bin + sweep helper
  detector.py               # CenterPointDetector (lazy OpenPCDet import)
  configs/                  # copies of the official yaml
samples/                    # sample_frame.npy, expected_stub.json
tests/
scripts/install_wsl.sh
```

OpenPCDet pin: `233f849829b6ac19afb8af8837a0246890908755`.
This box's default checkout path: `../third_party/OpenPCDet`.
Default weights: `../checkpoints/`. Override with `OPENPCDET_ROOT` and
`CHECKPOINT_DIR`.
