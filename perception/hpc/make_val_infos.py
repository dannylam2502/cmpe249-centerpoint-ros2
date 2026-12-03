#!/usr/bin/env python3
"""Write OpenPCDet's nuscenes_infos_10sweeps_val.pkl for v1.0-trainval val only.

Same code as OpenPCDet@233f849 create_nuscenes_info (it calls that commit's
nuscenes_utils.fill_trainval_infos), but it walks only the 150 val scenes
(6019 samples) instead of all 34149, and skips the train infos and the GT
database, which only training needs. nuscenes_utils.py is loaded by file path,
so the compiled CUDA ops are not needed and this can run while they build.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import socket
import sys
import time
from pathlib import Path


class _ValOnly:
    """NuScenes proxy whose .sample lists only val-scene samples."""

    def __init__(self, nusc, samples):
        self._nusc = nusc
        self.sample = samples

    def __getattr__(self, name):
        return getattr(self._nusc, name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--opcd", type=Path, required=True, help="OpenPCDet checkout (233f849)")
    p.add_argument("--root", type=Path, required=True,
                   help="OpenPCDet nuScenes root, i.e. OpenPCDet/data/nuscenes/v1.0-trainval")
    p.add_argument("--max-sweeps", type=int, default=10)
    p.add_argument("--expected", type=int, default=6019)
    a = p.parse_args()

    t0 = time.time()
    utils_py = a.opcd / "pcdet/datasets/nuscenes/nuscenes_utils.py"
    spec = importlib.util.spec_from_file_location("pcdet_nuscenes_utils", utils_py)
    nu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nu)

    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils import splits

    root = a.root  # keep the symlinked path: infos store paths relative to it
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(root), verbose=True)
    t_load = time.time() - t0
    available = nu.get_available_scenes(nusc)
    name2tok = {s["name"]: s["token"] for s in available}
    missing = [n for n in splits.val if n not in name2tok]
    if missing:
        print(f"error: {len(missing)} val scenes have no LIDAR_TOP file, e.g. {missing[:3]}", file=sys.stderr)
        return 2
    val_tokens = {name2tok[n] for n in splits.val}
    samples = [s for s in nusc.sample if s["scene_token"] in val_tokens]
    print(f"val scenes {len(val_tokens)}, val samples {len(samples)}")

    train, val = nu.fill_trainval_infos(
        data_path=root, nusc=_ValOnly(nusc, samples), train_scenes=set(),
        val_scenes=val_tokens, test=False, max_sweeps=a.max_sweeps, with_cam=False,
    )
    assert not train, "train infos should be empty"
    if len(val) != a.expected:
        print(f"error: {len(val)} val infos, expected {a.expected}", file=sys.stderr)
        return 2

    out = root / f"nuscenes_infos_{a.max_sweeps}sweeps_val.pkl"
    tmp = out.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(val, f)
    os.replace(tmp, out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    meta = {
        "file": str(out), "sha256": sha, "n_val_infos": len(val), "max_sweeps": a.max_sweeps,
        "version": "v1.0-trainval", "split": "val", "openpcdet_utils": str(utils_py),
        "dataroot_resolved": str(root.resolve()), "host": socket.gethostname(),
        "seconds_table_load": round(t_load, 1), "seconds_total": round(time.time() - t0, 1),
        "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (root / "nuscenes_infos_10sweeps_val.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
