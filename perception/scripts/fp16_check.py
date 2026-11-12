#!/usr/bin/env python3
"""Compare CenterPointDetector fp16 (autocast) against fp32 on real nuScenes frames.

Reports which tensors are actually fp16 inside the network, whether the
un-hooked autocast path (head outputs left in fp16) runs, and how much the
final boxes move. MINI_VAL frames only.

    python scripts/fp16_check.py --dataroot ~/data/nuscenes --model pillar --n 10 --out results/pillar_fp16_mini
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from perception.constants import MAX_SWEEPS  # noqa: E402
from perception.dump_nuscenes import load_aggregated_lidar_for_sample, sample_tokens_for_split  # noqa: E402


def probe_dtypes(det, points):
    """Run one predict() with hooks that record tensor dtypes per stage."""
    net = det._net
    seen = {}
    hooks = []

    def mod_hook(name, keys):
        def fn(_m, _i, out):
            if isinstance(out, dict):
                for k in keys:
                    if k in out and hasattr(out[k], "dtype"):
                        seen[f"{name}:{k}"] = str(out[k].dtype)
            elif hasattr(out, "dtype"):
                seen[name] = str(out.dtype)
        return fn

    for name, keys in (("vfe", ["pillar_features", "voxel_features"]),
                       ("backbone_3d", ["encoded_spconv_tensor"]),
                       ("map_to_bev_module", ["spatial_features"]),
                       ("backbone_2d", ["spatial_features_2d"])):
        m = getattr(net, name, None)
        if m is not None:
            hooks.append(m.register_forward_hook(mod_hook(name, keys)))
    dh = net.dense_head
    hooks.append(dh.shared_conv.register_forward_hook(mod_hook("dense_head.shared_conv", [])))
    hooks.append(dh.heads_list[0].hm.register_forward_hook(mod_hook("dense_head.heads_list[0].hm (raw conv)", [])))
    out = det.predict(points)
    for h in hooks:
        h.remove()
    enc = getattr(net, "backbone_3d", None)
    return seen, out


def match(a, b, thr=0.3):
    """Greedy nearest-center match of a's boxes (score>=thr) to b's same-label boxes."""
    ka = a["scores"] >= thr
    ab, asc, al = a["boxes"][ka], a["scores"][ka], a["labels"][ka]
    dists, sdiffs, dimd, yawd, unmatched = [], [], [], [], 0
    for box, sc, lb in zip(ab, asc, al):
        cand = np.where(b["labels"] == lb)[0]
        if cand.size == 0:
            unmatched += 1
            continue
        d = np.linalg.norm(b["boxes"][cand, :3] - box[:3], axis=1)
        j = cand[int(np.argmin(d))]
        if d.min() > 0.5:
            unmatched += 1
            continue
        dists.append(float(d.min()))
        sdiffs.append(abs(float(b["scores"][j]) - float(sc)))
        dimd.append(float(np.abs(b["boxes"][j, 3:6] - box[3:6]).max()))
        yd = abs(float(b["boxes"][j, 6] - box[6])) % (2 * np.pi)
        yawd.append(min(yd, 2 * np.pi - yd))
    q = lambda x: {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(np.max(x))} if x else None
    return {"n_ref_boxes": int(ka.sum()), "matched": len(dists), "unmatched_within_0.5m": unmatched,
            "center_dist_m": q(dists), "abs_score_diff": q(sdiffs), "max_abs_dim_diff_m": q(dimd), "abs_yaw_diff_rad": q(yawd)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataroot", type=Path, required=True)
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--eval-set", default="mini_val")
    p.add_argument("--model", default="pillar")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    import torch
    from nuscenes.nuscenes import NuScenes
    from perception import CenterPointDetector

    nusc = NuScenes(version=a.version, dataroot=str(a.dataroot), verbose=False)
    tokens = sample_tokens_for_split(nusc, a.eval_set)[: a.n]
    frames = [load_aggregated_lidar_for_sample(nusc, t, max_sweeps=MAX_SWEEPS)[0] for t in tokens]

    d32 = CenterPointDetector(model=a.model, precision="fp32")
    d16 = CenterPointDetector(model=a.model, precision="fp16")
    report = {"eval_set": a.eval_set, "label": "MINI_VAL", "model": a.model, "n_frames": len(frames),
              "torch": torch.__version__}
    report["dtypes_fp32"], _ = probe_dtypes(d32, frames[0])
    report["dtypes_fp16"], _ = probe_dtypes(d16, frames[0])

    # Un-hooked autocast: what the detector did before the head-cast fix.
    for h in d16._fp16_hooks:
        h.remove()
    try:
        raw = d16.predict(frames[0])
        report["unhooked_autocast"] = {"ran": True, "box_dtype_before_numpy": "see note",
                                       "n_boxes": int(raw["boxes"].shape[0]),
                                       "vs_fp32_frame0": match(d32.predict(frames[0]), raw)}
    except Exception as exc:  # record, do not hide
        report["unhooked_autocast"] = {"ran": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
    d16._install_fp16_head_hooks()

    per = []
    agg = {"n_ref_boxes": 0, "matched": 0, "unmatched_within_0.5m": 0}
    allc, alls = [], []
    for f in frames:
        r32, r16 = d32.predict(f), d16.predict(f)
        m = match(r32, r16)
        per.append({"n32": int(r32["boxes"].shape[0]), "n16": int(r16["boxes"].shape[0]), **m})
        for k in agg:
            agg[k] += m[k]
    report["hooked_fp16_vs_fp32_per_frame"] = per
    report["hooked_fp16_vs_fp32_total"] = agg
    report["box_count_fp32_vs_fp16"] = [sum(x["n32"] for x in per), sum(x["n16"] for x in per)]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"fp16_check_{a.model}_{a.eval_set}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "hooked_fp16_vs_fp32_per_frame"}, indent=2))


if __name__ == "__main__":
    main()
