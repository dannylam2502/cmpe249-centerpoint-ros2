#!/usr/bin/env python3
"""Per-frame latency + VRAM benchmark of CenterPointDetector over a nuScenes split.

Times, per sample (batch 1):
  load_ms     keyframe + (MAX_SWEEPS-1) padded sweeps read and aggregated (disk + numpy)
  prep_ms     DatasetTemplate.prepare_data + collate + host->device copy
  forward_ms  net.forward (torch.cuda.synchronize before and after)
  post_ms     pred dict -> numpy (device->host)
  total_ms    prep + forward + post  (model latency; excludes disk load)
  e2e_ms      load + total

Example::

    python scripts/bench_mini.py --dataroot /mnt/d/datasets/nuscenes \
        --model pillar --precision fp32 --out results/pillar_fp32_mini
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from perception.constants import LABEL_NAMES, MAX_SWEEPS  # noqa: E402
from perception.dump_nuscenes import (  # noqa: E402
    load_aggregated_lidar_for_sample,
    machine_info,
    sample_tokens_for_split,
    sha256_file,
)


class SmiPoller(threading.Thread):
    def __init__(self, period=0.05):
        super().__init__(daemon=True)
        self.period = period
        self.peak = 0
        self.samples = 0
        self.sm_clocks = []
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used,clocks.sm", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip().splitlines()[0]
                mem, clk = [int(x.strip()) for x in out.split(",")]
                self.peak = max(self.peak, mem)
                self.sm_clocks.append(clk)
                self.samples += 1
            except Exception:
                pass
            time.sleep(self.period)

    def stop(self):
        self._halt.set()


def smi_used_mib() -> int | None:
    try:
        return int(subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0])
    except Exception:
        return None


def stats(xs):
    a = np.asarray(xs, dtype=np.float64)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max()),
            "n": int(a.size)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataroot", type=Path, required=True)
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--eval-set", default="mini_val")
    p.add_argument("--model", choices=("pillar", "voxel"), default="pillar")
    p.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--nsweeps", type=int, default=MAX_SWEEPS)
    p.add_argument("--warmup", type=int, default=10, help="extra forwards on the first sample, not timed")
    p.add_argument("--limit", type=int, default=0, help="only the first N samples (0 = all)")
    p.add_argument("--preload", action="store_true",
                   help="load every sample's aggregated points into RAM first, then time model "
                        "calls back-to-back (isolates GPU latency from slow /mnt/d reads)")
    p.add_argument("--sanity-score", type=float, default=0.3)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    import torch
    from nuscenes.nuscenes import NuScenes
    from perception import CenterPointDetector

    a.out.mkdir(parents=True, exist_ok=True)
    smi_base = smi_used_mib()
    poller = SmiPoller()
    poller.start()

    nusc = NuScenes(version=a.version, dataroot=str(a.dataroot), verbose=False)
    tokens = sample_tokens_for_split(nusc, a.eval_set)
    if a.limit:
        tokens = tokens[: a.limit]

    t0 = time.perf_counter()
    kw = dict(model=a.model, precision=a.precision, device="cuda")
    if a.ckpt:
        kw["ckpt"] = a.ckpt
    det = CenterPointDetector(**kw)
    torch.cuda.synchronize()
    load_model_s = time.perf_counter() - t0
    mem_after_load = torch.cuda.memory_allocated()

    use_amp = a.precision == "fp16"

    def run_one(points):
        torch.cuda.synchronize(); t1 = time.perf_counter()
        batch = det._prepare_batch(points)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        with torch.no_grad():
            if use_amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    pred_dicts, _ = det._net.forward(batch)
            else:
                pred_dicts, _ = det._net.forward(batch)
        torch.cuda.synchronize(); t3 = time.perf_counter()
        pd = pred_dicts[0]
        boxes = pd["pred_boxes"].float().cpu().numpy()
        scores = pd["pred_scores"].float().cpu().numpy()
        labels = pd["pred_labels"].cpu().numpy().astype(np.int64) - 1
        t4 = time.perf_counter()
        return boxes, scores, labels, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3

    # warmup on the first sample
    pts0, *_ = load_aggregated_lidar_for_sample(nusc, tokens[0], max_sweeps=a.nsweeps)
    for _ in range(a.warmup):
        run_one(pts0)
    torch.cuda.reset_peak_memory_stats()

    cache = {}
    if a.preload:
        for tok in tokens:
            tl0 = time.perf_counter()
            pts, _, _, n_real = load_aggregated_lidar_for_sample(nusc, tok, max_sweeps=a.nsweeps)
            cache[tok] = (pts, n_real, (time.perf_counter() - tl0) * 1e3)
        # re-warm after the long CPU-only preload so clocks ramp back up
        for _ in range(a.warmup):
            run_one(pts0)
        torch.cuda.reset_peak_memory_stats()

    rows = []
    cls_counts = {n: 0 for n in LABEL_NAMES}
    car_dims = []
    all_finite = True
    for i, tok in enumerate(tokens):
        if a.preload:
            pts, n_real, load_ms = cache[tok]
        else:
            tl0 = time.perf_counter()
            pts, _, _, n_real = load_aggregated_lidar_for_sample(nusc, tok, max_sweeps=a.nsweeps)
            load_ms = (time.perf_counter() - tl0) * 1e3
        boxes, scores, labels, prep, fwd, post = run_one(pts)
        all_finite &= bool(np.isfinite(boxes).all() and np.isfinite(scores).all())
        keep = scores >= a.sanity_score
        for l in labels[keep]:
            cls_counts[LABEL_NAMES[int(l)]] += 1
        car = keep & (labels == 0)
        car_dims.extend(boxes[car, 3:6].tolist())
        rows.append({"i": i, "token": tok, "n_points": int(pts.shape[0]), "n_real_sweeps": int(n_real),
                     "n_boxes": int(boxes.shape[0]), f"n_boxes_ge_{a.sanity_score}": int(keep.sum()),
                     "load_ms": load_ms, "prep_ms": prep, "forward_ms": fwd, "post_ms": post,
                     "total_ms": prep + fwd + post, "e2e_ms": load_ms + prep + fwd + post})
        if i % 10 == 0:
            print(f"[{i}/{len(tokens)}] pts={pts.shape[0]} boxes={boxes.shape[0]} "
                  f"fwd={fwd:.1f}ms total={prep+fwd+post:.1f}ms load={load_ms:.1f}ms", flush=True)

    peak_alloc = torch.cuda.max_memory_allocated()
    peak_res = torch.cuda.max_memory_reserved()
    poller.stop(); poller.join(timeout=2)

    cd = np.asarray(car_dims) if car_dims else np.zeros((0, 3))
    summary = {
        "model": a.model, "precision": a.precision, "batch": 1, "preload": a.preload,
        "e2e_note": "with --preload, load_ms is measured during preload, not between model calls",
        "config_path": str(det.config_path), "checkpoint": str(det.ckpt),
        "checkpoint_sha256": sha256_file(det.ckpt),
        "dataset_version": a.version, "eval_set": a.eval_set, "n_samples": len(tokens),
        "nsweeps": a.nsweeps, "warmup_forwards_on_first_sample": a.warmup,
        "model_load_s": load_model_s,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
        "latency_ms": {k: stats([r[k] for r in rows]) for k in
                       ("load_ms", "prep_ms", "forward_ms", "post_ms", "total_ms", "e2e_ms")},
        "n_points": stats([r["n_points"] for r in rows]),
        "vram": {
            "weights_allocated_MiB_after_load": mem_after_load / 2**20,
            "torch_max_memory_allocated_MiB": peak_alloc / 2**20,
            "torch_max_memory_reserved_MiB": peak_res / 2**20,
            "nvidia_smi_baseline_used_MiB_before_load": smi_base,
            "nvidia_smi_peak_used_MiB_during_run": poller.peak,
            "nvidia_smi_polls": poller.samples,
            "nvidia_smi_sm_clock_MHz": stats(poller.sm_clocks) if poller.sm_clocks else None,
            "note": "torch peaks reset after warmup; include weights. nvidia-smi is whole-GPU (desktop + this process).",
        },
        "sanity": {
            "score_threshold": a.sanity_score,
            "class_counts": cls_counts,
            "all_finite": all_finite,
            "car_count": int(cd.shape[0]),
            "car_dx_dy_dz_median": cd.mean(0).tolist() if False else (np.median(cd, 0).tolist() if cd.size else None),
            "car_dx_range": [float(cd[:, 0].min()), float(cd[:, 0].max())] if cd.size else None,
            "car_dz_range": [float(cd[:, 2].min()), float(cd[:, 2].max())] if cd.size else None,
            "frames_with_zero_boxes_ge_thresh": int(sum(1 for r in rows if r[f"n_boxes_ge_{a.sanity_score}"] == 0)),
        },
        "machine": machine_info(),
        "command": " ".join(sys.argv),
    }
    tag = f"{a.model}_{a.precision}_{a.eval_set}" + ("_preload" if a.preload else "")
    (a.out / f"timing_{tag}.json").write_text(json.dumps(summary, indent=2))
    with (a.out / f"timing_{tag}_per_frame.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
