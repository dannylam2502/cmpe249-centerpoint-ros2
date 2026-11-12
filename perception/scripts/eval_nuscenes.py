#!/usr/bin/env python3
"""Run the official nuScenes DetectionEval (detection_cvpr_2019) on a submission JSON.

    python scripts/eval_nuscenes.py --result sub.json --dataroot /mnt/d/datasets/nuscenes \
        --version v1.0-mini --eval-set mini_val --out results/x/eval
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--dataroot", type=Path, required=True)
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--eval-set", default="mini_val")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from nuscenes import NuScenes
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval

    nusc = NuScenes(version=a.version, dataroot=str(a.dataroot), verbose=False)
    a.out.mkdir(parents=True, exist_ok=True)
    ev = DetectionEval(nusc, config=config_factory("detection_cvpr_2019"), result_path=str(a.result),
                       eval_set=a.eval_set, output_dir=str(a.out), verbose=True)
    metrics = ev.main(plot_examples=0, render_curves=False)
    summary = {"eval_set": a.eval_set, "dataset_version": a.version, "config": "detection_cvpr_2019",
               "mAP": metrics["mean_ap"], "NDS": metrics["nd_score"],
               "tp_errors": metrics["tp_errors"], "mean_dist_aps": metrics["mean_dist_aps"],
               "label": f"{a.eval_set.upper()} ({a.version}) — not comparable to full val"}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
