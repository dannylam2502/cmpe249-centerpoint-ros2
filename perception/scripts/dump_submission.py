#!/usr/bin/env python3
"""Dump a nuScenes detection submission JSON (and sidecar manifest) for eval.

Examples
--------
Format-only sample (no dataset, no GPU)::

    python scripts/dump_submission.py --format-check \\
        --output samples/format_check_submission.json

Real split (needs nuScenes on disk, a detector, and usually CUDA)::

    python scripts/dump_submission.py \\
        --dataroot /path/to/nuscenes --version v1.0-mini --eval-set mini_val \\
        --detector stub --output /tmp/A2-mini_stub_fp32_v1.0-mini_mini_val.json \\
        --cell A2-mini

This script will not download nuScenes or accept dataset terms.
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from perception.constants import MAX_SWEEPS, OPENPCDET_COMMIT  # noqa: E402
from perception.dump_nuscenes import (  # noqa: E402
    DEFAULT_SCORE_THRESH,
    MAX_BOXES_PER_SAMPLE,
    build_manifest,
    config_defaults_for_model,
    default_manifest_path,
    dump_split,
    format_check_submission_from_stub,
    inference_git_commit,
    model_slug,
    sha256_file,
    write_json,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--format-check", action="store_true",
                   help="Write the fake-token format-check sample. Does not need nuScenes or a GPU.")
    p.add_argument("--output", type=Path, default=None,
                   help="Submission JSON path. Default: samples/format_check_submission.json for --format-check.")
    p.add_argument("--manifest", type=Path, default=None, help="Sidecar path (default: <output-stem>.manifest.json)")
    p.add_argument("--dataroot", type=Path, default=None, help="nuScenes root (contains v1.0-mini / v1.0-trainval)")
    p.add_argument("--version", default="v1.0-mini", help="nuScenes version string, e.g. v1.0-mini")
    p.add_argument("--eval-set", default="mini_val", help="Official split name: mini_val, val, ...")
    p.add_argument("--detector", choices=("stub", "pillar", "voxel"), default="stub")
    p.add_argument("--ckpt", type=Path, default=None, help="Checkpoint for CenterPointDetector")
    p.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", type=Path, default=None, help="Override yaml path")
    p.add_argument("--openpcdet-root", type=Path, default=None)
    p.add_argument("--nsweeps", type=int, default=MAX_SWEEPS)
    p.add_argument("--no-pad-sweeps", action="store_true",
                   help="Do not duplicate the last sweep when fewer than nsweeps-1 exist")
    p.add_argument("--score-thresh", type=float, default=DEFAULT_SCORE_THRESH,
                   help=f"Keep boxes with score >= this (default {DEFAULT_SCORE_THRESH})")
    p.add_argument("--max-boxes", type=int, default=MAX_BOXES_PER_SAMPLE)
    p.add_argument("--cell", default=None, help="Experiment matrix cell id, e.g. A2-mini")
    p.add_argument("--machine", default=None, help="Machine label (default: hostname)")
    p.add_argument("--points", type=Path, default=None,
                   help="Optional .npy used only with --format-check (default: samples/sample_frame.npy)")
    return p.parse_args(argv)


def _build_detector(args: argparse.Namespace):
    if args.detector == "stub":
        from perception import StubDetector
        return StubDetector(model="pillar", precision=args.precision, device="cpu")
    from perception import CenterPointDetector
    model = "pillar" if args.detector == "pillar" else "voxel"
    kwargs = dict(model=model, precision=args.precision, device=args.device)
    if args.ckpt is not None:
        kwargs["ckpt"] = args.ckpt
    if args.config is not None:
        kwargs["config_path"] = args.config
    if args.openpcdet_root is not None:
        kwargs["openpcdet_root"] = args.openpcdet_root
    return CenterPointDetector(**kwargs)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.format_check:
        out = args.output or (REPO / "samples" / "format_check_submission.json")
        points = None
        if args.points is not None:
            import numpy as np
            points = np.load(args.points)
        submission, manifest = format_check_submission_from_stub(points=points)
        if args.machine:
            manifest["machine"] = args.machine
        man_path = args.manifest or default_manifest_path(out)
        write_json(out, submission)
        write_json(man_path, manifest)
        print(f"wrote format-check submission {out}")
        print(f"wrote manifest {man_path}")
        print("NOTE: token is fake; DetectionEval will reject it. Expected.")
        return 0

    if args.dataroot is None:
        print("error: --dataroot is required unless --format-check is set", file=sys.stderr)
        print("This script will not download nuScenes or accept dataset terms.", file=sys.stderr)
        return 2

    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError:
        print("error: nuscenes-devkit is not installed in this environment", file=sys.stderr)
        return 2

    nusc = NuScenes(version=args.version, dataroot=str(args.dataroot), verbose=True)
    detector = _build_detector(args)
    submission = dump_split(
        detector,
        nusc,
        args.eval_set,
        score_thresh=args.score_thresh,
        max_boxes=args.max_boxes,
        max_sweeps=args.nsweeps,
        pad_sweeps=not args.no_pad_sweeps,
    )

    slug = model_slug("stub" if args.detector == "stub" else args.detector)
    default_name = f"{args.cell or 'cell'}_{slug}_{args.precision}_{args.version}_{args.eval_set}.json"
    out = args.output or Path(default_name)
    man_path = args.manifest or default_manifest_path(out)

    ckpt = getattr(detector, "ckpt", None)
    cfg_path = getattr(detector, "config_path", None)
    defaults = config_defaults_for_model("stub" if args.detector == "stub" else args.detector)
    manifest = build_manifest(
        format_check_only=False,
        fake=False,
        matrix_cell_id=args.cell,
        detector=args.detector,
        model=slug,
        precision=args.precision,
        config_path=str(cfg_path) if cfg_path else defaults["config_name"],
        checkpoint_path=str(ckpt) if ckpt else None,
        checkpoint_sha256=sha256_file(ckpt) if ckpt else None,
        openpcdet_commit=OPENPCDET_COMMIT,
        inference_git_commit=inference_git_commit(),
        nsweeps=args.nsweeps,
        score_threshold=args.score_thresh,
        max_boxes_per_sample=args.max_boxes,
        pad_sweeps=not args.no_pad_sweeps,
        dataset_version=args.version,
        eval_set=args.eval_set,
        split=f"{args.version}/{args.eval_set}",
        machine=args.machine or platform.node(),
        POINT_CLOUD_RANGE=defaults["POINT_CLOUD_RANGE"],
        voxel_or_pillar_size=defaults["voxel_or_pillar_size"],
        sample_count=len(submission["results"]),
    )
    write_json(out, submission)
    write_json(man_path, manifest)
    print(f"wrote submission {out} ({len(submission['results'])} samples)")
    print(f"wrote manifest {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
