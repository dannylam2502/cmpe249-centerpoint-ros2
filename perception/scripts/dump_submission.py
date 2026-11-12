#!/usr/bin/env python3
"""Dump a nuScenes detection submission JSON (and sidecar manifest) for eval.

Examples
--------
Format-only sample (no dataset, no GPU)::

    python scripts/dump_submission.py --format-check \
        --output samples/format_check_submission.json

Real split (needs nuScenes on disk, a detector, and usually CUDA)::

    python scripts/dump_submission.py \
        --dataroot /path/to/nuscenes --version v1.0-mini --eval-set mini_val \
        --detector pillar --ckpt /path/to/ckpt.pth --precision fp32 \
        --cell A1-mini --output /tmp/A1-mini_pillar_fp32_v1.0-mini_mini_val.json

This script will not download nuScenes or accept dataset terms.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from perception.constants import MAX_SWEEPS, OPENPCDET_COMMIT  # noqa: E402
from perception.dump_nuscenes import (  # noqa: E402
    ATTRIBUTE_RULE,
    DEFAULT_SCORE_THRESH,
    MAX_BOXES_PER_SAMPLE,
    assert_valid_manifest,
    build_manifest,
    config_defaults_for_model,
    default_manifest_path,
    dump_split,
    format_check_submission_from_stub,
    inference_git_commit,
    git_dirty,
    machine_info,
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
    p.add_argument("--detector", choices=("stub", "pillar", "voxel", "voxel0075", "voxel01"), default="stub")
    p.add_argument("--ckpt", type=Path, default=None, help="Checkpoint for CenterPointDetector")
    p.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", type=Path, default=None, help="Override yaml path")
    p.add_argument("--openpcdet-root", type=Path, default=None)
    p.add_argument("--nsweeps", type=int, default=MAX_SWEEPS,
                   help=f"Configured MAX_SWEEPS (default {MAX_SWEEPS}). Priors are padded to nsweeps-1.")
    p.add_argument("--score-thresh", type=float, default=DEFAULT_SCORE_THRESH,
                   help=f"Dump score threshold (default {DEFAULT_SCORE_THRESH}); recorded as dump_score_threshold")
    p.add_argument("--max-boxes", type=int, default=MAX_BOXES_PER_SAMPLE)
    p.add_argument("--cell", default=None, help="Experiment matrix cell id, e.g. A1-mini (required for a real dump)")
    p.add_argument("--machine", default=None, help="Hostname override for the machine block")
    p.add_argument("--allow-dirty", action="store_true",
                   help="Dump even if the perception tree has uncommitted changes (recorded as git_dirty: true)")
    p.add_argument("--points", type=Path, default=None,
                   help="Optional .npy used only with --format-check (default: samples/sample_frame.npy)")
    return p.parse_args(argv)


def _detector_model(name: str) -> str:
    if name == "stub":
        return "stub"
    if name in ("voxel", "voxel0075"):
        return "voxel"
    if name == "voxel01":
        return "voxel01"
    return "pillar"


def _build_detector(args: argparse.Namespace):
    if args.detector == "stub":
        from perception import StubDetector
        return StubDetector(model="pillar", precision=args.precision, device="cpu")
    from perception import CenterPointDetector
    model = _detector_model(args.detector)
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
            manifest["machine"] = machine_info(hostname=args.machine)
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

    if args.cell is None:
        print("error: --cell is required for a real dump (matrix_cell_id)", file=sys.stderr)
        return 2

    if args.detector == "voxel01":
        print(
            "error: CenterPointDetector does not wrap voxel01 yet; "
            "only pillar and voxel0075 are supported for inference. "
            "Manifest defaults for voxel01 exist for a future cell.",
            file=sys.stderr,
        )
        return 2

    if args.detector == "stub":
        print(
            "error: a real matrix dump cannot use StubDetector "
            "(checkpoint_sha256 / model would be missing)",
            file=sys.stderr,
        )
        return 2

    dirty = git_dirty()
    if dirty is not False and not args.allow_dirty:
        print(
            f"error: perception tree is not clean (git_dirty={dirty}); commit first "
            "or pass --allow-dirty (recorded in the manifest)",
            file=sys.stderr,
        )
        return 2

    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError:
        print("error: nuscenes-devkit is not installed in this environment", file=sys.stderr)
        return 2

    nusc = NuScenes(version=args.version, dataroot=str(args.dataroot), verbose=True)
    detector = _build_detector(args)
    submission, dump_info = dump_split(
        detector,
        nusc,
        args.eval_set,
        score_thresh=args.score_thresh,
        max_boxes=args.max_boxes,
        max_sweeps=args.nsweeps,
    )

    slug = model_slug(args.detector)
    default_name = f"{args.cell}_{slug}_{args.precision}_{args.version}_{args.eval_set}.json"
    out = args.output or Path(default_name)
    man_path = args.manifest or default_manifest_path(out)

    ckpt = args.ckpt or getattr(detector, "ckpt", None)
    cfg_path = args.config or getattr(detector, "config_path", None)
    defaults = config_defaults_for_model(args.detector)
    machine = machine_info(hostname=args.machine)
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
        git_dirty=dirty,
        dump_score_threshold=args.score_thresh,
        head_score_threshold_override=dump_info["head_score_threshold_override"],
        nsweeps=args.nsweeps,
        n_real_sweeps=dump_info["n_real_sweeps"],
        attribute_rule=ATTRIBUTE_RULE,
        max_boxes_per_sample=args.max_boxes,
        dataset_version=args.version,
        eval_set=args.eval_set,
        split=f"{args.version}/{args.eval_set}",
        machine=machine,
        POINT_CLOUD_RANGE=defaults["POINT_CLOUD_RANGE"],
        voxel_or_pillar_size=defaults["voxel_or_pillar_size"],
        sample_count=len(submission["results"]),
    )
    try:
        assert_valid_manifest(manifest, real=True)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_json(out, submission)
    write_json(man_path, manifest)
    print(f"wrote submission {out} ({len(submission['results'])} samples)")
    print(f"wrote manifest {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
