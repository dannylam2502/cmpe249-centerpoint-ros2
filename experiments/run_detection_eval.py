"""Run official nuScenes DetectionEval and write metrics + a run manifest.

Requires nuscenes-devkit and a local dataroot with the requested version
(metadata at minimum). If either is missing, exit with a clear error; do
not invent metrics.

Dummy / harness-test submissions must be passed with --dummy (or already
carry a harness.dummy stamp). Their outputs are labeled DUMMY and must
not be treated as paper results.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python experiments/foo.py` as well as `python -m experiments.foo`.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

from experiments.constants import (
    COMPATIBLE_SPLITS,
    DEFAULT_EVAL_SET,
    DUMMY_CAPTION,
    EVAL_CONFIG_NAME,
    TP_ERROR_PAPER_NAMES,
)
from experiments.manifest import build_manifest, resolve_checkpoint_sha256
from experiments.schemas import (
    SchemaError,
    dummy_mode,
    is_dummy_submission,
    load_dump_manifest,
    load_json,
    unscorable_manifest_reason,
    validate_submission,
)


class EvalBlocked(RuntimeError):
    """Official eval cannot run (missing data, bad split, etc.)."""


def check_split(version: str, eval_set: str) -> None:
    allowed = COMPATIBLE_SPLITS.get(version)
    if allowed is None:
        raise EvalBlocked(
            f"unsupported dataset version {version!r}; "
            f"expected one of {sorted(COMPATIBLE_SPLITS)}"
        )
    if eval_set not in allowed:
        raise EvalBlocked(
            f"eval_set {eval_set!r} is not compatible with {version}. "
            f"Allowed: {sorted(allowed)}. "
            "Never run official val against v1.0-mini or present mini as zoo-comparable."
        )


def find_dataroot_tables(dataroot: str | Path, version: str) -> Path:
    root = Path(dataroot)
    tables = root / version
    if not tables.is_dir():
        raise EvalBlocked(
            f"nuScenes tables for {version} were not found at {tables}. "
            "The official DetectionEval needs at least the metadata JSON "
            f"(e.g. {version}/sample.json, sample_annotation.json, scene.json). "
            "nuScenes-mini is not on this box unless you pass a valid --dataroot. "
            "LiDAR blobs are not required for DetectionEval, but the metadata is."
        )
    for name in ("sample.json", "sample_annotation.json", "scene.json", "category.json"):
        if not (tables / name).is_file():
            raise EvalBlocked(f"missing required metadata file: {tables / name}")
    return tables


def normalize_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    tp_raw = summary.get("tp_errors") or {}
    tp = {TP_ERROR_PAPER_NAMES.get(k, k): v for k, v in tp_raw.items()}
    return {
        "mAP": summary.get("mean_ap"),
        "NDS": summary.get("nd_score"),
        "tp_errors": tp,
        "per_class_ap": summary.get("mean_dist_aps") or {},
        "per_class_tp": summary.get("label_tp_errors") or {},
        "eval_time_s": summary.get("eval_time"),
    }


def run_official_eval(
    *,
    result_path: str | Path,
    dataroot: str | Path,
    version: str,
    eval_set: str,
    output_dir: str | Path,
    eval_config: str = EVAL_CONFIG_NAME,
    verbose: bool = True,
) -> dict[str, Any]:
    check_split(version, eval_set)
    find_dataroot_tables(dataroot, version)

    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval
    from nuscenes.nuscenes import NuScenes

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nusc = NuScenes(version=version, dataroot=str(dataroot), verbose=verbose)
    cfg = config_factory(eval_config)
    evaluator = DetectionEval(
        nusc,
        config=cfg,
        result_path=str(result_path),
        eval_set=eval_set,
        output_dir=str(output_dir),
        verbose=verbose,
    )
    # Official PR/TP curve PNGs are useful later; skip on dummy harness tests
    # so we do not litter deliverable-looking plots. Caller decides render.
    summary = evaluator.main(plot_examples=0, render_curves=False)
    return summary


def write_outputs(
    *,
    output_dir: Path,
    summary: Optional[dict[str, Any]],
    manifest: dict[str, Any],
    dummy: bool,
    blocked_reason: Optional[str] = None,
    refused: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "status": manifest["status"],
        "label": manifest["label"],
        "dummy": dummy,
        "metrics": normalize_metrics(summary) if summary is not None else None,
        "official_metrics_summary": summary,
        "manifest": manifest,
        "blocked_reason": blocked_reason,
    }
    if refused:
        suffix = "_REFUSED"
    elif dummy:
        suffix = "_DUMMY"
    else:
        suffix = ""
    metrics_path = output_dir / f"metrics{suffix}.json"
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    manifest_path = output_dir / f"run_manifest{suffix}.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return metrics_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run official nuScenes DetectionEval and write metrics + manifest."
    )
    parser.add_argument("--result-path", required=True)
    parser.add_argument("--dataroot", required=True)
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--eval-set", default=None, help="Default: mini_val for v1.0-mini, val for v1.0-trainval.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--eval-config", default=EVAL_CONFIG_NAME)
    parser.add_argument("--run-config", default=None, help="Free-form config id, e.g. pillar_fp32.")
    parser.add_argument(
        "--checkpoint-sha256",
        default=None,
        help="64-char hex digest, or a path to the checkpoint file to hash.",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Force DUMMY/harness-test labeling (also auto-detected from submission.harness).",
    )
    parser.add_argument(
        "--dump-manifest",
        default=None,
        help="Perception sidecar manifest (default: <result-stem>.manifest.json beside the JSON).",
    )
    parser.add_argument("--notes", default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    eval_set = args.eval_set or DEFAULT_EVAL_SET.get(args.version)
    if not eval_set:
        print(f"error: could not default eval_set for version {args.version}", file=sys.stderr)
        return 2

    result_path = Path(args.result_path)
    output_dir = Path(args.output_dir)
    errors = validate_submission_from_path(result_path)
    if errors:
        print("error: invalid submission JSON:", file=sys.stderr)
        print("\n".join(f"  - {e}" for e in errors), file=sys.stderr)
        return 2

    submission = load_json(result_path)
    dump_manifest = load_dump_manifest(result_path, args.dump_manifest)
    refuse_reason = unscorable_manifest_reason(dump_manifest)
    dummy = bool(args.dummy or is_dummy_submission(submission))
    if dummy and not args.dummy:
        # Auto-detected; still proceed, but the label is forced.
        pass

    if refuse_reason:
        try:
            checkpoint = resolve_checkpoint_sha256(args.checkpoint_sha256)
        except ValueError:
            checkpoint = None
        eval_manifest = build_manifest(
            version=args.version,
            eval_set=eval_set,
            dataroot=args.dataroot,
            result_path=result_path,
            output_dir=output_dir,
            eval_config=args.eval_config,
            run_config=args.run_config,
            checkpoint_sha256=checkpoint,
            dummy=True,
            dummy_mode="fake_or_format_check",
            status="refused_fake_or_format_check",
            notes=refuse_reason,
        )
        metrics_path = write_outputs(
            output_dir=output_dir,
            summary=None,
            manifest=eval_manifest,
            dummy=True,
            blocked_reason=refuse_reason,
            refused=True,
        )
        print(f"error: {refuse_reason}", file=sys.stderr)
        print(f"wrote refused manifest and null metrics at {metrics_path}")
        return 4

    try:
        checkpoint = resolve_checkpoint_sha256(args.checkpoint_sha256)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    verbose = not args.quiet
    blocked_reason = None
    summary = None
    status = "ok"
    try:
        check_split(args.version, eval_set)
        find_dataroot_tables(args.dataroot, args.version)
        if output_dir.exists() and dummy:
            # Keep dummy artifacts in a clearly named directory when we can.
            pass
        summary = run_official_eval(
            result_path=result_path,
            dataroot=args.dataroot,
            version=args.version,
            eval_set=eval_set,
            output_dir=output_dir,
            eval_config=args.eval_config,
            verbose=verbose,
        )
        if dummy:
            status = "dummy_harness_test"
            # Rename official metrics_summary so it cannot be mistaken for a result.
            official = output_dir / "metrics_summary.json"
            if official.is_file():
                shutil.move(official, output_dir / "metrics_summary_DUMMY.json")
            details = output_dir / "metrics_details.json"
            if details.is_file():
                shutil.move(details, output_dir / "metrics_details_DUMMY.json")
        else:
            status = "ok"
    except EvalBlocked as exc:
        blocked_reason = str(exc)
        status = "blocked"
        print(f"error: official DetectionEval was not run: {exc}", file=sys.stderr)
    except FileNotFoundError as exc:
        blocked_reason = str(exc)
        status = "blocked"
        print(f"error: official DetectionEval was not run: {exc}", file=sys.stderr)

    manifest = build_manifest(
        version=args.version,
        eval_set=eval_set,
        dataroot=args.dataroot,
        result_path=result_path,
        output_dir=output_dir,
        eval_config=args.eval_config,
        run_config=args.run_config,
        checkpoint_sha256=checkpoint,
        dummy=dummy,
        dummy_mode=dummy_mode(submission) if dummy else None,
        status=status,
        notes=args.notes or (DUMMY_CAPTION if dummy else None),
    )
    metrics_path = write_outputs(
        output_dir=output_dir,
        summary=summary,
        manifest=manifest,
        dummy=dummy,
        blocked_reason=blocked_reason,
    )
    if status == "blocked":
        print(f"wrote blocked manifest and empty metrics at {metrics_path}")
        return 3
    print(f"wrote {metrics_path}  status={status}" + (f"  [{DUMMY_CAPTION}]" if dummy else ""))
    return 0


def validate_submission_from_path(path: Path) -> list[str]:
    if not path.is_file():
        return [f"result file does not exist: {path}"]
    try:
        data = load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read submission JSON: {exc}"]
    return validate_submission(data)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SchemaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
