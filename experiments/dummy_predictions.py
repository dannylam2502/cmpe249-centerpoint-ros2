"""Generate dummy nuScenes submission JSON for harness tests.

Modes:
  fixture   — synthetic sample tokens, no dataset required. Schema tests only.
  gt_jitter — official-split GT boxes with noise (needs nuScenes on disk).
  random    — random boxes on official-split sample tokens (needs nuScenes).

Flags (dummy / fake / format-check) live only in a sidecar
`*.manifest.json`. The submission JSON has only `meta` and `results`.

These outputs are an internal sanity check. They must not be copied into
RESULTS.md or deliverable figures as if they were measurements.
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
import sys
from pathlib import Path
from typing import Any

import numpy as np

from experiments.constants import (
    DETECTION_NAMES,
    DUMMY_CAPTION,
    MAX_BOXES_PER_SAMPLE,
)
from experiments.schemas import assert_valid_submission, dump_manifest_path

OFFICIAL_META = {
    "use_camera": False,
    "use_lidar": True,
    "use_radar": False,
    "use_map": False,
    "use_external": False,
}


def official_meta() -> dict[str, bool]:
    return dict(OFFICIAL_META)


def harness_block(mode: str, seed: int, **extra: Any) -> dict[str, Any]:
    return {
        "dummy": True,
        "label": DUMMY_CAPTION,
        "mode": mode,
        "seed": seed,
        **extra,
    }


def dummy_sidecar_manifest(mode: str, seed: int, **extra: Any) -> dict[str, Any]:
    """Sidecar only. Fixture / synthetic tokens are marked fake so they cannot be scored."""
    fixture = mode == "fixture"
    return {
        "schema": "cmpe249-perception-dump-manifest/v1",
        "fake": fixture,
        "format_check_only": fixture,
        "harness_dummy": True,
        "label": DUMMY_CAPTION,
        "mode": mode,
        "seed": seed,
        **extra,
    }


def _stamp(results: dict[str, list], mode: str, seed: int, **extra: Any) -> dict[str, Any]:
    # `mode`/`seed`/`extra` are recorded on the sidecar, not in this JSON.
    del mode, seed, extra
    return {
        "meta": official_meta(),
        "results": results,
    }


def generate_fixture_submission(
    n_samples: int = 3,
    n_boxes: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    """Schema-valid JSON with synthetic tokens. Not evaluable by DetectionEval."""
    rng = np.random.default_rng(seed)
    results: dict[str, list] = {}
    for i in range(n_samples):
        token = f"dummy_fixture_sample_{i:04d}"
        boxes = []
        for j in range(n_boxes):
            name = DETECTION_NAMES[int(rng.integers(0, len(DETECTION_NAMES)))]
            # Quaternion close to identity; then renormalize. Values are
            # synthetic and labeled DUMMY — not a plausible detector output.
            quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            quat = quat / np.linalg.norm(quat)
            boxes.append(
                {
                    "sample_token": token,
                    "translation": [float(10 * i), float(2 * j), 0.5],
                    "size": [1.8, 4.0, 1.5],
                    "rotation": quat.tolist(),
                    "velocity": [0.0, 0.0],
                    "detection_name": name,
                    "detection_score": 1.0,
                    "attribute_name": _default_attribute(name),
                }
            )
        results[token] = boxes
    return _stamp(
        results,
        "fixture",
        seed,
        n_samples=n_samples,
        n_boxes=n_boxes,
        note="synthetic tokens; not aligned to any nuScenes split",
    )


def generate_gt_jitter_submission(
    nusc: Any,
    eval_set: str,
    seed: int = 0,
    translation_jitter_m: float = 0.25,
    size_jitter_frac: float = 0.05,
    yaw_jitter_rad: float = 0.05,
) -> dict[str, Any]:
    """Jitter GT boxes on an official split. Requires a NuScenes instance."""
    from nuscenes.eval.detection.utils import category_to_detection_name
    from pyquaternion import Quaternion

    rng = np.random.default_rng(seed)
    samples = _samples_in_split(nusc, eval_set)
    results: dict[str, list] = {}
    for sample in samples:
        token = sample["token"]
        boxes = []
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            name = category_to_detection_name(ann["category_name"])
            if name is None:
                continue
            translation = np.array(ann["translation"], dtype=float)
            translation = translation + rng.normal(0.0, translation_jitter_m, size=3)
            size = np.array(ann["size"], dtype=float)
            size = np.clip(size * (1.0 + rng.normal(0.0, size_jitter_frac, size=3)), 0.05, None)
            quat = Quaternion(ann["rotation"])
            quat = Quaternion(axis=[0, 0, 1], radians=float(rng.normal(0.0, yaw_jitter_rad))) * quat
            attr = _attribute_for_ann(nusc, ann, name)
            vel = nusc.box_velocity(ann_token)[:2]
            vel = np.nan_to_num(vel, nan=0.0).tolist()
            boxes.append(
                {
                    "sample_token": token,
                    "translation": translation.tolist(),
                    "size": size.tolist(),
                    "rotation": quat.q.tolist(),
                    "velocity": [float(vel[0]), float(vel[1])],
                    "detection_name": name,
                    "detection_score": 1.0,
                    "attribute_name": attr,
                }
            )
            if len(boxes) >= MAX_BOXES_PER_SAMPLE:
                break
        results[token] = boxes
    return _stamp(
        results,
        "gt_jitter",
        seed,
        eval_set=eval_set,
        version=getattr(nusc, "version", None),
        translation_jitter_m=translation_jitter_m,
        size_jitter_frac=size_jitter_frac,
        yaw_jitter_rad=yaw_jitter_rad,
        n_samples=len(results),
    )


def generate_random_submission(
    nusc: Any,
    eval_set: str,
    seed: int = 0,
    boxes_per_sample: int = 5,
) -> dict[str, Any]:
    """Random boxes on official-split tokens. Requires a NuScenes instance."""
    rng = np.random.default_rng(seed)
    samples = _samples_in_split(nusc, eval_set)
    results: dict[str, list] = {}
    n = min(boxes_per_sample, MAX_BOXES_PER_SAMPLE)
    for sample in samples:
        token = sample["token"]
        boxes = []
        for _ in range(n):
            name = DETECTION_NAMES[int(rng.integers(0, len(DETECTION_NAMES)))]
            quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            boxes.append(
                {
                    "sample_token": token,
                    "translation": rng.uniform(-20.0, 20.0, size=3).tolist(),
                    "size": [1.8, 4.0, 1.5],
                    "rotation": quat.tolist(),
                    "velocity": [0.0, 0.0],
                    "detection_name": name,
                    "detection_score": 1.0,
                    "attribute_name": _default_attribute(name),
                }
            )
        results[token] = boxes
    return _stamp(
        results,
        "random",
        seed,
        eval_set=eval_set,
        version=getattr(nusc, "version", None),
        boxes_per_sample=n,
        n_samples=len(results),
    )


def _samples_in_split(nusc: Any, eval_set: str) -> list[dict[str, Any]]:
    from nuscenes.utils.splits import create_splits_scenes

    splits = create_splits_scenes()
    if eval_set not in splits:
        raise ValueError(f"unknown eval_set {eval_set!r}; known: {sorted(splits)}")
    scene_names = set(splits[eval_set])
    out = []
    for sample in nusc.sample:
        scene = nusc.get("scene", sample["scene_token"])
        if scene["name"] in scene_names:
            out.append(sample)
    if not out:
        raise RuntimeError(f"no samples found for eval_set={eval_set} in {nusc.version}")
    return out


def _default_attribute(name: str) -> str:
    if name in {"barrier", "traffic_cone"}:
        return ""
    if name == "pedestrian":
        return "pedestrian.standing"
    if name in {"bicycle", "motorcycle"}:
        return "cycle.without_rider"
    return "vehicle.parked"


def _attribute_for_ann(nusc: Any, ann: dict[str, Any], name: str) -> str:
    tokens = ann.get("attribute_tokens") or []
    if tokens:
        return nusc.get("attribute", tokens[0])["name"]
    return _default_attribute(name)


def write_submission(
    data: dict[str, Any],
    path: str | Path,
    *,
    sidecar_manifest: dict[str, Any] | None = None,
) -> Path:
    assert_valid_submission(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    if sidecar_manifest is not None:
        man_path = dump_manifest_path(path)
        with open(man_path, "w", encoding="utf-8") as handle:
            json.dump(sidecar_manifest, handle, indent=2)
    return path


def _load_nusc(dataroot: str, version: str) -> Any:
    from nuscenes.nuscenes import NuScenes

    return NuScenes(version=version, dataroot=dataroot, verbose=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Write a DUMMY nuScenes submission JSON for harness tests."
    )
    parser.add_argument(
        "--mode",
        choices=("fixture", "gt_jitter", "random"),
        default="fixture",
    )
    parser.add_argument("--output", required=True, help="Path to write the JSON.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-samples", type=int, default=3, help="fixture only")
    parser.add_argument("--n-boxes", type=int, default=2, help="fixture only")
    parser.add_argument("--boxes-per-sample", type=int, default=5, help="random only")
    parser.add_argument("--dataroot", default=None)
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--eval-set", default="mini_val")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "fixture":
        data = generate_fixture_submission(args.n_samples, args.n_boxes, args.seed)
    else:
        if not args.dataroot:
            print(
                "error: --mode gt_jitter/random requires --dataroot pointing at a "
                "nuScenes dataset (v1.0-mini or v1.0-trainval). This box does not "
                "have nuScenes data unless you pass a path that exists.",
                file=sys.stderr,
            )
            return 2
        if not Path(args.dataroot).is_dir():
            print(f"error: dataroot does not exist: {args.dataroot}", file=sys.stderr)
            return 2
        nusc = _load_nusc(args.dataroot, args.version)
        if args.mode == "gt_jitter":
            data = generate_gt_jitter_submission(nusc, args.eval_set, seed=args.seed)
        else:
            data = generate_random_submission(
                nusc, args.eval_set, seed=args.seed, boxes_per_sample=args.boxes_per_sample
            )
    sidecar = dummy_sidecar_manifest(args.mode, args.seed)
    path = write_submission(data, args.output, sidecar_manifest=sidecar)
    n = sum(len(v) for v in data["results"].values())
    print(
        f"wrote {path}  samples={len(data['results'])} boxes={n}  "
        f"[{DUMMY_CAPTION}] mode={args.mode}  sidecar={dump_manifest_path(path)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
