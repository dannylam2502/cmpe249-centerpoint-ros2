# Perception prediction-dump format

**To:** Perception / model lead (Cap)  
**From:** Ricku (evaluation / experiments lead)  
**Date:** Thursday, Nov 12, 2026 (America/Los_Angeles)  
**Updated:** same day, after the format-check sample on `feat/perception`  
**Target:** first mini dumps Nov 16–17; val later.

Eval scores dumps with official `nuscenes.eval.detection.evaluate.DetectionEval` and config `detection_cvpr_2019`. One JSON file per experiment-matrix cell (see `../EXPERIMENT_MATRIX.md`). Boxes must already be in the **global** frame.

## Official submission JSON

The submission file may contain **only** the two official top-level keys, `meta` and `results`. **No extra top-level keys** (`harness`, `fake`, `format_check_only`, comments, etc.). Fake / format-check / test flags live **only** in the sidecar manifest (§ Manifest).

```json
{
  "meta": {
    "use_camera": false,
    "use_lidar": true,
    "use_radar": false,
    "use_map": false,
    "use_external": false
  },
  "results": {
    "<sample_token>": [
      {
        "sample_token": "<sample_token>",
        "translation": [0.0, 0.0, 0.0],
        "size": [1.0, 1.0, 1.0],
        "rotation": [1.0, 0.0, 0.0, 0.0],
        "velocity": [0.0, 0.0],
        "detection_name": "car",
        "detection_score": 0.0,
        "attribute_name": "vehicle.parked"
      }
    ]
  }
}
```

The numeric values above are a **shape** illustration (zeros / identity), not a measured or dummy result. Do not copy them into a dump and call it a run.

## Rules

1. **Every** sample token in the eval set has a key in `results`. An empty list is allowed; a missing key is not.
2. At most **500** boxes per sample (official cap). If you threshold, say so in the sidecar manifest.
3. `translation` is the box center in the **global** frame, meters. `size` is `[width, length, height]` (nuScenes wlh), meters. `rotation` is a unit quaternion `[w, x, y, z]` in the global frame.
4. `velocity` is global `[vx, vy]` in m/s. If the checkpoint does not predict velocity, write `[0.0, 0.0]` and say so — mAVE (and NDS) will be penalized; eval will not invent a velocity.
5. `detection_name` is one of: `car`, `truck`, `bus`, `trailer`, `construction_vehicle`, `pedestrian`, `motorcycle`, `bicycle`, `traffic_cone`, `barrier`.
6. `attribute_name` must be a legal attribute for that class, or `""`. `barrier` and `traffic_cone` have no attributes (`""` only).
   - Vehicles: `vehicle.moving`, `vehicle.parked`, `vehicle.stopped`
   - Pedestrian: `pedestrian.moving`, `pedestrian.standing`, `pedestrian.sitting_lying_down`
   - Cycles: `cycle.with_rider`, `cycle.without_rider`
   - **Assignment rule (agreed):** follow OpenPCDet's speed rule in `pcdet/datasets/nuscenes/nuscenes_utils.py` (`transform_det_annos_to_nusc_annos`): if `hypot(vx, vy) > 0.2` m/s, use `vehicle.moving` / `cycle.with_rider` (and the file's fallbacks otherwise). The sidecar manifest must record this, e.g. `"attribute_rule": "openpcdet_speed_0.2"`.
7. `detection_score` in `[0, 1]`. Keep unfiltered scores if you want eval to sweep thresholds post-hoc (still respect the 500 cap, or provide a pre-cap dump for the threshold ablation).
8. The **effective dump score threshold is 0.05** unless a matrix ablation says otherwise. Record it as `dump_score_threshold`. If the CenterPoint head uses a different score / NMS threshold, record that separately as `head_score_threshold_override` (do not collapse the two into one field).
9. **Sweeps.** At inference / dump time, sweep handling must match OpenPCDet's own nuScenes eval-time loader:
   - Info generation (`nuscenes_utils.py` `fill_trainval_infos`) always stores exactly `MAX_SWEEPS - 1` prior sweeps. If a sample has fewer real previous `sample_data` frames, it **pads by repeating**: the keyframe itself when there are no prev sweeps yet, otherwise the last real sweep (`sweeps.append(sweeps[-1])`).
   - Load time (`NuScenesDataset.get_lidar_with_sweeps`) then does `np.random.choice(..., replace=False)` over that already-padded list. It does not sample with replacement and does not silently use a shorter list.
   - The manifest must record the configured `nsweeps` / `MAX_SWEEPS`, and **the actual number of real (non-padded) prior sweeps per sample** when that is available (a count, a list, or a path to a per-sample log).

## Manifest (sidecar)

Path: `<submission_stem>.manifest.json` beside the submission (e.g. `A1_pillar_fp32_v1.0-mini_mini_val.manifest.json`).

Suggested submission name: `{cell}_{model}_{precision}_{version}_{eval_set}.json`.

Required on a **real** matrix dump (null is only acceptable on an explicitly fake / format-check sidecar):

| Field | Meaning |
|---|---|
| `matrix_cell_id` | `A1`, `A2-mini`, `T3`, … |
| `model` | `pillar` / `voxel0075` / `voxel01` (Cap's dump CLI currently rejects `voxel01` until its wrapper exists) |
| `precision` | `fp32` / `fp16` |
| `config_path` | OpenPCDet yaml actually used |
| `checkpoint_sha256` | SHA-256 of the weight file actually loaded |
| `openpcdet_commit` | Full hash of the OpenPCDet tree |
| `inference_git_commit` | Full hash of the inference code |
| `dump_score_threshold` | Effective threshold applied when writing the dump (**0.05** unless an ablation says otherwise) |
| `head_score_threshold_override` | Object `{original, set_to}`, always written when a real CenterPoint head is used; `null` only for stub or format-check dumps (per Cap, feat/perception @ c4da4a3). Always include the key |
| `nsweeps` | Configured `MAX_SWEEPS` |
| `n_real_sweeps` or per-sample log | Actual real (non-padded) prior sweeps, if available |
| `attribute_rule` | `"openpcdet_speed_0.2"` |
| `POINT_CLOUD_RANGE` | Exact range used |
| `voxel_or_pillar_size` | Exact size used |
| `dataset_version` + `eval_set` | e.g. `v1.0-mini` / `mini_val` |
| `machine` | Hostname (and GPU name when known) |
| `timestamp_america_los_angeles` | Date/time in America/Los_Angeles |
| `fake` / `format_check_only` | Booleans, **false** on a real dump; **true only on a format-check sample** |

The eval harness **refuses to score** (no DetectionEval, metrics are `null`, exit 4) any dump whose sidecar has `fake`, `format_check_only`, or `format_check` set to true. That is the correct path for a format-check sample, including one with a synthetic token such as `FAKE_TOKEN_FORMAT_CHECK_ONLY`.

Do not put checkpoint blobs or nuScenes data in git. Do not hand eval a LiDAR-frame box list and expect the harness to transform it (we can add a helper later if needed; the official evaluator wants global).
