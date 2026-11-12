# Perception prediction-dump format

**To:** Perception / model lead  
**From:** Ricku (evaluation / experiments lead)  
**Date:** Thursday, Nov 12, 2026 (America/Los_Angeles)  
**Target:** first mini dumps Nov 16–17; val later.

Eval scores dumps with official `nuscenes.eval.detection.evaluate.DetectionEval` and config `detection_cvpr_2019`. One JSON file per experiment-matrix cell (see `../EXPERIMENT_MATRIX.md`). Boxes must already be in the **global** frame.

## Official submission JSON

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
6. `attribute_name` must be a legal attribute for that class, or `""`. Classes with attributes (`car`/other vehicles, `pedestrian`, `bicycle`, `motorcycle`) are penalized on mAAE if the attribute is empty. `barrier` and `traffic_cone` have no attributes (`""` only).
   - Vehicles: `vehicle.moving`, `vehicle.parked`, `vehicle.stopped`
   - Pedestrian: `pedestrian.moving`, `pedestrian.standing`, `pedestrian.sitting_lying_down`
   - Cycles: `cycle.with_rider`, `cycle.without_rider`
7. `detection_score` in `[0, 1]`. Keep unfiltered scores if you want eval to sweep thresholds post-hoc (still respect the 500 cap, or provide a pre-cap dump for the threshold ablation).

## Sidecar / filename

Please also give eval, for each dump:

- matrix cell id (`A1`, `A2-mini`, `T3`, …)
- model (`pillar` / `voxel0075` / `voxel01`), precision (`fp32` / `fp16`)
- exact config (score threshold, nsweeps, `POINT_CLOUD_RANGE`, voxel/pillar size, any ablation knobs and subsample seed)
- **SHA256 of the checkpoint file actually loaded**
- git commit of the inference code
- dataset `version` and `eval_set`
- machine and date (America/Los_Angeles)

Suggested name: `{cell}_{model}_{precision}_{version}_{eval_set}.json`.

Do not put checkpoint blobs or nuScenes data in git. Do not hand eval a LiDAR-frame box list and expect the harness to transform it (we can add a helper later if needed; the official evaluator wants global).
