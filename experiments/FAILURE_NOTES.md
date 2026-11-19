# Failure-analysis notes (mini_val)

**Date:** Thursday, Nov 12, 2026 (America/Los_Angeles)  
**Split:** nuScenes v1.0-mini, mini_val (2 scenes, 81 samples). Not comparable to zoo val.  
**Source of GT counts:** official `nuscenes.eval` loaders (`load_gt`, `add_center_dist`) and the same filters as `filter_eval_boxes` in `detection_cvpr_2019`: distance (`class_range`), then boxes with `num_pts == 0` removed, then bicycle/motorcycle centers inside a `static_object.bicycle_rack`. Totals match DetectionEval's printed filter log (4441 → 3785 → 3393 → 3393).  
**Source of predicted counts:** Cap's scored submission JSON for A1-mini, A2-mini, and A4-mini, then the same official filters. Raw JSON class counts equal the pre-filter `load_prediction` counts.  
No estimates. Classes with AP 0.0 in the official eval are explained only by the counts below.

## Ground-truth boxes in mini_val, by class

`class_range` (meters): car/truck/bus/trailer/construction_vehicle 50; pedestrian/motorcycle/bicycle 40; traffic_cone/barrier 30.

| Stage | total | car | truck | bus | trailer | construction_vehicle | pedestrian | motorcycle | bicycle | traffic_cone | barrier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Before any DetectionEval filter | 4441 | 2568 | 124 | 41 | 0 | 0 | 1358 | 259 | 52 | 39 | 0 |
| After range (`class_range`) only | 3785 | 2239 | 95 | 33 | 0 | 0 | 1113 | 224 | 44 | 37 | 0 |
| After range and points (`num_pts != 0`) | 3393 | 1913 | 95 | 33 | 0 | 0 | 1067 | 214 | 36 | 35 | 0 |
| After all official filters (range, points, bike-rack) | 3393 | 1913 | 95 | 33 | 0 | 0 | 1067 | 214 | 36 | 35 | 0 |

Bike-rack filtering did not change the counts (3393 before and after).

## Zero-AP classes: trailer, construction_vehicle, barrier

mini_val has **zero** ground-truth boxes of these three classes at every stage, including before any filter:

| Class | GT before filters | GT after range | GT after range+points | GT after all official filters |
|---|---:|---:|---:|---:|
| trailer | 0 | 0 | 0 | 0 |
| construction_vehicle | 0 | 0 | 0 | 0 |
| barrier | 0 | 0 | 0 | 0 |

AP = 0.0 for these classes is therefore **not** a miss of existing mini_val ground truth: there is no GT to hit. The models still emit many predicted boxes of these classes (false positives on this split, with no GT to score against):

| Model | Stage | trailer | construction_vehicle | barrier | all classes |
|---|---|---:|---:|---:|---:|
| A1-mini pillar FP32 | submission (raw) | 2489 | 3391 | 4096 | 32429 |
| A1-mini pillar FP32 | after official filters | 1413 | 2360 | 2049 | 23444 |
| A2-mini voxel0075 FP32 | submission (raw) | 2333 | 2370 | 3370 | 29146 |
| A2-mini voxel0075 FP32 | after official filters | 1045 | 1444 | 1244 | 19438 |
| A4-mini pillar FP16 | submission (raw) | 2493 | 3399 | 4114 | 32461 |
| A4-mini pillar FP16 | after official filters | 1408 | 2365 | 2057 | 23456 |

Official DetectionEval assigned TP errors of 1.0 (and some NaNs for cone/barrier attributes/velocity) on these classes; that is the evaluator's no-TP default, not a measured localization error against mini_val GT.

## Predicted boxes, all classes (for context)

Raw submission counts:

| Model | car | truck | bus | trailer | construction_vehicle | pedestrian | motorcycle | bicycle | traffic_cone | barrier | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1-mini pillar FP32 | 5995 | 2258 | 754 | 2489 | 3391 | 5176 | 2630 | 4093 | 1547 | 4096 | 32429 |
| A2-mini voxel0075 FP32 | 4897 | 2241 | 598 | 2333 | 2370 | 5204 | 2926 | 3723 | 1484 | 3370 | 29146 |
| A4-mini pillar FP16 | 5993 | 2260 | 756 | 2493 | 3399 | 5181 | 2636 | 4087 | 1542 | 4114 | 32461 |

After official DetectionEval filters:

| Model | car | truck | bus | trailer | construction_vehicle | pedestrian | motorcycle | bicycle | traffic_cone | barrier | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1-mini pillar FP32 | 4876 | 1828 | 245 | 1413 | 2360 | 3973 | 1876 | 3636 | 1188 | 2049 | 23444 |
| A2-mini voxel0075 FP32 | 3988 | 1786 | 162 | 1045 | 1444 | 3782 | 1967 | 3014 | 1006 | 1244 | 19438 |
| A4-mini pillar FP16 | 4882 | 1827 | 249 | 1408 | 2365 | 3978 | 1876 | 3629 | 1185 | 2057 | 23456 |
