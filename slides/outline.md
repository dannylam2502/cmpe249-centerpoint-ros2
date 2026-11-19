# Nov 19 talk outline

**Talk:** Real-Time 3D Object Detection for Autonomous Driving Using CenterPoint and ROS 2  
**Course:** CMPE-249, SJSU, Prof. Kaikai Liu (FA26)  
**Slot:** 10 minutes + 5 minutes Q&A, Thursday 19 November 2026, in class  
**Presenter:** Quoc Dung Lam  
**Dry run:** Wednesday 18 November 2026 evening (America/Los_Angeles)

All measured numbers on these slides are **TBD from the Eval workstream**. Do not invent values. Mini results, if shown, must be labeled as mini and must not be presented as OpenPCDet zoo-comparable.

Target: about 10–12 slides, ~10 minutes. Times below sum to 10:00. Have a recorded RViz clip ready if the room cannot support a live demo.

| # | Slide | Time | Purpose |
|---|---|---|---|
| 1 | Title | 0:30 | Author, course, one-line claim |
| 2 | Application and motivation | 1:00 | Why 3D LiDAR detection matters |
| 3 | Landscape | 1:00 | CenterPoint, OpenPCDet, what we are and are not doing |
| 4 | What we did: method | 1:00 | Pillar baseline, voxel (or FP16) comparison, no training |
| 5 | What we did: ROS 2 pipeline | 1:15 | Topic contract and ROS graph |
| 6 | Setup and 8 GB constraint | 0:45 | MSI, RTX 2070, batch 1, WSL2 Humble |
| 7 | Experiments and protocol | 1:00 | Splits, metrics, two compute settings |
| 8 | Results | 1:00 | Accuracy vs latency and system table — all values TBD |
| 9 | Insights and negative results | 1:00 | Failures, fallbacks, what did not work |
| 10 | Demo (live or recorded) | 1:30 | RViz: LiDAR + boxes, pillar and the comparison |
| 11 | Next steps to 2 December | 0:20 | Val eval, paper, video, remaining risks |
| 12 | (backup, not timed) Q&A prep | — | Anticipated questions and honest answers |

---

## Slide 1 — Title (0:30)

- Title of the project
- Author: Quoc Dung Lam, San José State University
- CMPE-249 FA26, Option 1 (apply and evaluate; no training)
- One sentence: a pretrained CenterPoint detector, wrapped as a ROS 2 Humble node, evaluated for accuracy and system cost on nuScenes
- No numbers

**Narration (approx.):** “I am wrapping a pretrained CenterPoint model in ROS 2 and measuring both detection quality and how much time and compute it actually takes on an 8 GB GPU.”

## Slide 2 — Application and motivation (1:00)

- Autonomous driving needs 3D boxes for cars, pedestrians, cyclists, and other road users before tracking, prediction, and planning
- Cameras give appearance but not direct 3D size and position; LiDAR gives range
- Research question: how effectively can a pretrained CenterPoint model provide accurate, timely 3D detections inside a ROS 2 pipeline?
- Use case sketch: nuScenes LiDAR → ROS 2 → CenterPoint → RViz / downstream modules

**Narration:** State the use case in one pass. Do not promise a full Autoware stack.

## Slide 3 — Landscape (1:00)

- CenterPoint (Yin, Zhou, Krähenbühl, CVPR 2021): detect object centers in BEV, then size, yaw, velocity
- Lineage in one line: VoxelNet, SECOND / spconv, PointPillars, then CenterPoint
- OpenPCDet official nuScenes checkpoints (no training in this project)
- Course feedback: vanilla CenterPoint alone is a light wrap; this project adds **one clear comparison**
- Stretch (not the talk’s critical path): Autoware TensorRT, VoxelNeXt

Do not paste official zoo numbers as if they were this project’s results. If a zoo number is shown at all, label it “OpenPCDet README, nuScenes val, not our measurement.”

## Slide 4 — What we did: method (1:00)

- Option 1: official pretrained checkpoints, inference only, batch size 1
- Baseline: OpenPCDet CenterPoint-Pillar (`cbgs_dyn_pp_centerpoint.yaml`)
- Primary comparison: CenterPoint-Voxel (prefer 0.075 m; 0.1 m acceptable)
- Fallback if spconv does not build: same Pillar node, FP32 vs AMP FP16
- Frozen `predict(points) → boxes, scores, labels, velocity` (LiDAR frame, meters / radians)
- Mark the 15 November go/no-go outcome once it exists (voxel vs FP16). Until then: “decision TBD.”

## Slide 5 — What we did: ROS 2 pipeline (1:15)

Show the ROS graph (`paper/figures/ros_graph.pdf` once it exists).

| Direction | Topic | Type |
|---|---|---|
| In | `/lidar/points` | `sensor_msgs/PointCloud2` |
| Out | `/detections` | `vision_msgs/Detection3DArray` |
| Viz | `/detections/markers` | `visualization_msgs/MarkerArray` |
| Diag | `/perception/metrics` | latency |

- Nodes: publisher or `ros2 bag play`, `centerpoint_node` (`model`, `precision`), optional metrics logger, RViz
- One launch file, same bag, same RViz config, variant selected by parameter

## Slide 6 — Setup and the 8 GB constraint (0:45)

- MSI GP65, RTX 2070 8 GB, 32 GB RAM, WSL2 Ubuntu 22.04, ROS 2 Humble, WSLg for RViz
- Inference only; training does not fit and is out of scope
- Practical limits: batch 1, cap max voxels, close Chrome / extra RViz cameras during timing runs
- Second environment: HPC `/data/cmpe249-fa26` if access is confirmed; otherwise a clearly labeled same-machine variant (FP32 vs FP16 and/or Windows vs WSL)

## Slide 7 — Experiments and protocol (1:00)

- Dataset: nuScenes-mini for the demo and for any early table; val (or the largest honest split that can be staged) for the paper
- Always name the split on the slide
- Detection: official nuScenes `DetectionEval` (mAP, NDS, TP errors)
- System: end-to-end and inference-only latency (mean / p50 / p95), CPU %, GPU utilization, GPU memory, host RAM, same protocol on every machine
- In-scope ablations: pillar vs voxel (or FP32 vs FP16); score threshold; maybe 1-sweep vs multi-sweep if the checkpoint expects it

## Slide 8 — Results (1:00)

**No results yet. Every cell is TBD from the Eval workstream.**

Draft table shape (fill later, label the split):

| Variant | Split | mAP (TBD) | NDS (TBD) | Infer. latency mean / p95 (TBD) | Peak VRAM (TBD) |
|---|---|---|---|---|---|
| CenterPoint-Pillar FP32 | mini or val (TBD) | TBD | TBD | TBD | TBD |
| Voxel *or* Pillar FP16 (TBD) | same | TBD | TBD | TBD | TBD |

Also reserve a slot for the accuracy-vs-latency plot (`accuracy_vs_latency.pdf`) and, if space, the system-resource plot. If only mini is ready by the talk, say so in large type.

## Slide 9 — Insights and negative results (1:00)

Be honest. Prefer a real failure over a polished empty slide.

- Planned qualitative examples (Eval workstream; 2–3 frames): distance, class (pedestrian / cyclist vs car), weather or night in mini, misses vs false positives
- Negative / process results worth saying out loud if they happened: spconv build blocked on this driver / WSL; 0.075 weights unavailable; VRAM spike when RViz + browser + voxel ran together; HPC access missing and the fallback used instead
- What was *not* attempted yet (TensorRT / VoxelNeXt) if that is still true

All counts and rates TBD. Do not invent a failure rate.

## Slide 10 — Demo (1:30)

Live if the room allows; otherwise the recorded clip (see `video/storyboard.md` for the later course video; the talk clip can be a shorter excerpt).

- RViz: nuScenes-mini LiDAR and 3D boxes
- Pillar, then the comparison variant, same bag / same viewpoint if possible
- One sentence on what the viewer should notice (for example tighter boxes vs slower, or the same boxes at lower latency) — only after Eval has a number, otherwise describe the pipeline qualitatively

## Slide 11 — Next steps to 2 December (0:20)

- Val (or largest honest split) official eval and frozen figures
- Paper in IEEE conference form, ≤2 min video, README at final quality
- Risks still open: HPC, spconv, 8 GB VRAM, live-demo failure (backup clip)

Thank the audience; stop on time.

## Slide 12 — Q&A prep (not presented; practice in the dry run)

Anticipated questions and the honest stance. Numbers remain TBD until Eval freezes them.

1. **Why CenterPoint if it is a 2021 paper?** It is a strong, official-checkpoint baseline. The contribution is the ROS 2 wrap plus one comparison, not a new detector. Stretch work is after the baseline is solid.
2. **Did you train?** No. Option 1. Official OpenPCDet nuScenes checkpoints only.
3. **Are these numbers comparable to the OpenPCDet zoo?** Only if they were measured on the official val split with the official `DetectionEval`. Mini is labeled mini and is not zoo-comparable.
4. **Why not Autoware / TensorRT on day one?** Stretch. Docker Desktop on the MSI is stale; engine builds are sensitive to Turing (sm_75) and the CUDA 13.3 stack. Not on the critical path for this talk.
5. **Will voxel fit in 8 GB?** Public write-ups suggest it should at batch 1; we will report measured peak VRAM (TBD). If it does not, that is a result, and FP16 is the fallback.
6. **How is velocity published if `Detection3DArray` cannot hold it?** Documented field or a related topic; frozen with the 14 November contract.
7. **What is the second compute environment?** HPC if access is confirmed; otherwise a same-machine variant, described honestly.
8. **What fails?** Point to the failure slide: class, range, and any night/weather frames. Rates TBD.
9. **Can this run on a car?** This is an offline / recorded-LiDAR ROS 2 node on a laptop GPU, not a vehicle integration. Latency TBD will tell us how far it is from a typical 10 Hz LiDAR rate.
10. **Why OpenPCDet instead of the course `ngperception` stack?** Official CenterPoint checkpoints and a documented zoo. `ngperception` is a useful reference; its documented CenterPoint-style numbers come from training, which Option 1 forbids.

If you do not have a measured number, say “we have not measured that yet” and, if useful, the date it is planned.
