# Starter issues

These issues are created by `docs/setup_github.sh` once `gh` is authenticated as Quoc. The remote is already decided: a **private** repo named `cmpe249-centerpoint-ros2` under Quoc’s personal GitHub account. Do not invent extra scope when filing them. The script does not invite collaborators.

Times and due dates are America/Los_Angeles. Each issue has one primary milestone and one or more labels from: `perception`, `ros2`, `eval`, `docs`, `blocked`, `gpu-needed`, `decision`.

The machine-readable blocks (`<!-- issue -->` … `<!-- /issue -->`) are what the setup script parses. Edit this file if titles or bodies should change before the script is run.

## M1 Env & data (due 2026-11-13)

### Decide whether to submit the optional Nov 16 check-in

<!-- issue
title: Decide whether to submit the optional Nov 16 check-in
milestone: M1 Env & data
labels: decision
-->

Quoc Dung Lam is the sole author and the 19 November 2026 presenter. Perception, ROS 2, Eval, and Docs are workstreams, not additional student authors.

Decide whether to submit the optional 16 November progress check-in. If yes, the Docs workstream will package a 1–2 page status plus a screenshot and wait for Quoc’s approval before anyone submits.

<!-- /issue -->

### Create the private GitHub repo, protection, milestones, board, and stub README

<!-- issue
title: Create the private GitHub repo, protection, milestones, board, and stub README
milestone: M1 Env & data
labels: docs
-->

The remote is already decided: a private repo named `cmpe249-centerpoint-ros2` under Quoc’s personal GitHub account. Run `docs/setup_github.sh --owner <QUOC_GITHUB_USERNAME>` only after `gh` is authenticated as that account.

The script creates the private repo, labels, milestones M1–M6, the project board columns, branch protection on `main`, and these starter issues. It does not make commits, does not push, and does not invite collaborators.

The first commit, and all later commits, must come from Quoc’s GitHub account. Keep the repo private until a later explicit decision to go public.

<!-- /issue -->

### Approve installing WSL2 Ubuntu 22.04 (and later Humble / CUDA) on the MSI

<!-- issue
title: Approve installing WSL2 Ubuntu 22.04 (and later Humble / CUDA) on the MSI
milestone: M1 Env & data
labels: decision,ros2
-->

The 12 November 2026 environment audit found WSL2 present but no Ubuntu distro. The plan is Ubuntu 22.04, preferably with the virtual disk on D: (1,195 GB free vs 247 GB on C:).

This issue is the approval gate. Do not start the install until Quoc says yes. A reboot or a Windows/WSL password prompt may be needed at the machine.

Out of scope for this ticket: a heavy Autoware pull, and starting Docker Desktop.

<!-- /issue -->

### Confirm HPC access to /data/cmpe249-fa26

<!-- issue
title: Confirm HPC access to /data/cmpe249-fa26
milestone: M1 Env & data
labels: decision,ros2,eval
-->

Option 1 asks for measurements under different compute environments. If HPC is available, it is the second environment. If it is not, the fallback is MSI FP32 vs FP16 and/or Windows PyTorch vs WSL, clearly labeled as same-machine variants.

Quoc must confirm accounts, Duo/VPN/SSH, and that the class folder is visible, and whether nuScenes is already there.

<!-- /issue -->

### Decide when (if) the private repo becomes public

<!-- issue
title: Decide when (if) the private repo becomes public
milestone: M1 Env & data
labels: decision,docs
-->

Settled: the repo is private, named `cmpe249-centerpoint-ros2`, under Quoc’s personal GitHub account. No collaborator invites.

Still open: when, if at all, it becomes public (no later than the 2 December 2026 deadline requires, and not before Quoc agrees).

<!-- /issue -->

### Request or confirm a nuScenes academic account and accept terms

<!-- issue
title: Request or confirm a nuScenes academic account and accept terms
milestone: M1 Env & data
labels: perception,decision
-->

nuScenes-mini cannot be downloaded until Quoc creates or uses a nuscenes.org academic account and accepts the terms. Credentials do not belong in this repo.

Once terms are accepted, the Perception workstream can start the mini download onto D: or into WSL.

<!-- /issue -->

### Download and stage nuScenes-mini (v1.0-mini) and confirm the on-disk layout

<!-- issue
title: Download and stage nuScenes-mini (v1.0-mini) and confirm the on-disk layout
milestone: M1 Env & data
labels: perception
-->

Depends on accepted nuScenes terms. Stage `v1.0-mini` (~4 GB) in the layout described in the README (prefer D: / WSL). Confirm `samples/`, `sweeps/`, `maps/`, and `v1.0-mini/` metadata are present.

Do not commit dataset files. Full trainval is out of scope for M1.

<!-- /issue -->

### Draft the metrics plan and empty result tables

<!-- issue
title: Draft the metrics plan and empty result tables
milestone: M1 Env & data
labels: eval
-->

Write the planned metrics (official nuScenes DetectionEval: mAP, NDS, TP errors; system table: latency mean/p50/p95, CPU %, GPU utilization, GPU memory, host RAM) and empty tables under `experiments/`.

State in writing that mini and val are reported separately, and that mini numbers are never presented as zoo-comparable. Figure templates can start immediately.

<!-- /issue -->

### Finish Ubuntu 22.04, CUDA in WSL, ROS 2 Humble desktop, and hello-world RViz

<!-- issue
title: Finish Ubuntu 22.04, CUDA in WSL, ROS 2 Humble desktop, and hello-world RViz
milestone: M1 Env & data
labels: ros2,gpu-needed
-->

Depends on install approval. Done when:
- `nvidia-smi` inside WSL sees the RTX 2070
- ROS 2 Humble desktop is installed
- A hello-world RViz window opens (WSLg is already present)

Book GPU time on the shared calendar if the CUDA check will be more than a glance. Do not start a heavy Autoware image pull.

<!-- /issue -->

### Clone OpenPCDet in WSL and install the pillar path first

<!-- issue
title: Clone OpenPCDet in WSL and install the pillar path first
milestone: M1 Env & data
labels: perception
-->

Clone OpenPCDet in WSL and install the CenterPoint-Pillar path first. Do not fight `spconv` on day one. Confirm the mini dataset layout is what OpenPCDet expects (or document the symlink / config needed).

Pin versions that can run under WSL CUDA on the 2070, and write them down for the README.

<!-- /issue -->

### Scaffold DetectionEval against dummy prediction JSON

<!-- issue
title: Scaffold DetectionEval against dummy prediction JSON
milestone: M1 Env & data
labels: eval
-->

Stand up the official nuScenes `DetectionEval` harness against dummy predictions so it is ready when real dumps arrive from Perception. The harness should fail clearly on a bad file, and the README/eval doc should show how to point it at mini vs val.

<!-- /issue -->

### Issue and drive the ROS 2 topic-contract ticket to a 14 Nov freeze

<!-- issue
title: Issue and drive the ROS 2 topic-contract ticket to a 14 Nov freeze
milestone: M1 Env & data
labels: docs,ros2,perception
-->

Open (this or a linked) ticket for the topic contract already drafted in the README, and make sure the ROS 2 and Perception workstreams review it. Target freeze: 14 November 2026, America/Los_Angeles.

Contract today (proposed):
- In `/lidar/points` `sensor_msgs/PointCloud2`
- Out `/detections` `vision_msgs/Detection3DArray` (velocity in a documented field or related topic if needed)
- Viz `/detections/markers` `visualization_msgs/MarkerArray`
- Diag `/perception/metrics` `std_msgs/Float32` or a small custom msg

<!-- /issue -->

## M2 Offline inference (due 2026-11-15)

### Run the Pillar checkpoint offline on at least one mini scene; record latency and VRAM

<!-- issue
title: Run the Pillar checkpoint offline on at least one mini scene; record latency and VRAM
milestone: M2 Offline inference
labels: perception,gpu-needed
-->

Download and verify the official OpenPCDet CenterPoint-Pillar checkpoint (`cbgs_dyn_pp_centerpoint.yaml`). Fill the URL and SHA256 in the README checkpoint table. Do not commit the weight file.

Run batch-1 offline inference on at least one nuScenes-mini scene. Record latency and peak VRAM on the 2070. Book a GPU slot.

<!-- /issue -->

### Freeze the ROS 2 topic and message contract

<!-- issue
title: Freeze the ROS 2 topic and message contract
milestone: M2 Offline inference
labels: ros2,perception
-->

By 14 November 2026, freeze the topics, message types, frame, units, class names, and how velocity is carried. Write the frozen contract in the README. Perception and ROS 2 workstreams must both sign off.

Also freeze the Python API: `predict(points) -> boxes, scores, labels, velocity` in the LiDAR frame, nuScenes class names, meters / radians.

<!-- /issue -->

### Publish /lidar/points from mini and display the cloud in RViz (no detector required)

<!-- issue
title: Publish /lidar/points from mini and display the cloud in RViz (no detector required)
milestone: M2 Offline inference
labels: ros2
-->

Publisher node (or equivalent) reads nuScenes-mini LiDAR and publishes `/lidar/points` at a configurable rate. Display the cloud in RViz. No detector required for this ticket.

<!-- /issue -->

### Hand the ROS 2 workstream a callable inference API plus dummy predictions

<!-- issue
title: Hand the ROS 2 workstream a callable inference API plus dummy predictions
milestone: M2 Offline inference
labels: perception
-->

Handoff (14–15 November 2026): a small, dependency-light `predict()` wrapper, plus a dummy set of predictions and a sample `.bin` / numpy frame with expected boxes so the ROS 2 workstream can integrate before voxel work is finished.

<!-- /issue -->

### Frame the accuracy-vs-latency figure and list mini scenes for the talk

<!-- issue
title: Frame the accuracy-vs-latency figure and list mini scenes for the talk
milestone: M2 Offline inference
labels: eval
-->

Create the empty accuracy-vs-latency figure template (vector PDF target: `paper/figures/accuracy_vs_latency.pdf`). List which mini scenes will be used for the 19 November talk. Do not invent numbers.

<!-- /issue -->

### Draw the ROS graph figure (vector PDF) from the frozen contract

<!-- issue
title: Draw the ROS graph figure (vector PDF) from the frozen contract
milestone: M2 Offline inference
labels: docs
-->

Once the topic contract is frozen, draft `paper/figures/ros_graph.pdf` as a vector figure. The ROS 2 workstream should review.

<!-- /issue -->

### Write the 10-minute slide outline

<!-- issue
title: Write the 10-minute slide outline
milestone: M2 Offline inference
labels: docs
-->

Slide outline already started at `slides/outline.md`. Keep it current as the comparison decision and demo path firm up. Quoc is the presenter. Every measured number stays TBD from the Eval workstream.

<!-- /issue -->

### Attempt spconv + CenterPoint-Voxel, or start the FP16 fallback

<!-- issue
title: Attempt spconv + CenterPoint-Voxel, or start the FP16 fallback
milestone: M2 Offline inference
labels: perception,gpu-needed
-->

Try building `spconv` and running a voxel checkpoint (prefer `cbgs_voxel0075_res3d_centerpoint.yaml`; 0.1 is acceptable). If this is clearly blocked by end of day 15 November 2026, start Pillar FP32 vs AMP FP16 instead and say so in the go/no-go issue.

Book GPU time. Batch size 1. Cap max voxels if VRAM spikes.

<!-- /issue -->

### Go/no-go on Voxel vs FP16 fallback; write the decision in the repo

<!-- issue
title: Go/no-go on Voxel vs FP16 fallback; write the decision in the repo
milestone: M2 Offline inference
labels: decision
-->

Integration review, Sunday 15 November 2026. Decide: CenterPoint-Voxel as the comparison, or Pillar FP32 vs FP16.

Write the decision in the repo (a short `docs/` note or a closed decision issue plus a README sentence). The Perception workstream is accountable for the model recommendation; Quoc signs off. Do not lose the week fighting the compiler.

<!-- /issue -->

## M3 ROS pipeline (due 2026-11-17)

### centerpoint_node calls the pillar API and draws boxes in RViz; record a short rosbag

<!-- issue
title: centerpoint_node calls the pillar API and draws boxes in RViz; record a short rosbag
milestone: M3 ROS pipeline
labels: ros2,gpu-needed
-->

`centerpoint_node` subscribes to `/lidar/points`, calls the Perception API (pillar), and publishes `/detections` and `/detections/markers`. Boxes appear on the cloud in RViz. Record a short rosbag of one mini scene (bag files are gitignored).

This is the 19 November safety net: real boxes in RViz on mini.

<!-- /issue -->

### First profiler logs on pillar (latency, CPU, GPU, RAM)

<!-- issue
title: First profiler logs on pillar (latency, CPU, GPU, RAM)
milestone: M3 ROS pipeline
labels: ros2,gpu-needed
-->

Measure end-to-end and inference-only latency (mean / p50 / p95), CPU %, GPU utilization, GPU memory, and host RAM on the MSI, batch 1, with a written protocol. Store raw logs for Eval. Close heavy desktop GPU apps and do not render cameras in RViz during timing runs.

<!-- /issue -->

### Land the second variant (voxel or FP16) behind the same predict() API

<!-- issue
title: Land the second variant (voxel or FP16) behind the same predict() API
milestone: M3 ROS pipeline
labels: perception,gpu-needed
-->

Follow the 15 November go/no-go. The second variant must use the same `predict()` API so the ROS node can switch with a parameter.

<!-- /issue -->

### Both variants runnable via a launch parameter; same bag, same RViz config

<!-- issue
title: Both variants runnable via a launch parameter; same bag, same RViz config
milestone: M3 ROS pipeline
labels: ros2,perception
-->

One launch file, parameter to select the variant (`model:=pillar|voxel` and/or `precision:=fp32|fp16`). Same bag, same RViz config. Milestone M3 is done when this pipeline is on `main` or `integ/nov19-demo`.

<!-- /issue -->

### First official mini metrics for pillar, clearly labeled as mini

<!-- issue
title: First official mini metrics for pillar, clearly labeled as mini
milestone: M3 ROS pipeline
labels: eval
-->

Run official DetectionEval on pillar predictions for mini. Label every number as mini. Do not present them as zoo-comparable.

<!-- /issue -->

## M4 Comparison + talk (due 2026-11-19)

### Put a LiDAR + boxes screenshot into the slides draft

<!-- issue
title: Put a LiDAR + boxes screenshot into the slides draft
milestone: M4 Comparison + talk
labels: docs,ros2
-->

The ROS 2 workstream provides the capture. The Docs workstream places it in the slides draft. This can start as soon as boxes appear in RViz (15–16 November).

<!-- /issue -->

### Optional Nov 16 check-in package (only if Quoc voted yes)

<!-- issue
title: Optional Nov 16 check-in package (only if Quoc voted yes)
milestone: M4 Comparison + talk
labels: docs
-->

If Quoc decided to submit the optional 16 November check-in: package a 1–2 page status plus a screenshot. **Wait for Quoc’s approval before anyone submits.** If the decision was to skip, close this issue as not planned.

<!-- /issue -->

### Circulate slide draft v1

<!-- issue
title: Circulate slide draft v1
milestone: M4 Comparison + talk
labels: docs
-->

Draft v1 of the 10-minute talk, following `slides/outline.md`. Quoc is the presenter. All measured numbers remain TBD until the Eval workstream provides them.

<!-- /issue -->

### First comparison table (accuracy + system metrics) for the talk

<!-- issue
title: First comparison table (accuracy + system metrics) for the talk
milestone: M4 Comparison + talk
labels: eval
-->

Even if it is mini-only, produce the first accuracy-vs-latency / system-metrics table for the talk. Label the split. No silent plot fixes if a number looks wrong — send it back to the Perception or ROS 2 workstream.

<!-- /issue -->

### Slide draft v2 and a 30-second raw capture to test recording quality

<!-- issue
title: Slide draft v2 and a 30-second raw capture to test recording quality
milestone: M4 Comparison + talk
labels: docs,ros2
-->

Update slides with the first comparison table. Record ~30 seconds of the RViz demo to test capture quality for the in-class backup clip and, later, the video.

<!-- /issue -->

### Nov 18 morning: fix demo breakage only; no new models

<!-- issue
title: Nov 18 morning: fix demo breakage only; no new models
milestone: M4 Comparison + talk
labels: ros2
-->

Wednesday 18 November 2026 morning. Stabilize the launch path. No new models or scope.

<!-- /issue -->

### Draft the failure-analysis slide (2–3 qualitative examples)

<!-- issue
title: Draft the failure-analysis slide (2–3 qualitative examples)
milestone: M4 Comparison + talk
labels: eval
-->

Wednesday 18 November afternoon. Two or three qualitative examples (for example distance, class, weather/night in mini, miss vs false positive). Numbers still TBD if not yet measured.

<!-- /issue -->

### Full 10-minute dry run plus sample Q&A; export PDF/PPTX

<!-- issue
title: Full 10-minute dry run plus sample Q&A; export PDF/PPTX
milestone: M4 Comparison + talk
labels: docs
-->

Wednesday 18 November evening. Quoc presents a timed dry run. Run 5 minutes of sample Q&A from `slides/outline.md`. Export the slides. Confirm the laptop launch path and have a backup recording ready.

<!-- /issue -->

### Confirm the Nov 19 demo laptop path and backup clip for Quoc's talk

<!-- issue
title: Confirm the Nov 19 demo laptop path and backup clip for Quoc's talk
milestone: M4 Comparison + talk
labels: decision
-->

Quoc is the in-class presenter and will operate the laptop. Confirm the launch procedure, what to close on the MSI before class, and that a recorded backup clip is on the machine if the room cannot support a live demo.

<!-- /issue -->

### Nov 19 morning: one clean rehearsal of the launch; close GPU-heavy apps

<!-- issue
title: Nov 19 morning: one clean rehearsal of the launch; close GPU-heavy apps
milestone: M4 Comparison + talk
labels: ros2,gpu-needed
-->

One clean rehearsal on the MSI. Close GPU-heavy desktop apps. Have the recorded clip ready if the room cannot support a live demo.

<!-- /issue -->

### In-class 10 + 5 presentation; keep the recorded clip ready

<!-- issue
title: In-class 10 + 5 presentation; keep the recorded clip ready
milestone: M4 Comparison + talk
labels: docs
-->

Thursday 19 November 2026, in class. Quoc presents (10 minutes + 5 minutes Q&A). Show the live demo if the room allows; otherwise play the backup clip.

<!-- /issue -->

### Upload slides Nov 19 night after a typo pass; note Q&A for the paper

<!-- issue
title: Upload slides Nov 19 night after a typo pass; note Q&A for the paper
milestone: M4 Comparison + talk
labels: docs
-->

Quoc uploads the slides after a last typo pass (he is the Canvas submitter). Capture Q&A themes for the paper. Milestone M4 is done after this upload. Do not upload without the typo pass and Quoc’s OK.

<!-- /issue -->

## M5 Full eval & figures (due 2026-11-26)

### Start val-set staging after the talk (HPC or a LiDAR-focused val subset on D:)

<!-- issue
title: Start val-set staging after the talk (HPC or a LiDAR-focused val subset on D:)
milestone: M5 Full eval & figures
labels: eval
-->

Friday 20 November: short retrospect on Q&A, then start staging val (HPC if confirmed; otherwise a LiDAR-focused val subset on D:). No new scope without Quoc’s yes.

<!-- /issue -->

### Official eval on the largest honest split; re-measure MSI system metrics under a fixed protocol

<!-- issue
title: Official eval on the largest honest split; re-measure MSI system metrics under a fixed protocol
milestone: M5 Full eval & figures
labels: eval,gpu-needed
-->

21–22 November. Official DetectionEval on the largest honest split that can be run. Re-measure system metrics on the MSI under the same written protocol used earlier. Label every split clearly.

<!-- /issue -->

### If HPC is up, repeat the same protocol there

<!-- issue
title: If HPC is up, repeat the same protocol there
milestone: M5 Full eval & figures
labels: eval,ros2,gpu-needed
-->

This is the “different compute environments” table. Same protocol as the MSI. If HPC access was not confirmed, document the same-machine fallback (FP32 vs FP16 and/or Windows vs WSL) honestly and close this as not applicable.

<!-- /issue -->

### Freeze paper numbers; produce vector figures and the failure-analysis writeup

<!-- issue
title: Freeze paper numbers; produce vector figures and the failure-analysis writeup
milestone: M5 Full eval & figures
labels: eval
-->

23–24 November. Freeze numbers unless a bug is found. Produce vector PDFs in `paper/figures/` (accuracy-vs-latency, system-resources, failure collage) and a one-page failure-analysis writeup with annotated frames. Do not silently “fix” a plot.

<!-- /issue -->

### Clean launch files and README so a third party can reproduce the demo

<!-- issue
title: Clean launch files and README so a third party can reproduce the demo
milestone: M5 Full eval & figures
labels: ros2
-->

The ROS 2 workstream cleans launch / RViz / README run instructions so someone outside the project can reproduce the demo without tribal knowledge.

<!-- /issue -->

## M6 Paper, repo, video (due 2026-12-02)

### Full first paper draft for the Nov 25 review; comments in the PR

<!-- issue
title: Full first paper draft for the Nov 25 review; comments in the PR
milestone: M6 Paper, repo, video
labels: docs
-->

Wednesday 25 November 2026, 45-minute paper review. The Docs workstream has a full first draft with all required sections (abstract, intro, related work, method, experiments and ablations, failure analysis, conclusion), even if related work is still thin. Review comments go in the PR on `feat/docs`, not in a private doc that never lands. Eval owns numbers; Docs owns prose and layout. Author is Quoc Dung Lam.

<!-- /issue -->

### Paper draft v2 with final figures (26 Nov)

<!-- issue
title: Paper draft v2 with final figures (26 Nov)
milestone: M6 Paper, repo, video
labels: docs
-->

Thursday 26 November. Paper draft v2 includes the frozen figures from Eval. Milestone M5 is done when figures are in; this ticket tracks the paper integration of those figures.

<!-- /issue -->

### Record and cut the ≤2:00 demo video per video/storyboard.md

<!-- issue
title: Record and cut the ≤2:00 demo video per video/storyboard.md
milestone: M6 Paper, repo, video
labels: docs
-->

27–28 November. Follow `video/storyboard.md`: title card, one-sentence problem, ROS graph, live detections (pillar and the comparison), one results table, one failure example, credits. Total duration ≤ 2:00. The ROS 2 workstream provides the RViz capture; Eval provides the table and failure frame; Docs cuts and titles. Voiceover policy is Quoc’s decision.

<!-- /issue -->

### Bring the README up to final quality

<!-- issue
title: Bring the README up to final quality
milestone: M6 Paper, repo, video
labels: docs
-->

Install, data layout, how to launch, how to eval, topic contract, results (now filled, correctly labeled), and citation. Other workstreams review their sections.

<!-- /issue -->

### Nov 29 review: paper, video, repo walkthrough, and commit-identity check

<!-- issue
title: Nov 29 review: paper, video, repo walkthrough, and commit-identity check
milestone: M6 Paper, repo, video
labels: docs
-->

Sunday 29 November. Second review: paper, video, and a repo walkthrough. Confirm that commits and PRs are under Quoc’s GitHub account (not a helper identity) and that `feat/perception`, `feat/ros2`, `feat/eval`, and `feat/docs` have a visible, reviewed history.

<!-- /issue -->

### Fix reviewer notes; typography and bibliography; confirm public visibility if required

<!-- issue
title: Fix reviewer notes; typography and bibliography; confirm public visibility if required
milestone: M6 Paper, repo, video
labels: docs
-->

Monday 30 November. Spell-check, typography, bibliography. Confirm the repo is public if the rubric requires that — but only after Quoc agrees.

<!-- /issue -->

### Dec 1 final sign-off and Canvas package checklist; do not upload yet

<!-- issue
title: Dec 1 final sign-off and Canvas package checklist; do not upload yet
milestone: M6 Paper, repo, video
labels: docs,decision
-->

Tuesday 1 December 2026 evening. The Docs workstream builds the Canvas zip / PDF / link checklist. Quoc reviews and signs off. He is the Canvas submitter. Do not upload without that approval.

<!-- /issue -->

### Dec 2 submit before 23:59 PT (aim mid-afternoon)

<!-- issue
title: Dec 2 submit before 23:59 PT (aim mid-afternoon)
milestone: M6 Paper, repo, video
labels: docs,decision
-->

Wednesday 2 December 2026. Quoc submits before 23:59 America/Los_Angeles, with a mid-afternoon margin. Milestone M6 is done after a confirmed upload. A helper must not click submit.

<!-- /issue -->
