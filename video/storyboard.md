# Demo video storyboard (≤ 2:00)

Course deliverable: a demonstration video, **2 minutes or less**, due with the 2 December 2026 package. This storyboard is the cut list. Record after the ROS pipeline is stable (target 27–28 November 2026, America/Los_Angeles).

**Author / on-screen credit:** Quoc Dung Lam, San José State University, CMPE-249 FA26.  
**Voiceover:** Quoc’s decision (his voice, a silent title-card video, or text-only captions). Lines below are a draft for a first-person voiceover; drop them if the video is silent and rely on the on-screen text instead.

All measured numbers are **TBD from the Eval workstream**. Do not burn invented mAP, NDS, latency, or VRAM into titles or end cards. If Eval has not frozen a table by recording day, show a clearly labeled “results pending” card rather than placeholder digits.

Total duration of the shots below: **120 seconds**. Do not exceed 2:00 in the final cut. Leave a little unused time if a shot comes in short; do not add new shots to fill.

| Shot | Duration | Running time | Asset source |
|---|---:|---:|---|
| 1. Title card | 8 s | 0:00–0:08 | Docs workstream |
| 2. One-sentence problem | 10 s | 0:08–0:18 | Docs workstream (from the proposal) |
| 3. ROS graph | 12 s | 0:18–0:30 | Docs workstream, reviewed by ROS 2 (vector figure) |
| 4. Live RViz — Pillar | 30 s | 0:30–1:00 | ROS 2 workstream (screen capture) |
| 5. Live RViz — comparison | 25 s | 1:00–1:25 | ROS 2 workstream (same bag, same view) |
| 6. One results table | 15 s | 1:25–1:40 | Eval workstream |
| 7. One failure example | 12 s | 1:40–1:52 | Eval workstream (annotated frame) |
| 8. Credits | 8 s | 1:52–2:00 | Docs workstream |
| **Total** | **120 s** | | |

---

## Shot 1 — Title card (8 s)

- **On screen:** Project title; “Quoc Dung Lam · San José State University · CMPE-249 FA26”; “Option 1: apply and evaluate, no training.”
- **Source:** Docs workstream typography. No logos that we do not have rights to, other than SJSU if already approved for course work.
- **Narration:** “Real-time 3D object detection for autonomous driving, using CenterPoint and ROS 2.”

## Shot 2 — One-sentence problem (10 s)

- **On screen:** One sentence, large type: “Can a pretrained CenterPoint model provide accurate, timely 3D detections inside a ROS 2 driving-perception pipeline?”
- Optional small diagram: LiDAR → detector → 3D boxes, no numbers.
- **Source:** Docs workstream, wording from the proposal.
- **Narration:** “An autonomous vehicle has to see nearby cars, pedestrians, and cyclists in 3D, fast enough to be useful. This project asks how well a pretrained CenterPoint model does that once it is wrapped as a ROS 2 node.”

## Shot 3 — ROS graph (12 s)

- **On screen:** The vector ROS graph (`paper/figures/ros_graph.pdf`), or a clean export of it. Show `/lidar/points`, `centerpoint_node`, `/detections`, `/detections/markers`, and `/perception/metrics`.
- **Source:** Docs workstream drafts the figure from the frozen topic contract; ROS 2 workstream reviews.
- **Narration:** “NuScenes LiDAR is published as a point cloud. A CenterPoint node publishes 3D detections and RViz markers, and a metrics topic records per-frame latency.”

## Shot 4 — Live RViz detections, Pillar (30 s)

- **On screen:** Screen capture of RViz on nuScenes-mini: the LiDAR cloud and 3D boxes from CenterPoint-Pillar. Prefer one continuous 30 s take of a single mini scene (or a short bag loop), ego vehicle roughly centered, boxes readable. Do not overlay fake scores.
- A small lower-third: “CenterPoint-Pillar · nuScenes-mini · batch 1” (add “FP32” if the comparison is FP16). No mAP/NDS on this shot.
- **Source:** ROS 2 workstream capture, recorded on the MSI with GPU-heavy desktop apps closed. Use the saved RViz config and the demo launch file.
- **Narration:** “Here is the pillar model running live in RViz on a nuScenes-mini scene. The boxes are the node’s 3D detections over the LiDAR cloud.”

## Shot 5 — Live RViz detections, comparison (25 s)

- **On screen:** The same bag and, if possible, the same camera viewpoint, switching to the comparison variant decided on 15 November (CenterPoint-Voxel, or Pillar FP16). Lower-third names the variant honestly: “CenterPoint-Voxel 0.075” / “CenterPoint-Voxel 0.1” / “Pillar FP16” — whichever is true. If the second variant is not ready, do not fake it; shorten this shot and say in the credits that only pillar was recorded (then the total must still stay ≤ 2:00).
- **Source:** ROS 2 workstream, same capture protocol as Shot 4. Perception workstream must have landed the variant behind the same launch parameter.
- **Narration:** “The same sequence, now with [variant TBD]. We use this pair for the accuracy and latency comparison, not a second trained model.”

## Shot 6 — One results table (15 s)

- **On screen:** A single, readable table (from `paper/figures/accuracy_vs_latency.pdf` or the Eval results markdown). Include the **split name** (mini vs val) in the title. Every measured cell is TBD until Eval freezes it. Suggested columns: variant, split, mAP (TBD), NDS (TBD), latency mean / p95 (TBD), peak VRAM (TBD). If a second machine (HPC) exists, one extra row — still TBD until measured.
- If numbers are not frozen: a card that says “Results table: TBD from the Evaluation workstream. Split: TBD.” Do not show official OpenPCDet zoo numbers as project results.
- **Source:** Eval workstream.
- **Narration:** “On [split TBD], [variant A] reaches [mAP TBD] mAP and [latency TBD] milliseconds; [variant B] reaches [mAP TBD] mAP and [latency TBD] milliseconds. These are our measurements, not the OpenPCDet zoo.”

## Shot 7 — One failure example (12 s)

- **On screen:** One annotated frame (or a two-frame pair) from the Eval failure analysis: a miss or a false positive, with a short label such as “missed cyclist at range” or “false positive in rain/night,” only if that description is true for the frame. No invented rates.
- **Source:** Eval workstream (`paper/figures/failure_collage.pdf` or a single annotated still). ROS 2 capture may supply the raw frame.
- **Narration:** “A typical failure: [honest description TBD, for example a distant pedestrian missed by both variants]. We discuss these cases in the paper rather than only showing clean frames.”

## Shot 8 — Credits (8 s)

- **On screen:** “Quoc Dung Lam · San José State University · CMPE-249 FA26”; “Code and paper: private GitHub repo `cmpe249-centerpoint-ros2`” (add the public URL only if the repo has already been made public); “Checkpoints: official OpenPCDet CenterPoint. Dataset: nuScenes.” Thank Prof. Kaikai Liu in small type if space remains. No assistant names as co-authors.
- **Source:** Docs workstream.
- **Narration:** “Thank you.”

---

## Production notes

- Capture resolution: 1080p (or native laptop resolution scaled to 1080p), 30 fps, on the MSI under WSL2 / WSLg. Test quality with the 30-second 17–18 November raw capture before the full record.
- Audio: if there is voiceover, record it separately and mix under the RViz takes; keep music off unless we have a license.
- Do not show desktop notifications, browser tabs, credentials, or other people’s faces.
- Final file goes in `video/` (the encoded mp4 is likely large; confirm with `.gitignore` before committing a huge binary). The storyboard and a short README note stay in git; the media file can be linked from a release or Drive if it is too large.
- Owner of the cut: Docs workstream. ROS 2 supplies Shots 4–5. Eval supplies Shots 6–7. Quoc approves the final cut and any voiceover.
