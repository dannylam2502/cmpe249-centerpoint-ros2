# Nov 15 voxel go / no-go

**Meeting:** Sunday, Nov 15, 2026, 45 min integration meeting (America/Los_Angeles).
**Decision deadline:** end of day Sunday, Nov 15, 2026, America/Los_Angeles.
**Question:** Is CenterPoint-Voxel (0.075) the primary comparison, or do we
fall back to Pillar FP32 vs AMP FP16?

This note is the written criterion *before* GPU time on the MSI. Fill in
measured numbers during the attempt; do not edit the criteria after seeing
the result unless the whole team agrees the test was mis-specified.

## Who decides

- **Perception lead** (this role) is accountable, proposes GO or NO-GO, and
  pastes the filled checklist plus a one-paragraph decision into the repo
  the same day (amend this file or add a short `GO_NO_GO_DECISION.md`).
- The **team** confirms at the Nov 15 meeting (ROS and eval leads must be
  able to live with the comparison they will plot and present).
- If the meeting cannot convene, the perception lead still writes the
  decision by end of day Nov 15 so ROS is not blocked.

Kai / this bot can run the measurements and draft the note; the student
role owner owns the call.

## GO — all of the following must hold on the MSI WSL 2070

Run `model='voxel'`, official 0.075 config, batch 1, `precision='fp32'`,
one nuScenes-mini LIDAR_TOP frame aggregated to 10 sweeps if mini is on
disk, otherwise the packaged `samples/sample_frame.npy` (single sweep;
say so). Close Chrome / other GPU-heavy desktop apps. Record the torch
allocator peak and `nvidia-smi` used memory.

1. **spconv imports and runs on sm_75**
   - `torch.cuda.get_device_capability(0) == (7, 5)`
   - `import spconv` succeeds with `spconv-cu121` (or a documented fallback
     wheel) and a trivial CUDA tensor can be created.
   - No CPU-only torch, no "no kernel image is available" on a small
     spconv op if we can exercise one without a full forward.

2. **Voxel 0.075 checkpoint loads**
   - File SHA256 matches `CHECKPOINTS.md`
     (`147486b6e078386ae884036757fc9469198e6c381a0e0013e9f3d0f72a1ca182`).
   - `CenterPointDetector(model='voxel', ckpt=..., device='cuda')` returns
     without missing-key chaos (log the OpenPCDet "loaded X/Y" line).

3. **One frame infers under the VRAM budget, with sane boxes**
   - Forward completes; no OOM.
   - Peak allocated VRAM **≤ 4.0 GB** (team budget on an 8 GB card so
     RViz and the desktop still fit). Public write-ups (~800 MB) are a
     soft expectation, not a gate. **OOM or peak > 6.0 GB is an automatic
     no-go.**
   - Boxes are finite (no NaN/Inf). Counts may be low on the synthetic
     sample frame; on a real mini urban frame, expect at least some
     in-range boxes with plausible sizes (e.g. a `car` with `dx` in
     roughly 2–8 m, `dz` in roughly 1–3 m). An all-empty prediction on a
     clearly occupied mini keyframe is a no-go.

4. **Latency is measured**
   - After ≥10 warmup forwards, record mean / p50 / p95 inference time
     in milliseconds for that frame (batch 1, not including ROS).
   - There is **no fps gate**. A hang, a crash, or a typical forward
     **> 1000 ms** on this card is a no-go for a live demo comparison.

If all four pass, the Nov 19 comparison is **Pillar vs Voxel 0.075**, both
exposed through the same API and launch param.

## NO-GO — fallback plan

If any gate fails, **stop spending the week on the compiler**. The
comparison becomes:

- Same Pillar node and checkpoint
- `precision='fp32'` vs `precision='fp16'`
- FP16 is **CUDA AMP** around the forward (`torch.cuda.amp.autocast`),
  not TensorRT, not `model.half()`, not Autoware.

That path does not need spconv. It still needs the OpenPCDet CUDA
extensions (nms_gpu) and torch-scatter. Record VRAM and latency the same
way for both precisions.

Stretch ideas (Autoware TensorRT, VoxelNeXt) stay **off** the Nov 19
critical path.

## What to write down (fill at the meeting)

```
Date (America/Los_Angeles):
Decision:  GO voxel 0.075  |  NO-GO, Pillar FP32 vs AMP FP16
torch / CUDA / spconv versions:
nvidia-smi peak during infer (MiB):
torch max_memory_allocated (MiB):
Loaded weights (loaded X/Y):
Frame used (mini token or sample_frame.npy, #sweeps):
M boxes / top classes:
Latency ms (warmup n, mean, p50, p95):
Notes / failure (paste the error, do not paraphrase away a crash):
Decided by:
```
