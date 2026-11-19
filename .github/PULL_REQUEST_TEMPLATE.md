## Workstream prefix

PR title must start with one of: `perception:`, `ros2:`, `eval:`, `docs:`.

- Branch (expected): `feat/perception` | `feat/ros2` | `feat/eval` | `feat/docs` | other:
- Reviewer (workstream review; the GitHub author is Quoc’s account):
- Interface PRs (topics, `predict()` API, messages): Perception and ROS 2 workstreams must review each other.

## What changed

-

## How to test

1.
2.

Commands, launch files, or eval scripts a reviewer can actually run:

## 8 GB VRAM notes

- Touches the GPU? Yes / No
- Batch size (must stay 1 for inference):
- Peak GPU memory observed, if measured:
- Config / voxel size / `MAX_NUMBER_OF_VOXELS`:
- Risk of VRAM spike (voxel, multi-sweep, RViz + Chrome + detector):
- What to close on the MSI before running this:

## Checklist

- [ ] This commit uses Quoc’s `git config user.name` and a GitHub-recognized `user.email` for his account
- [ ] No checkpoints, nuScenes blobs, or rosbags are in this PR
- [ ] Conventional commit messages
- [ ] I will not merge a broken launch file onto `main` after 16 November 2026
