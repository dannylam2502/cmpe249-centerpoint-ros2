# perception/

Owned by the Perception / model lead.

This package will hold the OpenPCDet inference wrapper, frozen box convention, checkpoint hashes, and the offline smoke script.

Nothing has been implemented yet. The callable API the ROS 2 node should eventually call is:

```text
predict(points) -> boxes, scores, labels, velocity
```

Convention (to be frozen with the ROS 2 lead by 14 November 2026, America/Los_Angeles): LiDAR frame, nuScenes class names, meters / radians.

See the root [README.md](../README.md) for the checkpoint table (URLs and SHA256 are still empty) and [CONTRIBUTING.md](../CONTRIBUTING.md) for the `feat/perception` branch.
