# paper/figures/

Place **vector PDF** figures here. The Eval lead owns the data figures; the Docs lead owns the ROS-graph draft from the frozen topic contract. Do not commit raster screenshots as the camera-ready figures.

Expected filenames referenced from `paper/main.tex`:

| File | Content | Owner |
|---|---|---|
| `architecture.pdf` | CenterPoint pipeline (LiDAR → voxels/pillars → BEV → center-based boxes) | Docs / Perception |
| `ros_graph.pdf` | ROS 2 node and topic graph from the frozen contract | Docs / ROS 2 |
| `accuracy_vs_latency.pdf` | Accuracy vs. latency for the variants actually run | Eval |
| `system_resources.pdf` | CPU, GPU, memory by model and machine | Eval |
| `failure_collage.pdf` | Annotated failure frames (misses / false positives) | Eval |

The LaTeX sources build without these files: each figure is a labeled placeholder until the PDF exists.
