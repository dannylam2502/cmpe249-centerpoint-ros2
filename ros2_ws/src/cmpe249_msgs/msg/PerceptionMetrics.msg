# Per-frame timing and counts for one centerpoint_node callback.
# header is copied from the input /lidar/points cloud (stamp = publisher now()
# at publish when stamp_mode:=publish_time, which is required for the profiler).
#
# Steady-clock stamps are time.monotonic_ns() in the detector process.
# e2e_ms = (t_publish_ns - t_receive_ns) / 1e6.
# sensor_to_publish_ms is ROS system time at publish minus header.stamp, in ms,
# or NaN if the stamp is zero, negative, or unreasonably large (see contract).

std_msgs/Header header

uint64 t_receive_ns
uint64 t_preprocess_start_ns
uint64 t_preprocess_end_ns
uint64 t_inference_start_ns
uint64 t_inference_end_ns
uint64 t_postprocess_start_ns
uint64 t_postprocess_end_ns
uint64 t_publish_ns

float32 preprocess_ms
float32 inference_ms
float32 postprocess_ms
float32 e2e_ms
float32 sensor_to_publish_ms

uint32 input_seq
bool input_seq_valid
uint32 dropped_frames
uint32 n_points
uint32 n_detections

string model
string precision
# True when this frame's boxes came from StubDetector / the in-tree stub.
# The sidecar must mark the run synthetic; never put these in an eval table.
bool used_stub
