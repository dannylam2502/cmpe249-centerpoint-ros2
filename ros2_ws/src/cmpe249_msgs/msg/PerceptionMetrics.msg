# Per-frame timing for one centerpoint_node callback.
# header is copied from the input /lidar/points cloud.
# end_to_end_ms is (published_at - header.stamp) in milliseconds.

std_msgs/Header header
builtin_interfaces/Time published_at
float32 preprocess_ms
float32 inference_ms
float32 postprocess_ms
float32 end_to_end_ms
string model
string precision
