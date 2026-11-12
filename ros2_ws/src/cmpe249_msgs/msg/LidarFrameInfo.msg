# Side channel for /lidar/points. ROS 2 std_msgs/Header has no seq field, so
# the publisher sends this immediately before each cloud, with the same
# header.stamp, on a reliable queue (see TOPIC_CONTRACT.md).
# The detector caches these by stamp to fill PerceptionMetrics.input_seq.
# sample_token is the nuScenes *sample* token (eval join key), empty if unknown.

std_msgs/Header header
uint32 seq
string sample_token
string sample_data_token
bool is_key_frame
bool synthetic
# Number of real previous LIDAR_TOP sweeps stacked into the cloud
# (not including the current frame, not including OpenPCDet pads).
uint32 n_real_sweeps
