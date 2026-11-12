# Linear velocity for each detection on /detections (or a namespaced equivalent).
# header.stamp and header.frame_id MUST match the paired Detection3DArray.
# vx[i] and vy[i] correspond to detections[i], in the lidar_top frame, m/s.
# len(vx) == len(vy) == len(detections) always; use 0,0 when velocity is unavailable.

std_msgs/Header header
float32[] vx
float32[] vy
