"""ROS-free timing and sequence helpers used by the detector and tests."""

from __future__ import annotations

import math


def ms_from_ns_span(start_ns: int, end_ns: int) -> float:
    """Convert a steady-clock interval to milliseconds."""
    return (int(end_ns) - int(start_ns)) / 1.0e6


def sensor_to_publish_ms(
    stamp_sec: int,
    stamp_nanosec: int,
    now_sec: int,
    now_nanosec: int,
    *,
    max_s: float = 3600.0,
    min_s: float = -0.001,
) -> float:
    """ROS system-time delta from cloud stamp to publish, in milliseconds.

    Returns NaN if the stamp is (0, 0), the delta is more negative than
    ``min_s`` (clock skew allowance), or the delta exceeds ``max_s``
    (catches leftover dataset-epoch stamps of several years).
    """
    if int(stamp_sec) == 0 and int(stamp_nanosec) == 0:
        return float("nan")
    delta_s = (
        (int(now_sec) * 1_000_000_000 + int(now_nanosec))
        - (int(stamp_sec) * 1_000_000_000 + int(stamp_nanosec))
    ) / 1.0e9
    if delta_s < min_s or delta_s > max_s:
        return float("nan")
    return delta_s * 1.0e3


def is_nan(value: float) -> bool:
    return math.isnan(value)


def update_dropped_frames(
    last_seq: int | None, seq: int, dropped: int
) -> tuple[int, int]:
    """Accumulate dropped_frames from input_seq gaps.

    The first valid seq is the baseline (dropped is unchanged, typically 0).
    A later seq of last+2 or more adds (seq - last - 1). Duplicates or
    backwards seq values do not reduce the cumulative count.
    """
    seq = int(seq)
    dropped = int(dropped)
    if last_seq is None:
        return dropped, seq
    last_seq = int(last_seq)
    if seq > last_seq + 1:
        dropped += seq - last_seq - 1
    return dropped, seq
