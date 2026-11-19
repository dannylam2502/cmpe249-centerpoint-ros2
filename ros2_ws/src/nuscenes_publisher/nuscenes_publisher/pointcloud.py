"""Point-cloud packing helpers that do not depend on ROS message types."""

from __future__ import annotations

import array
from typing import Sequence

import numpy as np

# sensor_msgs/PointField.datatype value for FLOAT32
FLOAT32 = 7

# Official nuScenes LIDAR_TOP bins are (x, y, z, intensity, ring). The
# detector contract uses the OpenPCDet 5th column: time_lag (seconds).
# ring is dropped at load and is never published as the 5th field.
FIELD_XYZI = (
    ("x", 0, FLOAT32, 1),
    ("y", 4, FLOAT32, 1),
    ("z", 8, FLOAT32, 1),
    ("intensity", 12, FLOAT32, 1),
)
FIELD_XYZI_TIME_LAG = FIELD_XYZI + (("time_lag", 16, FLOAT32, 1),)

_DTYPE_XYZI = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")]
)
_DTYPE_XYZI_TIME_LAG = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("time_lag", "<f4"),
    ]
)


def load_nuscenes_bin(path: str) -> np.ndarray:
    """Load an official nuScenes LIDAR_TOP .pcd.bin as float32 [N, 4].

    The file is always five little-endian float32 values per point
    ``(x, y, z, intensity, ring)`` and is reshaped ``(-1, 5)``. The ring
    column is dropped so the returned array is ``(N, 4)``
    ``(x, y, z, intensity)``. Callers that stack sweeps add a
    ``time_lag`` column themselves; they must never reuse ring as time_lag.
    """
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size % 5 != 0:
        raise ValueError(
            f"{path} has {raw.size} float32 values; official nuScenes "
            "LIDAR_TOP bins must reshape to (-1, 5) for "
            "(x, y, z, intensity, ring)"
        )
    return raw.reshape(-1, 5)[:, :4].copy()


def pack_cloud_data(raw: bytes | bytearray | memoryview) -> array.array:
    """Build an ``array.array('B')`` for ``sensor_msgs/PointCloud2.data``.

    Humble's generated setter short-circuits only for ``array.array`` with
    typecode ``'B'``. Assigning ``bytes`` walks every element under
    ``__debug__`` (~450 ms for a 10-sweep cloud) and must be avoided.
    """
    buf = array.array("B")
    if isinstance(raw, memoryview):
        buf.frombytes(raw.tobytes())
    else:
        buf.frombytes(raw)
    return buf


def pack_points(
    points: np.ndarray,
) -> tuple[tuple[tuple[str, int, int, int], ...], array.array, int]:
    """Pack [N, C] float32 points into a little-endian PointCloud2 buffer.

    Returns (fields, data, point_step) where ``data`` is ``array.array('B')``.
    A C-contiguous ``(N, C)`` float32 array has the same layout as the
    packed PointCloud2 (5 tightly packed little-endian FLOAT32 fields), so
    the buffer is taken from that memory rather than packing point-by-point.
    When C >= 5 the 5th column is packed as ``time_lag`` (seconds), never
    as ``ring``.
    """
    if points.ndim != 2 or points.shape[1] < 4:
        raise ValueError(f"expected [N, >=4] points, got {points.shape}")
    include_lag = points.shape[1] >= 5
    cols = 5 if include_lag else 4
    pts = np.ascontiguousarray(points[:, :cols], dtype=np.float32)
    fields = FIELD_XYZI_TIME_LAG if include_lag else FIELD_XYZI
    return fields, pack_cloud_data(pts.tobytes()), cols * 4


def unpack_points(
    data,
    point_step: int,
    width: int,
    height: int,
    fields: Sequence[tuple[str, int, int, int]],
) -> np.ndarray:
    """Return [N, K] float32 from named FLOAT32 scalar fields, in field order.

    `fields` entries are (name, offset, datatype, count). Non-FLOAT32 or
    non-scalar fields are skipped.
    """
    n = int(width) * int(height)
    float_fields = [
        (name, offset)
        for name, offset, datatype, count in fields
        if datatype == FLOAT32 and count == 1
    ]
    if not float_fields:
        raise ValueError("PointCloud2 has no FLOAT32 scalar fields")
    if n == 0:
        return np.zeros((0, len(float_fields)), dtype=np.float32)
    dtype = np.dtype(
        {
            "names": [name for name, _ in float_fields],
            "formats": ["<f4"] * len(float_fields),
            "offsets": [offset for _, offset in float_fields],
            "itemsize": int(point_step),
        }
    )
    arr = np.frombuffer(data, dtype=dtype, count=n)
    return np.column_stack([arr[name] for name in arr.dtype.names]).astype(
        np.float32, copy=False
    )



def make_synthetic_cloud(tick: int, n_ground: int = 800) -> np.ndarray:
    """A clearly synthetic [N, 5] cloud used only when nuScenes-mini is absent.

    The 5th column is time_lag (seconds), always 0 for the synthetic cloud.
    """
    rng = np.random.default_rng(0)
    xs = rng.uniform(-20.0, 20.0, n_ground)
    ys = rng.uniform(-20.0, 20.0, n_ground)
    zs = rng.normal(0.0, 0.04, n_ground)
    intensity = rng.uniform(10.0, 40.0, n_ground)
    lag = np.zeros(n_ground, dtype=np.float32)
    ground = np.stack([xs, ys, zs, intensity, lag], axis=1)

    phase = (tick % 200) * 0.02
    blob_a = _blob(8.0 + 0.3 * np.sin(phase), 1.5, 0.6, 120, rng)
    blob_b = _blob(12.0, -4.0 + 0.2 * np.cos(phase), 0.5, 80, rng)
    return np.concatenate([ground, blob_a, blob_b], axis=0).astype(np.float32)


def _blob(cx, cy, cz, n, rng) -> np.ndarray:
    pts = rng.normal(scale=[0.6, 0.4, 0.3], size=(n, 3))
    pts += np.array([cx, cy, cz])
    intensity = rng.uniform(40.0, 80.0, n)
    lag = np.zeros(n, dtype=np.float32)
    return np.column_stack([pts, intensity, lag])
