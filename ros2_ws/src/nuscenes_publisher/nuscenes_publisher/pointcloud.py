"""Point-cloud packing helpers that do not depend on ROS message types."""

from __future__ import annotations

from typing import Sequence

import numpy as np

# sensor_msgs/PointField.datatype value for FLOAT32
FLOAT32 = 7

FIELD_XYZI = (
    ("x", 0, FLOAT32, 1),
    ("y", 4, FLOAT32, 1),
    ("z", 8, FLOAT32, 1),
    ("intensity", 12, FLOAT32, 1),
)
FIELD_XYZI_RING = FIELD_XYZI + (("ring", 16, FLOAT32, 1),)

_DTYPE_XYZI = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")]
)
_DTYPE_XYZI_RING = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("ring", "<f4"),
    ]
)


def load_nuscenes_bin(path: str) -> np.ndarray:
    """Load an official nuScenes LIDAR_TOP .pcd.bin as float32 [N, 5].

    Each point is exactly five little-endian float32 values:
    (x, y, z, intensity, ring). Equivalent to
    ``np.fromfile(path, dtype=np.float32).reshape(-1, 5)``.
    """
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size % 5 != 0:
        raise ValueError(
            f"{path} has {raw.size} float32 values; official nuScenes "
            "LIDAR_TOP bins must reshape to (-1, 5) for "
            "(x, y, z, intensity, ring)"
        )
    return raw.reshape(-1, 5)


def pack_points(
    points: np.ndarray,
) -> tuple[tuple[tuple[str, int, int, int], ...], bytes, int]:
    """Pack [N, C] float32 points into a little-endian PointCloud2 buffer.

    Returns (fields, data, point_step). Includes a `ring` field when C >= 5.
    """
    if points.ndim != 2 or points.shape[1] < 4:
        raise ValueError(f"expected [N, >=4] points, got {points.shape}")
    n = points.shape[0]
    include_ring = points.shape[1] >= 5
    if include_ring:
        arr = np.zeros(n, dtype=_DTYPE_XYZI_RING)
        arr["x"] = points[:, 0]
        arr["y"] = points[:, 1]
        arr["z"] = points[:, 2]
        arr["intensity"] = points[:, 3]
        arr["ring"] = points[:, 4]
        return FIELD_XYZI_RING, arr.tobytes(), int(_DTYPE_XYZI_RING.itemsize)
    arr = np.zeros(n, dtype=_DTYPE_XYZI)
    arr["x"] = points[:, 0]
    arr["y"] = points[:, 1]
    arr["z"] = points[:, 2]
    arr["intensity"] = points[:, 3]
    return FIELD_XYZI, arr.tobytes(), int(_DTYPE_XYZI.itemsize)


def unpack_points(
    data: bytes,
    point_step: int,
    width: int,
    height: int,
    fields: Sequence[tuple[str, int, int, int]],
) -> np.ndarray:
    """Unpack a PointCloud2 buffer using field name/offset/datatype/count.

    Only FLOAT32 scalar fields are read. Returns [N, K] in field order.
    """
    n = width * height
    if n == 0:
        names = [name for name, _off, datatype, count in fields if datatype == FLOAT32 and count == 1]
        return np.zeros((0, len(names)), dtype=np.float32)
    dtype_fields = []
    used = set()
    for name, offset, datatype, count in fields:
        if datatype != FLOAT32 or count != 1:
            continue
        if offset in used:
            continue
        dtype_fields.append((name, "<f4", offset))
        used.add(offset)
    if not dtype_fields:
        raise ValueError("no FLOAT32 fields to unpack")
    dtype = np.dtype(
        {"names": [n for n, _, _ in dtype_fields],
         "formats": [t for _, t, _ in dtype_fields],
         "offsets": [o for _, _, o in dtype_fields],
         "itemsize": point_step}
    )
    arr = np.frombuffer(data, dtype=dtype, count=n)
    return np.column_stack([arr[name] for name in arr.dtype.names]).astype(np.float32, copy=False)


def make_synthetic_cloud(tick: int, n_ground: int = 800) -> np.ndarray:
    """A clearly synthetic [N, 5] cloud used only when nuScenes-mini is absent."""
    rng = np.random.default_rng(0)
    xs = rng.uniform(-20.0, 20.0, n_ground)
    ys = rng.uniform(-20.0, 20.0, n_ground)
    zs = rng.normal(0.0, 0.04, n_ground)
    intensity = rng.uniform(10.0, 40.0, n_ground)
    ring = np.zeros(n_ground, dtype=np.float32)
    ground = np.stack([xs, ys, zs, intensity, ring], axis=1)

    # Two compact blobs so a viewer can tell the cloud is changing slightly.
    phase = (tick % 200) * 0.02
    blob_a = _blob(8.0 + 0.3 * np.sin(phase), 1.5, 0.6, 120, rng, ring_id=5)
    blob_b = _blob(12.0, -4.0 + 0.2 * np.cos(phase), 0.5, 80, rng, ring_id=7)
    return np.concatenate([ground, blob_a, blob_b], axis=0).astype(np.float32)


def _blob(cx, cy, cz, n, rng, ring_id: int) -> np.ndarray:
    pts = rng.normal(scale=[0.6, 0.4, 0.3], size=(n, 3))
    pts += np.array([cx, cy, cz])
    intensity = rng.uniform(40.0, 80.0, n)
    ring = np.full(n, float(ring_id))
    return np.column_stack([pts, intensity, ring])
