"""Unpack a PointCloud2-like buffer without depending on ROS message imports."""

from __future__ import annotations

from typing import Sequence

import numpy as np

FLOAT32 = 7


def unpack_points(
    data: bytes,
    point_step: int,
    width: int,
    height: int,
    fields: Sequence[tuple[str, int, int, int]],
) -> np.ndarray:
    """Return [N, K] float32 from named FLOAT32 scalar fields, in field order.

    `fields` entries are (name, offset, datatype, count). Non-FLOAT32 or
    non-scalar fields are skipped. Prefer columns named x, y, z, intensity
    first when those names exist; otherwise keep on-wire order.
    """
    n = int(width) * int(height)
    float_fields = [
        (name, offset)
        for name, offset, datatype, count in fields
        if datatype == FLOAT32 and count == 1
    ]
    if not float_fields:
        raise ValueError("PointCloud2 has no FLOAT32 scalar fields")
    preferred = ("x", "y", "z", "intensity", "ring", "time", "timestamp")
    names_present = {name for name, _ in float_fields}
    if {"x", "y", "z", "intensity"} <= names_present:
        ordered = [item for item in float_fields if item[0] in preferred]
        # Stable: preferred names first in the preferred order, then leftovers.
        rank = {name: i for i, name in enumerate(preferred)}
        ordered.sort(key=lambda item: rank.get(item[0], len(preferred)))
        # Unique offsets only.
        seen = set()
        unique = []
        for name, offset in ordered:
            if offset in seen:
                continue
            seen.add(offset)
            unique.append((name, offset))
        float_fields = unique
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
