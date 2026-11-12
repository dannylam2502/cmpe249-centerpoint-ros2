"""Unpack a PointCloud2-like buffer without depending on ROS message imports."""

from __future__ import annotations

from typing import Sequence

import numpy as np

FLOAT32 = 7

PREDICTOR_FIELDS = ("x", "y", "z", "intensity", "time_lag")


def unpack_points(
    data: bytes,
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


def unpack_named(
    data: bytes,
    point_step: int,
    width: int,
    height: int,
    fields: Sequence[tuple[str, int, int, int]],
) -> dict[str, np.ndarray]:
    """Return a name -> (N,) float32 map for every FLOAT32 scalar field."""
    n = int(width) * int(height)
    out: dict[str, np.ndarray] = {}
    for name, offset, datatype, count in fields:
        if datatype != FLOAT32 or count != 1:
            continue
        if n == 0:
            out[name] = np.zeros((0,), dtype=np.float32)
            continue
        dtype = np.dtype(
            {"names": [name], "formats": ["<f4"], "offsets": [int(offset)], "itemsize": int(point_step)}
        )
        arr = np.frombuffer(data, dtype=dtype, count=n)
        out[name] = np.asarray(arr[name], dtype=np.float32)
    return out


def unpack_for_predictor(
    data: bytes,
    point_step: int,
    width: int,
    height: int,
    fields: Sequence[tuple[str, int, int, int]],
) -> tuple[np.ndarray, dict[str, bool]]:
    """Return (N, 5) ``x, y, z, intensity, time_lag`` looked up by field name.

    ``ring`` is never used as the 5th column, even if it is the only extra
    field on the wire. Missing intensity or time_lag is padded with 0.
    x, y, z are required.
    """
    named = unpack_named(data, point_step, width, height, fields)
    missing = [name for name in ("x", "y", "z") if name not in named]
    if missing:
        raise ValueError(
            "PointCloud2 is missing required fields "
            + ", ".join(missing)
            + f" (have {sorted(named)})"
        )
    n = int(width) * int(height)
    intensity = named.get("intensity")
    time_lag = named.get("time_lag")
    flags = {
        "missing_intensity": intensity is None,
        "missing_time_lag": time_lag is None,
        "ignored_ring": "ring" in named,
    }
    if intensity is None:
        intensity = np.zeros((n,), dtype=np.float32)
    if time_lag is None:
        time_lag = np.zeros((n,), dtype=np.float32)
    stacked = np.column_stack(
        [named["x"], named["y"], named["z"], intensity, time_lag]
    ).astype(np.float32, copy=False)
    return stacked, flags
