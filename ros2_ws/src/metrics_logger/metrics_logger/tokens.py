"""Load <run_id>_tokens.jsonl and join on exact (header_stamp_sec, header_stamp_nsec)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _stamp_key(rec: dict[str, Any]) -> tuple[int, int] | None:
    if "header_stamp_sec" in rec and "header_stamp_nsec" in rec:
        sec, nsec = rec["header_stamp_sec"], rec["header_stamp_nsec"]
    else:
        return None
    if sec is None or nsec is None:
        return None
    return (int(sec), int(nsec))


def load_token_index(path: str | Path) -> dict[tuple[int, int], dict[str, Any]]:
    """Map (header_stamp_sec, header_stamp_nsec) -> token_map record. Missing file -> empty."""
    p = Path(path)
    if not p.is_file():
        return {}
    index: dict[tuple[int, int], dict[str, Any]] = {}
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rec = json.loads(line)
            key = _stamp_key(rec)
            if key is not None:
                index[key] = rec
    return index


def token_map_run_id_matches(token_map_run_id: str | None, frame_run_id: str | None) -> bool:
    """True if token-map run_id equals frame run_id or is a prefix at an '_' boundary."""
    if not token_map_run_id or not frame_run_id:
        return False
    if token_map_run_id == frame_run_id:
        return True
    return frame_run_id.startswith(token_map_run_id + "_")


def lookup_sample_token(
    index: dict[tuple[int, int], dict[str, Any]],
    header_stamp_sec: int,
    header_stamp_nsec: int,
    frame_run_id: str | None = None,
) -> str | None:
    rec = index.get((int(header_stamp_sec), int(header_stamp_nsec)))
    if rec is None:
        return None
    if frame_run_id is not None and not token_map_run_id_matches(rec.get("run_id"), frame_run_id):
        return None
    token = rec.get("sample_token")
    if token is None or token == "":
        return None
    return str(token)
