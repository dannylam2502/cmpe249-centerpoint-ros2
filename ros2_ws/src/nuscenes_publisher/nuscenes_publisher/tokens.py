"""Write <run_id>_tokens.jsonl in Ricku's v1 token_map shape (ROS-free)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TextIO


def token_record(
    *,
    run_id: str,
    header_stamp_sec: int,
    header_stamp_nsec: int,
    sample_token: str | None,
) -> dict[str, Any]:
    """One JSONL object: record_type token_map plus the exact v1 fields only."""
    if sample_token is not None:
        sample_token = str(sample_token).strip() or None
    return {
        "record_type": "token_map",
        "run_id": run_id,
        "header_stamp_sec": int(header_stamp_sec),
        "header_stamp_nsec": int(header_stamp_nsec),
        "sample_token": sample_token,
    }


def tokens_path(output_dir: str | Path, run_id: str) -> Path:
    return Path(output_dir) / f"{run_id}_tokens.jsonl"


class TokenLog:
    """Append-only JSONL writer; call close() when the publisher shuts down."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh: TextIO = path.open("w", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh and not self._fh.closed:
            self._fh.close()
