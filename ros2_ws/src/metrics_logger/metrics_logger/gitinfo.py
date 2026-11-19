"""Best-effort git provenance. Missing repo -> (None, None)."""

from __future__ import annotations

import subprocess
from pathlib import Path


def read_git(cwd: str | Path | None) -> tuple[str | None, bool | None]:
    if cwd is None:
        return None, None
    root = Path(cwd)
    if not root.exists():
        return None, None
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None, None
    if not head:
        return None, None
    return head, bool(dirty_out.strip())
