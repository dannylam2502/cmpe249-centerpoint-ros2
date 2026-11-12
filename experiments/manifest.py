"""Run-manifest helpers: config, git commit, checkpoint hash, split, time, machine."""

from __future__ import annotations

import hashlib
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

USER_TZ = ZoneInfo("America/Los_Angeles")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def git_commit(repo_dir: str | Path | None = None) -> Optional[str]:
    cwd = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def git_dirty(repo_dir: str | Path | None = None) -> Optional[bool]:
    cwd = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(result.stdout.strip())


def resolve_checkpoint_sha256(value: Optional[str]) -> Optional[str]:
    """Accept a hex digest or a path to the weight file."""
    if value is None or value == "":
        return None
    candidate = Path(value)
    if candidate.is_file():
        return sha256_file(candidate)
    cleaned = value.strip().lower().replace("sha256:", "")
    if all(c in "0123456789abcdef" for c in cleaned) and len(cleaned) == 64:
        return cleaned
    raise ValueError(
        "checkpoint SHA256 must be a 64-char hex digest or a path to an existing file, "
        f"got {value!r}"
    )


def now_timestamps(when: Optional[datetime] = None) -> dict[str, str]:
    instant = when or datetime.now(timezone.utc)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    utc = instant.astimezone(timezone.utc)
    local = instant.astimezone(USER_TZ)
    return {
        "utc": utc.isoformat(),
        "america_los_angeles": local.isoformat(),
        "timezone_label": "America/Los_Angeles",
    }


def detect_machine() -> dict[str, Any]:
    gpu_name, gpu_mem_mib = _nvidia_smi()
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": platform.processor() or platform.machine(),
        "gpu_name": gpu_name,
        "gpu_mem_total_mib": gpu_mem_mib,
    }


def _nvidia_smi() -> tuple[Optional[str], Optional[int]]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None, None
    line = result.stdout.strip().splitlines()
    if not line:
        return None, None
    parts = [p.strip() for p in line[0].split(",")]
    name = parts[0] if parts else None
    mem = None
    if len(parts) > 1:
        try:
            mem = int(float(parts[1]))
        except ValueError:
            mem = None
    return name, mem


def build_manifest(
    *,
    version: str,
    eval_set: str,
    dataroot: Optional[str] = None,
    result_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    eval_config: str = "detection_cvpr_2019",
    run_config: Optional[str] = None,
    extra_config: Optional[Mapping[str, Any]] = None,
    checkpoint_sha256: Optional[str] = None,
    git_repo: Optional[str] = None,
    dummy: bool = False,
    dummy_mode: Optional[str] = None,
    status: str = "ok",
    notes: Optional[str] = None,
    machine: Optional[Mapping[str, Any]] = None,
    timestamps: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    result_sha = None
    if result_path and Path(result_path).is_file():
        result_sha = sha256_file(result_path)

    split_caveat = None
    if version == "v1.0-mini" or eval_set in {"mini_val", "mini_train"}:
        split_caveat = (
            "mini_val is 2 scenes (scene-0103, scene-0916), commonly ~81 keyframe "
            "samples; mini numbers are noisy and are not zoo-comparable."
        )

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "status": status,
        "dummy": bool(dummy),
        "label": "DUMMY/harness test — not a result" if dummy else "official-eval",
        "dummy_mode": dummy_mode if dummy else None,
        "config": {
            "run_config": run_config,
            "eval_config": eval_config,
            **dict(extra_config or {}),
        },
        "checkpoint_sha256": checkpoint_sha256,
        "git_commit": git_commit(git_repo),
        "git_dirty": git_dirty(git_repo),
        "split": {
            "version": version,
            "eval_set": eval_set,
            "caveat": split_caveat,
        },
        "dataroot": str(Path(dataroot).resolve()) if dataroot else None,
        "result_path": str(Path(result_path).resolve()) if result_path else None,
        "result_sha256": result_sha,
        "output_dir": str(Path(output_dir).resolve()) if output_dir else None,
        "timestamp": dict(timestamps or now_timestamps()),
        "machine": dict(machine or detect_machine()),
        "notes": notes,
        "hostname_user": os.environ.get("USER") or os.environ.get("USERNAME"),
    }
    return manifest
