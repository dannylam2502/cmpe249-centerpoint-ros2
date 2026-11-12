"""ROS-facing factory for StubDetector / CenterPointDetector.

``create_predictor`` is the entry point Horse's ``centerpoint_node`` should
import from the ``perception`` package. It does **not** consult
``CHECKPOINT_DIR``, ``OPENPCDET_ROOT``, or packaged default weight paths.
The caller must pass checkpoint and config paths explicitly (generic
``ckpt`` / ``cfg``, or launch-style ``ckpt_*`` / ``cfg_*``).
"""

from __future__ import annotations

import os
from typing import Any

from .stub import StubDetector

SUPPORTED_MODELS = ("pillar", "voxel0075", "voxel01", "stub")

# Factory model name -> CenterPointDetector constructor name.
_DETECTOR_MODEL = {
    "pillar": "pillar",
    "voxel0075": "voxel",
}

_STUB_MODEL = {
    "stub": "pillar",
    "pillar": "pillar",
    "voxel0075": "voxel",
}


def _optional_path(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def resolve_explicit_paths(
    model: str,
    ckpt: str | os.PathLike | None = None,
    cfg: str | os.PathLike | None = None,
    *,
    config_path: str | os.PathLike | None = None,
    ckpt_pillar: str | os.PathLike | None = None,
    cfg_pillar: str | os.PathLike | None = None,
    ckpt_voxel0075: str | os.PathLike | None = None,
    cfg_voxel0075: str | os.PathLike | None = None,
    ckpt_voxel01: str | os.PathLike | None = None,
    cfg_voxel01: str | os.PathLike | None = None,
    **_: Any,
) -> tuple[str | None, str | None]:
    """Pick explicit ckpt/cfg for ``model``. No env or packaged defaults.

    Model-specific launch args (``ckpt_pillar``, ``cfg_voxel0075``, …) win
    over the generic ``ckpt`` / ``cfg`` / ``config_path`` arguments.
    """
    specific_ckpt, specific_cfg = {
        "pillar": (ckpt_pillar, cfg_pillar),
        "voxel0075": (ckpt_voxel0075, cfg_voxel0075),
        "voxel01": (ckpt_voxel01, cfg_voxel01),
        "stub": (None, None),
    }.get(model, (None, None))
    resolved_ckpt = _optional_path(specific_ckpt) or _optional_path(ckpt)
    resolved_cfg = (
        _optional_path(specific_cfg)
        or _optional_path(cfg)
        or _optional_path(config_path)
    )
    return resolved_ckpt, resolved_cfg


def create_predictor(
    model: str,
    ckpt: str | os.PathLike | None = None,
    precision: str = "fp32",
    device: str = "cuda",
    allow_stub: bool = False,
    cfg: str | os.PathLike | None = None,
    **kwargs: Any,
) -> Any:
    """Return an object with a ``predict()`` method for the ROS node.

    Parameters
    ----------
    model:
        ``'pillar'``, ``'voxel0075'``, ``'voxel01'``, or ``'stub'``.
        ``'voxel01'`` raises ``NotImplementedError`` until after the
        Nov 15 voxel 0.075 go/no-go. Unknown names raise ``ValueError``.
    ckpt, cfg:
        Explicit generic checkpoint and config paths. Launch-style
        ``ckpt_pillar`` / ``cfg_pillar`` / ``ckpt_voxel0075`` /
        ``cfg_voxel0075`` (and the voxel01 pair) in ``kwargs`` are also
        accepted and preferred when they match ``model``.
    allow_stub:
        If true, return ``StubDetector`` when a real model cannot be
        constructed (missing paths, missing weights, no CUDA, …).
        If false (the default), those failures raise. ``model='stub'``
        always returns the stub, even when ``allow_stub`` is false.
        Never mix stub boxes into a recorded eval.
    """
    if model not in SUPPORTED_MODELS:
        hint = " Use 'voxel0075' for the 0.075 checkpoint." if model == "voxel" else ""
        raise ValueError(
            f"model must be one of {SUPPORTED_MODELS}, got {model!r}.{hint}"
        )
    if model == "voxel01":
        raise NotImplementedError(
            "model='voxel01' is not wired until after the Nov 15 voxel 0.075 "
            "go/no-go. Use model='voxel0075' or model='stub'."
        )
    if model == "stub":
        return StubDetector(
            model="pillar",
            ckpt=_optional_path(ckpt),
            precision=precision,
            device=device,
        )

    resolved_ckpt, resolved_cfg = resolve_explicit_paths(
        model, ckpt, cfg, **kwargs
    )
    if not resolved_ckpt or not resolved_cfg:
        if allow_stub:
            return StubDetector(
                model=_STUB_MODEL[model],
                ckpt=resolved_ckpt,
                precision=precision,
                device=device,
            )
        missing = []
        if not resolved_ckpt:
            missing.append(f"ckpt (or ckpt_{model})")
        if not resolved_cfg:
            missing.append(f"cfg (or cfg_{model})")
        raise ValueError(
            "create_predictor requires explicit checkpoint and config paths "
            f"for model={model!r}; missing {', '.join(missing)}. "
            "No CHECKPOINT_DIR / OPENPCDET_ROOT / packaged default paths "
            "are consulted. Pass ckpt= and cfg=, or launch-style ckpt_* / "
            "cfg_* arguments. Set allow_stub=True only for bring-up."
        )

    try:
        from .detector import CenterPointDetector

        return CenterPointDetector(
            model=_DETECTOR_MODEL[model],
            ckpt=resolved_ckpt,
            precision=precision,
            device=device,
            config_path=resolved_cfg,
        )
    except Exception:
        if allow_stub:
            return StubDetector(
                model=_STUB_MODEL[model],
                ckpt=resolved_ckpt,
                precision=precision,
                device=device,
            )
        raise
