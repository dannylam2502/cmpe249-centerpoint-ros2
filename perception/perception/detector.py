"""OpenPCDet CenterPoint wrapper for single-frame inference.

This module is lazy: importing it does not import torch or OpenPCDet.
Those are loaded when CenterPointDetector is constructed, so StubDetector
users can ignore this file entirely.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .constants import (
    BOX_DIM,
    LABEL_NAMES,
    OPENPCDET_COMMIT,
    PILLAR_CFG_NAME,
    POINT_FEATURE_DIM,
    VOXEL_CFG_NAME,
)

logger = logging.getLogger(__name__)

ModelName = Literal["pillar", "voxel"]
PrecisionName = Literal["fp32", "fp16"]

_PKG_DIR = Path(__file__).resolve().parent
_REPO_DIR = _PKG_DIR.parent
_CONFIGS_DIR = _PKG_DIR / "configs"

_CFG_BY_MODEL = {
    "pillar": PILLAR_CFG_NAME,
    "voxel": VOXEL_CFG_NAME,
}


def default_openpcdet_root() -> Path:
    env = os.environ.get("OPENPCDET_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (_REPO_DIR.parent / "third_party" / "OpenPCDet").resolve()


def default_checkpoint_dir() -> Path:
    env = os.environ.get("CHECKPOINT_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (_REPO_DIR.parent / "checkpoints").resolve()


def default_checkpoint(model: ModelName) -> Path:
    names = {
        "pillar": "cbgs_dyn_pp_centerpoint.pth",
        "voxel": "cbgs_voxel0075_res3d_centerpoint.pth",
    }
    return default_checkpoint_dir() / names[model]


def default_config_path(model: ModelName) -> Path:
    return _CONFIGS_DIR / _CFG_BY_MODEL[model]


def _ensure_openpcdet_on_path(root: Path) -> None:
    root = root.resolve()
    if not (root / "pcdet").is_dir():
        raise FileNotFoundError(
            f"OpenPCDet root {root} has no pcdet/ package. "
            "Clone https://github.com/open-mmlab/OpenPCDet and set OPENPCDET_ROOT. "
            f"Expected pin: {OPENPCDET_COMMIT}. See SETUP_WSL.md."
        )
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)


def _load_cfg(cfg_file: Path) -> Any:
    """Load a model yaml and resolve _BASE_CONFIG_ relative to that file."""
    import yaml
    from easydict import EasyDict
    from pcdet.config import merge_new_config

    cfg_file = cfg_file.resolve()
    with cfg_file.open("r") as f:
        new_config = yaml.safe_load(f)
    # The shipped yamls nest _BASE_CONFIG_ under DATA_CONFIG, and OpenPCDet
    # opens it relative to the CWD. Resolve every level against this file.
    def _resolve_bases(node: Any) -> None:
        if isinstance(node, dict):
            base = node.get("_BASE_CONFIG_")
            if isinstance(base, str) and not Path(base).is_absolute():
                node["_BASE_CONFIG_"] = str(cfg_file.parent / base)
            for val in node.values():
                _resolve_bases(val)

    _resolve_bases(new_config)
    config = EasyDict()
    merge_new_config(config=config, new_config=new_config)
    return config


def _disable_test_shuffle(dataset_cfg: Any) -> None:
    """Official yaml shuffles points at test time. Disable it for stable inference."""
    processors = dataset_cfg.get("DATA_PROCESSOR", [])
    for proc in processors:
        if proc.get("NAME") == "shuffle_points":
            enabled = proc.get("SHUFFLE_ENABLED")
            if enabled is not None:
                enabled["test"] = False


def _load_data_to_device(batch_dict: dict, device) -> dict:
    """Like OpenPCDet load_data_to_gpu, but honors an arbitrary torch device."""
    import torch

    skip = {
        "frame_id",
        "metadata",
        "calib",
        "image_paths",
        "ori_shape",
        "img_process_infos",
    }
    for key, val in list(batch_dict.items()):
        if key in skip:
            continue
        if not isinstance(val, np.ndarray):
            continue
        if key == "image_shape":
            batch_dict[key] = torch.from_numpy(val).int().to(device)
        else:
            batch_dict[key] = torch.from_numpy(val).float().to(device)
    return batch_dict


class CenterPointDetector:
    """Official OpenPCDet CenterPoint, wrapped for a single LiDAR frame.

    Parameters
    ----------
    model:
        ``'pillar'`` — DynPillarVFE CenterPoint-PointPillar
        (cbgs_dyn_pp_centerpoint).
        ``'voxel'`` — MeanVFE + VoxelResBackBone8x, voxel size 0.075
        (cbgs_voxel0075_res3d_centerpoint). Needs spconv.
    ckpt:
        Path to the matching ``.pth``. Defaults to
        ``$CHECKPOINT_DIR/cbgs_dyn_pp_centerpoint.pth`` or
        ``.../cbgs_voxel0075_res3d_centerpoint.pth``.
    precision:
        ``'fp32'`` or ``'fp16'``. fp16 uses CUDA AMP around the forward
        pass; weights stay fp32. Official NMS is still GPU fp32.
    device:
        Must be ``'cuda'`` (or a cuda index such as ``'cuda:0'``). The
        official configs set ``NMS_TYPE: nms_gpu``, which requires the
        OpenPCDet CUDA extensions; CPU inference is not supported.
    openpcdet_root:
        Checkout of OpenPCDet (must include a built ``pcdet`` package).
    config_path:
        Override the shipped yaml. Rarely needed.
    score_thresh:
        Optional override of the yaml ``DENSE_HEAD.POST_PROCESSING.SCORE_THRESH``
        (official default 0.1). Applied only if you want a different cutoff
        at construction time by editing the already-built head; by default
        the yaml value is left alone.
    """

    def __init__(
        self,
        model: ModelName = "pillar",
        ckpt: str | os.PathLike | None = None,
        precision: PrecisionName = "fp32",
        device: str = "cuda",
        openpcdet_root: str | os.PathLike | None = None,
        config_path: str | os.PathLike | None = None,
    ) -> None:
        if model not in ("pillar", "voxel"):
            raise ValueError(f"model must be 'pillar' or 'voxel', got {model!r}")
        if precision not in ("fp32", "fp16"):
            raise ValueError(f"precision must be 'fp32' or 'fp16', got {precision!r}")
        if not str(device).startswith("cuda"):
            raise ValueError(
                "CenterPointDetector requires a CUDA device; official configs "
                f"use nms_gpu. Got device={device!r}. Use StubDetector for CPU."
            )

        self.model_name = model
        self.precision = precision
        self.device_str = device
        self.label_names = list(LABEL_NAMES)

        root = Path(openpcdet_root).expanduser().resolve() if openpcdet_root else default_openpcdet_root()
        self.openpcdet_root = root
        _ensure_openpcdet_on_path(root)

        ckpt_path = Path(ckpt).expanduser().resolve() if ckpt else default_checkpoint(model)
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}. See CHECKPOINTS.md and SETUP_WSL.md."
            )
        self.ckpt = ckpt_path

        cfg_path = Path(config_path).expanduser().resolve() if config_path else default_config_path(model)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config not found: {cfg_path}")
        self.config_path = cfg_path

        try:
            import torch
            from pcdet.datasets.dataset import DatasetTemplate
            from pcdet.models import build_network
        except ImportError as exc:
            raise ImportError(
                "CenterPointDetector needs a built OpenPCDet stack (torch, "
                "spconv for voxel, and `python setup.py develop`). "
                "See SETUP_WSL.md. Until then, use StubDetector."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError(
                "torch.cuda.is_available() is False. CenterPointDetector "
                "cannot run on this machine. Use StubDetector, or finish "
                "the WSL CUDA setup in SETUP_WSL.md."
            )

        self._torch = torch
        self.device = torch.device(device)

        cfg = _load_cfg(cfg_path)
        _disable_test_shuffle(cfg.DATA_CONFIG)
        self.cfg = cfg
        self.class_names = list(cfg.CLASS_NAMES)
        if self.class_names != LABEL_NAMES:
            raise RuntimeError(
                f"Unexpected CLASS_NAMES in {cfg_path}: {self.class_names}. "
                f"Frozen API expects {LABEL_NAMES}."
            )

        # DatasetTemplate wires PointFeatureEncoder + DataProcessor (no dataloader).
        self._dataset = DatasetTemplate(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=self.class_names,
            training=False,
            root_path=root / "data" / "nuscenes",
            logger=logger,
        )
        self._net = build_network(
            model_cfg=cfg.MODEL,
            num_class=len(self.class_names),
            dataset=self._dataset,
        )
        self._net.load_params_from_file(filename=str(ckpt_path), logger=logger, to_cpu=True)
        self._net.to(self.device)
        self._net.eval()
        if precision == "fp16":
            self._install_fp16_head_hooks()

    def _install_fp16_head_hooks(self) -> None:
        """Cast every CenterHead SeparateHead output back to fp32.

        Under CUDA autocast the conv heads emit fp16 maps. CenterHead then
        decodes boxes (sigmoid, topk, exp on dims, atan2 on rot) and runs
        OpenPCDet's custom ``nms_gpu`` / iou3d CUDA kernels, which read
        ``float*``. Casting at the head boundary keeps all of the decode and
        NMS in fp32, so fp16 changes only the network's matmul/conv math.
        """
        head = getattr(self._net, "dense_head", None)
        heads = getattr(head, "heads_list", None)
        if heads is None:
            raise RuntimeError("fp16 path expects a CenterHead with heads_list")

        def _to_fp32(_module, _inputs, output):
            return {k: v.float() for k, v in output.items()}

        self._fp16_hooks = [h.register_forward_hook(_to_fp32) for h in heads]

    def _prepare_batch(self, points: np.ndarray) -> dict:
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != POINT_FEATURE_DIM:
            raise ValueError(
                f"points must have shape (N, {POINT_FEATURE_DIM}) "
                f"(x, y, z, intensity, time_lag) in the LiDAR frame; "
                f"got {points.shape}. Single-sweep callers should pad "
                "time_lag=0. Multi-sweep aggregation is documented in "
                "perception.sweeps and IO_SPEC.md."
            )
        data_dict = self._dataset.prepare_data(
            data_dict={"points": points, "frame_id": "live"}
        )
        batch = self._dataset.collate_batch([data_dict])
        return _load_data_to_device(batch, self.device)

    def _forward(self, batch: dict) -> list[dict]:
        """Network forward + OpenPCDet post-processing on a prepared batch.

        fp32: plain forward. fp16: the whole ``net.forward`` runs under
        ``torch.autocast('cuda', dtype=torch.float16)``. Autocast runs
        conv/linear/matmul in fp16 and keeps its fp32-list ops (e.g.
        reductions, softmax, norms' statistics) in fp32; weights stay fp32.
        Head outputs are cast to fp32 by ``_install_fp16_head_hooks`` so box
        decode and the custom NMS CUDA kernels see fp32. Point voxelization
        (preprocessing) is numpy/CPU and unaffected.
        """
        torch = self._torch
        with torch.no_grad():
            if self.precision == "fp16":
                with torch.autocast("cuda", dtype=torch.float16):
                    pred_dicts, _ = self._net.forward(batch)
            else:
                pred_dicts, _ = self._net.forward(batch)
        return pred_dicts

    def predict(self, points: np.ndarray) -> dict[str, Any]:
        """Run CenterPoint on one already-aggregated LiDAR frame.

        Parameters
        ----------
        points:
            ``(N, 5)`` float array, columns ``(x, y, z, intensity, time_lag)``,
            in the LIDAR_TOP / OpenPCDet frame (x forward, y left, z up).
            For the official 10-sweep models, ``time_lag`` is seconds behind
            the keyframe (0 for the current sweep). Use
            :func:`perception.sweeps.load_nuscenes_lidar` to build this array.

        Returns
        -------
        dict with:
            boxes: ``(M, 9)`` float32, ``(x, y, z, dx, dy, dz, yaw, vx, vy)``
                meters / radians / m/s, same LiDAR frame. See IO_SPEC.md.
            scores: ``(M,)`` float32
            labels: ``(M,)`` int32, **0-based** index into ``label_names``
                (OpenPCDet's raw head is 1-based; this wrapper subtracts 1).
            label_names: the 10 nuScenes class names in frozen order.
        """
        batch = self._prepare_batch(points)
        pred = self._forward(batch)[0]
        boxes = pred["pred_boxes"].detach().float().cpu().numpy().astype(np.float32)
        scores = pred["pred_scores"].detach().float().cpu().numpy().astype(np.float32)
        labels_1based = pred["pred_labels"].detach().cpu().numpy().astype(np.int32)

        if boxes.size == 0:
            boxes = np.zeros((0, BOX_DIM), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int32)
        else:
            if boxes.shape[1] == 7:
                # Defensive: some CenterPoint heads can omit velocity.
                vel = np.zeros((boxes.shape[0], 2), dtype=np.float32)
                boxes = np.concatenate([boxes, vel], axis=1)
            elif boxes.shape[1] != BOX_DIM:
                raise RuntimeError(
                    f"Unexpected pred_boxes shape {boxes.shape}; expected (M, 7) or (M, 9)."
                )
            # OpenPCDet CenterHead adds +1 so that car=1. Convert to 0-based.
            labels = labels_1based - 1
            if np.any(labels < 0) or np.any(labels >= len(LABEL_NAMES)):
                raise RuntimeError(f"Label id out of range after converting from 1-based: {labels}")

        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "label_names": list(LABEL_NAMES),
        }
