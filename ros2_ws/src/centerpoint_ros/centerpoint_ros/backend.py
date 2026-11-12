"""Load Cap's perception predictor. Never silently substitute stub boxes."""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Protocol

import numpy as np

from centerpoint_ros.stub_backend import EmptyPredictor, StubPredictor

HIDDEN_MODELS = frozenset({"voxel01"})
FACTORY_MODELS = frozenset({"pillar", "voxel0075", "voxel01", "stub"})
ROS_MODELS = frozenset({"pillar", "voxel", "stub"})


class Predictor(Protocol):
    def predict(self, points: np.ndarray) -> dict: ...


class PredictorLoadError(RuntimeError):
    """Raised when the perception module cannot be loaded and stub use is not allowed."""


def resolve_predictor_model(
    ros_model: str,
    eval_model: str = "",
    force_stub: bool = False,
) -> str:
    """Return the model name passed to create_predictor.

    voxel01 stays hidden (Cap raises NotImplementedError until after Nov 15).
    Bare 'voxel' is rejected. A voxel ROS node with an empty eval_model is
    mapped to voxel0075 for the factory call.
    """
    if force_stub:
        return "stub"
    ev = (eval_model or "").strip()
    if ev == "voxel01" or ev in HIDDEN_MODELS:
        raise NotImplementedError(
            "voxel01 is not exposed in this ROS wrapper yet "
            "(perception.create_predictor raises NotImplementedError until "
            "after Nov 15). Use eval_model:=voxel0075."
        )
    if ev == "voxel":
        raise ValueError(
            "bare 'voxel' is not a predictor model; use eval_model:=voxel0075"
        )
    if ev in FACTORY_MODELS:
        return ev
    if ev:
        raise ValueError(
            f"unknown eval_model {ev!r}; expected pillar, voxel0075, or stub"
        )
    if ros_model == "pillar":
        return "pillar"
    if ros_model == "voxel":
        return "voxel0075"
    if ros_model == "stub":
        return "stub"
    raise ValueError(f"model must be pillar or voxel, got {ros_model!r}")


def _call_create_predictor(fn, kwargs: dict[str, Any]):
    try:
        params = inspect.signature(fn).parameters
        accepted = {k: v for k, v in kwargs.items() if k in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )}
        # If the factory is a plain function with VAR_KEYWORD or exact names,
        # pass only known params unless it is *args **kwargs.
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if has_var_kw:
            return fn(**kwargs)
        accepted = {k: v for k, v in kwargs.items() if k in params}
        return fn(**accepted)
    except (TypeError, ValueError):
        # Fallback: documented positional/keyword form.
        return fn(
            kwargs.get("model"),
            cfg=kwargs.get("cfg"),
            ckpt=kwargs.get("ckpt"),
            precision=kwargs.get("precision", "fp32"),
            device=kwargs.get("device", "cuda"),
            allow_stub=kwargs.get("allow_stub", False),
        )


def _constructor_model(predictor_model: str) -> str:
    """CenterPointDetector / StubDetector historically take pillar|voxel."""
    if predictor_model in {"voxel0075", "voxel01"}:
        return "voxel"
    return predictor_model


def load_predictor(
    module_name: str,
    *,
    ros_model: str,
    eval_model: str = "",
    precision: str = "fp32",
    device: str = "cuda",
    cfg: str | None = None,
    ckpt: str | None = None,
    ckpt_pillar: str | None = None,
    cfg_pillar: str | None = None,
    ckpt_voxel0075: str | None = None,
    cfg_voxel0075: str | None = None,
    allow_stub: bool = False,
    force_stub: bool = False,
    logger: Any,
) -> tuple[Predictor, bool]:
    """Return (predictor, used_stub).

    Prefers ``perception.create_predictor``. When the ROS param is
    ``model:=voxel``, the factory is called with ``model='voxel0075'``
    (bare ``'voxel'`` is rejected by Cap). Launch-style kwargs
    ``ckpt_pillar`` / ``cfg_pillar`` / ``ckpt_voxel0075`` /
    ``cfg_voxel0075`` are forwarded (or generic ``ckpt`` / ``cfg``).
    No env lookup is performed here or in the factory.

    For stub integration: ``create_predictor('stub', device='cpu')``
    (model='stub' always returns StubDetector, even if allow_stub is false).

    Import or API failure without ``allow_stub`` raises PredictorLoadError.
    The in-tree StubPredictor is a last resort only when allow_stub is true;
    it never appears as a silent fallback.
    """
    # model='stub' is an explicit request (Cap returns StubDetector even when
    # allow_stub is false). force_stub maps to that name; it is not a silent
    # fallback. allow_stub still controls fallback when a real model fails.
    predictor_model = resolve_predictor_model(ros_model, eval_model, force_stub=force_stub)
    if force_stub:
        logger.warn(
            "force_stub:=true: calling create_predictor('stub', device='cpu'). "
            "Boxes are synthetic and must not go in an eval table."
        )
    cfg = cfg or None
    ckpt = ckpt or None
    path_kwargs = {
        "ckpt": ckpt,
        "cfg": cfg,
        "ckpt_pillar": ckpt_pillar or None,
        "cfg_pillar": cfg_pillar or None,
        "ckpt_voxel0075": ckpt_voxel0075 or None,
        "cfg_voxel0075": cfg_voxel0075 or None,
    }
    path_kwargs = {k: v for k, v in path_kwargs.items() if v}
    device_for_call = "cpu" if predictor_model == "stub" else device

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        return _unavailable(
            f"Could not import perception module '{module_name}' ({exc}).",
            allow_stub,
            logger,
        )

    if hasattr(module, "create_predictor"):
        kwargs = {
            "model": predictor_model,
            "precision": precision,
            "device": device_for_call,
            # model='stub' does not require allow_stub; keep the caller's flag
            # so a real-model bring-up can still fall back explicitly.
            "allow_stub": allow_stub,
            **path_kwargs,
        }
        try:
            predictor = _call_create_predictor(module.create_predictor, kwargs)
        except NotImplementedError:
            raise
        except Exception as exc:  # noqa: BLE001
            return _unavailable(
                f"{module_name}.create_predictor(...) failed ({exc}).",
                allow_stub,
                logger,
            )
        used_stub = _is_stub_predictor(predictor) or predictor_model == "stub"
        logger.info(
            f"Loaded {module_name}.create_predictor(model={predictor_model!r}, "
            f"precision={precision}, device={device_for_call}, "
            f"allow_stub={kwargs['allow_stub']}). used_stub={used_stub}"
        )
        return predictor, used_stub

    # Factory not present yet: try documented classes on the package.
    if predictor_model == "stub" or force_stub:
        stub = _try_cap_stub(module, module_name, _constructor_model(predictor_model), logger)
        if stub is not None:
            return stub, True
        return _unavailable(
            f"{module_name} has no create_predictor and no StubDetector.",
            allow_stub,
            logger,
        )

    detector_cls = getattr(module, "CenterPointDetector", None)
    if detector_cls is None:
        # Common layout: perception.detector.CenterPointDetector
        detector_mod = getattr(module, "detector", None)
        detector_cls = getattr(detector_mod, "CenterPointDetector", None) if detector_mod else None
    if detector_cls is not None:
        ctor_model = _constructor_model(predictor_model)
        try:
            predictor = _construct_detector(
                detector_cls, ctor_model, cfg, ckpt, precision, device
            )
        except Exception as exc:  # noqa: BLE001
            return _unavailable(
                f"{module_name} CenterPointDetector(...) failed ({exc}).",
                allow_stub,
                logger,
            )
        logger.info(
            f"Loaded {module_name} CenterPointDetector(model={ctor_model}, "
            f"precision={precision}, device={device})."
        )
        return predictor, False

    if hasattr(module, "predict"):
        logger.warn(
            f"{module_name} has predict() but no create_predictor(); "
            "using the module-level function. Two namespaced models may share state."
        )
        return module, False

    return _unavailable(
        f"Module '{module_name}' has neither create_predictor nor a detector class.",
        allow_stub,
        logger,
    )


def _construct_detector(cls, model, cfg, ckpt, precision, device):
    kwargs = {
        "model": model,
        "precision": precision,
        "device": device,
    }
    if ckpt:
        kwargs["ckpt"] = ckpt
    if cfg:
        kwargs["config_path"] = cfg
        kwargs["cfg"] = cfg
    try:
        params = inspect.signature(cls).parameters
        has_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if not has_var:
            kwargs = {k: v for k, v in kwargs.items() if k in params}
        return cls(**kwargs)
    except TypeError:
        return cls(model=model, ckpt=ckpt, precision=precision, device=device)


def _try_cap_stub(module, module_name, ctor_model, logger):
    stub_cls = getattr(module, "StubDetector", None)
    if stub_cls is None:
        stub_mod = getattr(module, "stub", None)
        stub_cls = getattr(stub_mod, "StubDetector", None) if stub_mod else None
    if stub_cls is None:
        return None
    try:
        try:
            inst = stub_cls(model=ctor_model)
        except TypeError:
            inst = stub_cls()
    except Exception:
        return None
    logger.info(f"Loaded {module_name} StubDetector (synthetic boxes).")
    return inst


def _unavailable(reason: str, allow_stub: bool, logger) -> tuple[Predictor, bool]:
    if allow_stub:
        logger.warn(
            reason
            + " Using the SYNTHETIC in-tree stub backend. "
            "Boxes are not CenterPoint output and must be flagged used_stub."
        )
        return StubPredictor(), True
    raise PredictorLoadError(
        reason
        + " Set allow_stub:=true to use Cap's StubDetector / the in-tree stub "
        "(synthetic, not for eval), or fail_soft:=true to publish empty arrays."
    )


def _is_stub_predictor(predictor: Any) -> bool:
    if predictor is None:
        return False
    if bool(getattr(predictor, "is_stub", False)):
        return True
    return type(predictor).__name__ in {"StubDetector", "StubPredictor"}
