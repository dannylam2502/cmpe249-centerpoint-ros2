"""Load Cap's perception predictor, or fall back to the in-tree stub."""

from __future__ import annotations

import importlib
from typing import Any, Protocol

import numpy as np

from centerpoint_ros.stub_backend import StubPredictor


class Predictor(Protocol):
    def predict(self, points: np.ndarray) -> dict: ...


def load_predictor(
    module_name: str, model: str, precision: str, logger: Any
) -> tuple[Predictor, bool]:
    """Return (predictor, used_stub).

    Prefers `create_predictor(model, precision)` on the named module, then a
    module-level `predict`. Import failure or a missing API yields the stub.
    """
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        logger.warn(
            f"Could not import perception module '{module_name}' ({exc}). "
            "Using the SYNTHETIC stub backend. Boxes are not CenterPoint output."
        )
        return StubPredictor(), True

    if hasattr(module, "create_predictor"):
        predictor = module.create_predictor(model=model, precision=precision)
        logger.info(
            f"Loaded {module_name}.create_predictor(model={model}, precision={precision})."
        )
        return predictor, False

    if hasattr(module, "predict"):
        logger.warn(
            f"{module_name} has predict() but no create_predictor(); "
            "using the module-level function. Two namespaced models may share state."
        )
        return module, False

    logger.warn(
        f"Module '{module_name}' has neither create_predictor nor predict. "
        "Using the SYNTHETIC stub backend."
    )
    return StubPredictor(), True
