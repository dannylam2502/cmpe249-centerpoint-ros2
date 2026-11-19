"""Resolve run-metadata model vs the ROS detector param (ROS-free)."""

from __future__ import annotations

ALLOWED_MODELS = {"pillar", "voxel0075", "voxel01"}
ROS_MODEL_PARAMS = {"pillar", "voxel"}
VOXEL_VARIANTS = {"voxel0075", "voxel01"}

_BARE_VOXEL_MSG = (
    "metrics_logger: run metadata model must not be the bare ROS param 'voxel'. "
    "A voxel run requires eval_model:=voxel0075 or eval_model:=voxel01 "
    "(the ROS detector param stays model:=voxel). "
    "The ROS param may be recorded separately as ros_model_param='voxel'."
)

_MISSING_EVAL_MSG = (
    "metrics_logger: eval_model is required for a voxel run "
    "(ros_model_param='voxel'). Set eval_model:=voxel0075 or "
    "eval_model:=voxel01. A bare 'voxel' is rejected."
)


class EvalModelError(ValueError):
    """Raised when eval_model is missing, bare 'voxel', or inconsistent."""


def _norm(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def resolve_run_model(
    eval_model: str | None, ros_model_param: str | None
) -> tuple[str, str | None]:
    """Return (run_metadata_model, ros_model_param).

    The ROS detector param stays pillar|voxel. Run metadata `model` must be
    one of pillar|voxel0075|voxel01. Bare 'voxel' is always rejected. A voxel
    run without a specific eval_model is rejected.
    """
    ev = _norm(eval_model)
    ros = _norm(ros_model_param)

    if ev == "voxel":
        raise EvalModelError(_BARE_VOXEL_MSG)

    if ros is not None and ros not in ROS_MODEL_PARAMS:
        raise EvalModelError(
            f"metrics_logger: ros_model_param must be 'pillar' or 'voxel', not {ros!r}."
        )

    if ros == "voxel":
        if ev is None:
            raise EvalModelError(_MISSING_EVAL_MSG)
        if ev not in VOXEL_VARIANTS:
            raise EvalModelError(
                f"metrics_logger: for a voxel run, eval_model must be "
                f"'voxel0075' or 'voxel01', not {ev!r}. {_BARE_VOXEL_MSG}"
            )
        return ev, "voxel"

    # ros is pillar or unset
    if ev is None:
        return "pillar", ros if ros is not None else "pillar"

    if ev not in ALLOWED_MODELS:
        raise EvalModelError(
            f"metrics_logger: eval_model must be one of "
            f"{sorted(ALLOWED_MODELS)}, not {ev!r}."
        )
    if ev == "pillar":
        if ros is None:
            return "pillar", "pillar"
        if ros != "pillar":
            raise EvalModelError(
                f"metrics_logger: ros_model_param={ros!r} is inconsistent "
                "with eval_model='pillar'."
            )
        return "pillar", "pillar"
    # ev is a voxel variant but ros is pillar (or would have returned above)
    if ros == "pillar":
        raise EvalModelError(
            f"metrics_logger: ros_model_param='pillar' is inconsistent with "
            f"eval_model={ev!r}; expected ros_model_param='voxel' and "
            "a voxel detector."
        )
    return ev, "voxel"
