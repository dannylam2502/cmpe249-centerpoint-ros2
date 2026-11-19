"""Tests for perception.create_predictor. Numpy only; no GPU required."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from perception import LABEL_NAMES, StubDetector, create_predictor
from perception.factory import resolve_explicit_paths
from perception.stub import STUB_BOXES, STUB_LABELS, STUB_SCORES

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "samples" / "sample_frame.npy"
PILLAR_CFG = REPO / "perception" / "configs" / "cbgs_dyn_pp_centerpoint.yaml"
VOXEL_CFG = REPO / "perception" / "configs" / "cbgs_voxel0075_res3d_centerpoint.yaml"


@pytest.fixture
def fake_openpcdet_root(tmp_path, monkeypatch):
    """Satisfy CenterPointDetector's OpenPCDet root check without a real checkout.

    The constructor calls _ensure_openpcdet_on_path before it checks whether
    the checkpoint file exists, so path-selection tests would otherwise fail
    on the root check when OPENPCDET_ROOT is unset and the repo has no
    third_party/OpenPCDet. A stub <root>/pcdet/ directory is enough for that
    check; the tests still assert the missing-ckpt FileNotFoundError.
    """
    root = tmp_path / "fake_openpcdet"
    (root / "pcdet").mkdir(parents=True)
    monkeypatch.setenv("OPENPCDET_ROOT", str(root))
    return root


def test_stub_model_returns_stub_without_allow_stub():
    det = create_predictor(model="stub", allow_stub=False)
    assert isinstance(det, StubDetector)
    points = np.load(SAMPLE)
    out = det.predict(points)
    np.testing.assert_array_equal(out["boxes"], STUB_BOXES)
    np.testing.assert_array_equal(out["scores"], STUB_SCORES)
    np.testing.assert_array_equal(out["labels"], STUB_LABELS)
    assert out["label_names"] == LABEL_NAMES


def test_unknown_model_raises_value_error():
    with pytest.raises(ValueError, match="must be one of"):
        create_predictor(model="pointpillar")
    with pytest.raises(ValueError, match="voxel0075"):
        create_predictor(model="voxel")


def test_voxel01_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="Nov 15"):
        create_predictor(model="voxel01")
    with pytest.raises(NotImplementedError, match="not wired"):
        create_predictor(
            model="voxel01",
            allow_stub=True,
            ckpt_voxel01="/no/such.pth",
            cfg_voxel01="/no/such.yaml",
        )


def test_real_model_without_paths_raises_and_ignores_env(monkeypatch, tmp_path):
    fake_dir = tmp_path / "ckpts"
    fake_dir.mkdir()
    (fake_dir / "cbgs_dyn_pp_centerpoint.pth").write_bytes(b"not-a-real-ckpt")
    monkeypatch.setenv("CHECKPOINT_DIR", str(fake_dir))
    monkeypatch.setenv("OPENPCDET_ROOT", str(tmp_path / "OpenPCDet"))
    with pytest.raises(ValueError, match="explicit checkpoint and config"):
        create_predictor(model="pillar", allow_stub=False)
    with pytest.raises(ValueError, match="explicit checkpoint and config"):
        create_predictor(model="voxel0075", precision="fp16")


def test_allow_stub_returns_stub_when_paths_missing():
    det = create_predictor(model="pillar", allow_stub=True)
    assert isinstance(det, StubDetector)
    det = create_predictor(model="voxel0075", allow_stub=True, precision="fp16")
    assert isinstance(det, StubDetector)


def test_generic_ckpt_and_cfg_are_accepted(tmp_path, fake_openpcdet_root):
    """Generic ckpt=/cfg= args are used; a missing weight raises, not env lookup."""
    missing = tmp_path / "explicit_generic.pth"
    with pytest.raises(FileNotFoundError, match="explicit_generic"):
        create_predictor(
            model="pillar",
            ckpt=missing,
            cfg=PILLAR_CFG,
            allow_stub=False,
        )


def test_launch_style_ckpt_cfg_args_are_selected(tmp_path, fake_openpcdet_root):
    """Launch-style ckpt_*/cfg_* win over the generic pair and the other model."""
    pillar_ckpt = tmp_path / "pillar_only.pth"
    other_ckpt = tmp_path / "voxel_only.pth"
    other_ckpt.write_bytes(b"ignore-me")
    with pytest.raises(FileNotFoundError, match="pillar_only"):
        create_predictor(
            model="pillar",
            ckpt=tmp_path / "generic.pth",
            cfg=tmp_path / "generic.yaml",
            ckpt_pillar=pillar_ckpt,
            cfg_pillar=PILLAR_CFG,
            ckpt_voxel0075=other_ckpt,
            cfg_voxel0075=VOXEL_CFG,
            allow_stub=False,
        )


def test_launch_style_voxel0075_paths(tmp_path, fake_openpcdet_root):
    missing = tmp_path / "voxel0075_only.pth"
    with pytest.raises(FileNotFoundError, match="voxel0075_only"):
        create_predictor(
            model="voxel0075",
            ckpt_voxel0075=missing,
            cfg_voxel0075=VOXEL_CFG,
            allow_stub=False,
        )


def test_resolve_explicit_paths_prefers_launch_style(tmp_path):
    pillar_ckpt, pillar_cfg = resolve_explicit_paths(
        "pillar",
        ckpt=tmp_path / "generic.pth",
        cfg=tmp_path / "generic.yaml",
        ckpt_pillar=tmp_path / "p.pth",
        cfg_pillar=tmp_path / "p.yaml",
        ckpt_voxel0075=tmp_path / "v.pth",
        cfg_voxel0075=tmp_path / "v.yaml",
    )
    assert pillar_ckpt == str(tmp_path / "p.pth")
    assert pillar_cfg == str(tmp_path / "p.yaml")

    v_ckpt, v_cfg = resolve_explicit_paths(
        "voxel0075",
        ckpt=tmp_path / "generic.pth",
        cfg=tmp_path / "generic.yaml",
        ckpt_pillar=tmp_path / "p.pth",
        cfg_pillar=tmp_path / "p.yaml",
        ckpt_voxel0075=tmp_path / "v.pth",
        cfg_voxel0075=tmp_path / "v.yaml",
    )
    assert v_ckpt == str(tmp_path / "v.pth")
    assert v_cfg == str(tmp_path / "v.yaml")


def test_allow_stub_falls_back_when_weight_is_missing(tmp_path):
    det = create_predictor(
        model="pillar",
        ckpt_pillar=tmp_path / "missing.pth",
        cfg_pillar=PILLAR_CFG,
        allow_stub=True,
    )
    assert isinstance(det, StubDetector)


def test_create_predictor_import_stays_numpy_only():
    """Importing the factory must not import the OpenPCDet wrapper."""
    import sys

    # Detector may already be imported by other tests in this session; the
    # factory module itself must not list it as a hard dependency.
    import perception.factory as factory

    assert "torch" not in factory.__name__
    src = Path(factory.__file__).read_text()
    assert "import torch" not in src
    assert "from .detector import CenterPointDetector" in src
    # The import is inside create_predictor, not at module level.
    assert src.index("def create_predictor") < src.index(
        "from .detector import CenterPointDetector"
    )
    # Silence unused in case sys is kept for future assertions.
    assert sys.modules["perception.factory"] is factory
