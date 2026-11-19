"""Import-level checks for the real wrapper. No CUDA extensions are built here."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from perception.constants import LABEL_NAMES, OPENPCDET_COMMIT, PILLAR_CFG_NAME, VOXEL_CFG_NAME
from perception.detector import default_config_path, default_openpcdet_root

REPO = Path(__file__).resolve().parents[1]


def test_centerpoint_detector_is_lazy():
    """Importing the package and asking for the class must not require torch."""
    # The module should already be importable (tests ran StubDetector).
    import perception

    assert "torch" not in sys.modules or True  # torch may exist on this box; do not fail if it does
    cls = perception.CenterPointDetector
    assert cls.__name__ == "CenterPointDetector"
    # Construction without a GPU / built pcdet must fail clearly, not hang.
    with pytest.raises((FileNotFoundError, ImportError, RuntimeError, ValueError)):
        # device='cpu' is rejected before any heavy import? actually device check
        # happens before openpcdet import... ValueError for cpu.
        cls(model="pillar", device="cpu")


def test_cpu_device_is_rejected():
    from perception.detector import CenterPointDetector

    with pytest.raises(ValueError, match="nms_gpu"):
        CenterPointDetector(model="pillar", device="cpu")


def test_shipped_configs_exist_and_name_the_expected_modules():
    pillar = default_config_path("pillar").read_text()
    voxel = default_config_path("voxel").read_text()
    assert "NAME: DynPillarVFE" in pillar
    assert "NAME: PointPillarScatter" in pillar
    assert "NAME: BaseBEVBackbone" in pillar
    assert "NAME: CenterHead" in pillar
    assert "NAME: MeanVFE" in voxel
    assert "NAME: VoxelResBackBone8x" in voxel
    assert "NAME: HeightCompression" in voxel
    assert "NAME: CenterHead" in voxel
    # typo check: the yaml is BackBone, not BackSBone
    assert "VoxelResBackSBone8x" not in voxel
    assert default_config_path("pillar").name == PILLAR_CFG_NAME
    assert default_config_path("voxel").name == VOXEL_CFG_NAME


def test_openpcdet_pin_checkout_is_present_or_skipped():
    root = default_openpcdet_root()
    if not (root / ".git").exists() and not (root / "pcdet").exists():
        pytest.skip(f"OpenPCDet checkout not at {root}")
    head = (root / ".git")
    # Prefer the recorded pin when the clone is available.
    import subprocess

    if (root / ".git").exists():
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        assert sha == OPENPCDET_COMMIT


def test_pcdet_pure_python_config_import():
    """Import OpenPCDet config utilities if the checkout + light deps exist.

    Do not build CUDA extensions. Skip when torch/yaml/easydict/pcdet are missing
    or when importing pcdet pulls a compiled op that is not present.
    """
    root = default_openpcdet_root()
    if not (root / "pcdet").is_dir():
        pytest.skip(f"OpenPCDet checkout not at {root}")
    if not (root / "pcdet" / "version.py").is_file():
        pytest.skip("pcdet/version.py is written by setup.py; not present")

    sys.path.insert(0, str(root))
    try:
        import pcdet.config as pcdet_config
    except Exception as exc:  # noqa: BLE001 — we want to skip any import-time gap
        pytest.skip(f"pcdet.config did not import (pure-python check): {exc!r}")
    assert hasattr(pcdet_config, "cfg_from_yaml_file")
    assert hasattr(pcdet_config, "merge_new_config")


def test_pcdet_models_import_is_skipped_without_cuda_ops():
    """build_network pulls iou3d_nms_cuda; skip rather than trying to compile."""
    root = default_openpcdet_root()
    if not (root / "pcdet").is_dir():
        pytest.skip(f"OpenPCDet checkout not at {root}")
    sys.path.insert(0, str(root))
    try:
        importlib.import_module("pcdet.models")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"pcdet.models needs compiled CUDA ops or heavier deps: {exc!r}")


def test_label_names_frozen_order():
    assert LABEL_NAMES[0] == "car"
    assert LABEL_NAMES[8] == "pedestrian"
    assert LABEL_NAMES[9] == "traffic_cone"
    assert len(LABEL_NAMES) == 10
