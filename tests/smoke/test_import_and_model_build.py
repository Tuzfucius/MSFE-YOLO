from pathlib import Path

import torch


MSFE_VARIANTS = (
    "msfe-yolov8s.yaml",
    "msfe-yolov8s-scf.yaml",
    "msfe-yolov8s-ema.yaml",
    "msfe-yolov8s-ff.yaml",
    "msfe-yolov8s-scf-ema.yaml",
    "msfe-yolov8s-scf-ff.yaml",
    "msfe-yolov8s-ema-ff.yaml",
)


def test_import_yolo_symbol():
    from ultralytics import YOLO

    assert YOLO.__name__ == "YOLO"


def test_build_yolov8_detection_model_from_yaml():
    from ultralytics import YOLO

    project_root = Path(__file__).resolve().parents[2]
    model_cfg = project_root / "ultralytics" / "cfg" / "models" / "v8" / "yolov8.yaml"

    model = YOLO(model_cfg, task="detect")

    assert model.task == "detect"
    assert model.model is not None
    assert "detect" in model.task_map


def test_msfe_modules_forward_shapes():
    from ultralytics.nn.modules import EMA, SCF, FeatureFusion

    x = torch.randn(1, 16, 20, 20)

    assert SCF(16, 16, n=2)(x).shape == x.shape
    assert EMA(16, groups=8)(x).shape == x.shape
    assert FeatureFusion(16, 8, 16)([x, torch.randn(1, 8, 40, 40)]).shape == x.shape


def test_build_all_msfe_ablation_models_from_yaml():
    from ultralytics.nn.tasks import DetectionModel

    project_root = Path(__file__).resolve().parents[2]
    cfg_root = project_root / "ultralytics" / "cfg" / "models" / "v8"

    for name in MSFE_VARIANTS:
        model = DetectionModel(cfg_root / name, ch=3, nc=80, verbose=False)
        assert model.model is not None
        assert len(model.stride) == 3


def test_forward_representative_msfe_ablation_models():
    from ultralytics.nn.tasks import DetectionModel

    project_root = Path(__file__).resolve().parents[2]
    cfg_root = project_root / "ultralytics" / "cfg" / "models" / "v8"

    for name in ("msfe-yolov8s.yaml", "msfe-yolov8s-scf.yaml", "msfe-yolov8s-ema.yaml", "msfe-yolov8s-ff.yaml"):
        model = DetectionModel(cfg_root / name, ch=3, nc=80, verbose=False).eval()
        with torch.no_grad():
            output = model(torch.randn(1, 3, 64, 64))
        assert output is not None
