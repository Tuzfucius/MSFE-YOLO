from pathlib import Path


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
