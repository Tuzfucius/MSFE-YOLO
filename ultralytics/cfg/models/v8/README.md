# v8 模型配置目录说明

该目录存放 YOLOv8 系列模型 YAML。官方 `yolov8.yaml` 保持不变，作为 baseline 配置来源。

MSFE-YOLO 使用独立 YAML 组合做消融开关：

| 实验组 | 训练配置路径 | SCF | EMA | FF |
| --- | --- | --- | --- | --- |
| baseline | `yolov8s.yaml` | 关 | 关 | 关 |
| SCF | `msfe-yolov8s-scf.yaml` | 开 | 关 | 关 |
| EMA | `msfe-yolov8s-ema.yaml` | 关 | 开 | 关 |
| FF | `msfe-yolov8s-ff.yaml` | 关 | 关 | 开 |
| SCF + EMA | `msfe-yolov8s-scf-ema.yaml` | 开 | 开 | 关 |
| SCF + FF | `msfe-yolov8s-scf-ff.yaml` | 开 | 关 | 开 |
| EMA + FF | `msfe-yolov8s-ema-ff.yaml` | 关 | 开 | 开 |
| SCF + EMA + FF | `msfe-yolov8s.yaml` | 开 | 开 | 开 |

Ultralytics 会把带尺度的文件名映射到基础 YAML，例如 `msfe-yolov8s-scf.yaml` 会加载 `msfe-yolov8-scf.yaml` 并使用 `s` 尺度。

推荐训练命令示例：

```bash
yolo detect train model=ultralytics/cfg/models/v8/msfe-yolov8s.yaml data=... pretrained=yolov8s.pt
```
