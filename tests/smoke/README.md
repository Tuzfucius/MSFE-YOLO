# smoke 目录说明

该目录放置最小冒烟测试。测试应尽量快速、无网络依赖、无训练数据依赖，主要验证 `ultralytics` 包导入、模型配置构建和关键模块前向是否可执行。

当前覆盖：

- 官方 `yolov8.yaml` 构建。
- MSFE-YOLO 的 SCF、EMA、FeatureFusion 单模块前向。
- 7 个 MSFE 可消融 YAML 变体构建。
- full、SCF-only、EMA-only、FF-only 代表模型的小尺寸随机前向。
