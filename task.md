# MSFE-YOLO 项目结构清理记录

## 当前阶段目标

本阶段将官方 Ultralytics YOLOv8 fork 清理为更适合 MSFE-YOLO 后续研究改造的轻量代码库。清理范围只覆盖仓库外围工程化内容，不重写模型组件，不裁剪 `ultralytics/` 包内代码。

## 已保留内容

- `ultralytics/`：完整保留官方包内源码、模型配置、任务实现、工具模块和资源文件。
- `项目重构说明/`：保留作为后续 SCF、EMA、FF 改造和实验设计依据。
- `pyproject.toml`、`README.md`、`README.zh-CN.md`、`LICENSE`、`.gitignore`：暂时保留，后续可按 MSFE-YOLO 项目定位进一步精简或重写。
- `.codegraph/`、`.cursor/`：保留本地分析和编辑器配置。

## 已移除内容

- `.github/`：GitHub Issue 模板、Actions、CI、发布、文档构建等自动化配置。
- `docker/`：官方 Docker 镜像和部署环境文件。
- `docs/`、`mkdocs.yml`：官方 MkDocs 文档站和配置。
- `examples/`：官方多语言、多后端和业务示例。
- 官方 `tests/`：完整官方测试套件，后续改用本项目轻量测试。
- `CITATION.cff`、`CONTRIBUTING.md`：官方开源协作元信息。

## 后续方向

- 先保持官方 YOLOv8 检测、训练、验证、预测链路可运行。
- 后续模型改造阶段再围绕 `ultralytics/nn/modules/`、`ultralytics/nn/tasks.py` 和 `ultralytics/cfg/models/v8/` 实现 SCF、EMA、FF 组件。
- 对比实验建议覆盖原始 YOLOv8s、仅 SCF、仅 EMA、仅 FF、三者联合优化的 MSFE-YOLOv8s。
