# modules 目录说明

该目录存放 YOLO 网络结构使用的基础模块、卷积模块、检测头、注意力模块和特征融合模块。

MSFE-YOLO 相关新增模块：

- `SCF`：位于 `block.py`，接口与 `C2f` 对齐，用双分支 Bottleneck 替代单分支深度学习。
- `EMA`：位于 `attention.py`，用于 neck 特征的分组跨空间注意力增强，输入输出通道不变。
- `FeatureFusion`：位于 `fusion.py`，用于将低层纹理特征 resize 后融合到高层语义特征。

这些模块通过 `__init__.py` 统一导出，并在 `ultralytics/nn/tasks.py` 的 `parse_model()` 中注册通道解析规则，供 YAML 直接引用。
