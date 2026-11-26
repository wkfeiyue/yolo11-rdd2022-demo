# 第三方组件与数据来源声明

本项目的代码与模型权重在使用和再分发时受以下第三方条款约束，请一并遵守。

## 1. 模型权重 `best_sim.onnx`

- 由 Ultralytics YOLO 训练后导出为 ONNX（`nms=False`）。
- Ultralytics YOLO（含 YOLOv8 / YOLO11）以 **AGPL-3.0** 发布：
  <https://github.com/ultralytics/ultralytics/blob/main/LICENSE>
- 因此本仓库的权重同样按 AGPL-3.0 再分发。若你打算闭源商用，
  需要向 Ultralytics 购买企业许可，或换用非 AGPL 的检测框架重新训练。

## 2. 训练数据：RDD2022

- 数据集由 CRDDC'2022 挑战赛发布，多国路面病害图像：
  <https://figshare.com/articles/dataset/21431547>
- 论文：
  - Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2022).
    *RDD2022: A multi-national image dataset for automatic road damage detection.*
    arXiv:2209.08538 <https://arxiv.org/abs/2209.08538>
  - Arya et al. (2024). *RDD2022: a multi-national image dataset for automatic
    road damage detection.* Geoscience Data Journal, 11, 846-862.
    <https://doi.org/10.1002/gdj3.260>
- 数据集图片来自多国的公开路面巡检影像，**其原始版权归各来源方**。
  本仓库不包含数据集图片，只包含在其上训练得到的权重。
  如需在论文/产品中使用，请引用上述文献并遵守数据集页面的使用条款。

## 3. 运行时依赖

| 组件 | 许可 |
|---|---|
| FastAPI | MIT |
| Uvicorn | BSD-3-Clause |
| ONNX Runtime | MIT |
| NumPy | BSD-3-Clause |
| Pillow | HPND (PIL License) |
