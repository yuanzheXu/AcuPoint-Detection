# 穴位识别基准 — 交付核对表

日期：2026-11-21

## 原始要求逐项核对

| 要求 | 状态 | 证据 |
|---|---|---|
| 16 个模型全部排实验 | 完成 | 16 模型 × 3 数据集 × 3 seed = 144 个帧组 run |
| 多用几张卡、参数配置好 | 完成 | 两台节点 14 张 V100 并发；每模型学习率、数据集 epoch 记录在 `STATUS.md` 和 `result.json` |
| 多种评估标准的表格报告 | 完成 | `REPORT.md`、`RESULTS.md`、`latex/RESULTS_TABLES.pdf`：NME、PCK@0.01/0.02/0.05/0.10、AUC-PCK、Fail@0.1、逐穴位、手背/手心、检测定位率、参数量、延迟、严格划分、泄漏对照、自助法 CI |
| 训练/验证/测试分配好 | 完成 | `datasets/splits/*.txt`、`SPLITS.md`；手部严格跨会话划分另有清单 |
| 所有模型训练完 | 完成 | 208 个 result.json，无缺失 `best.pt`/`model.pt`/`test_pred.npz` |
| 单独输出最优模型的测试集效果图 | 完成 | 手部严格 YOLO11-pose、面部 Faster R-CNN、耳部 ViTPose-S；另有手部帧组对照图 |
| 表格最优加粗、次优下划线、.tex | 完成 | `latex/tab_*.tex`、`RESULTS_TABLES.tex`（6 页，已编译） |

## 补充完成（审计后新增）

- 手部严格跨会话评估：383 张整簇留作测试，16 模型 × 3 seed 重跑（48 个 run）。
- 手部主表、主图已切换为严格跨会话结果；帧组结果降为 2.4 节对照。
- 对角线归一化改为精确缩放值；`HOG-Linear` 更名为 `Pixel-Linear`；随机增强种子可复现。
- 平均位置基线：PCK@0.05 = 0.048，用于判断模型是否真的学到东西。

## 实验计数

- 帧组划分：144（16×3×3）
- 手部严格跨会话：48（16×3）
- 官方划分泄漏对照（手部）：16（16×1）
- 合计：208；当前排队作业：0

## 文件入口

- 报告：`REPORT.md`
- 全部表格：`RESULTS.md`、`results_all.csv`
- LaTeX：`latex/RESULTS_TABLES.tex` / `.pdf`
- 图：`figures/`
- 划分：`datasets/splits/`
- 每个 run：`runs/<dataset>_<model>_seed<k>[_strict|_official]/`

## 仍未做（属数据/协议限制，不是漏跑的模型）

- 关键点模型统一 224、YOLO 320、Faster R-CNN 约 800，分辨率未统一。
- 检测模型按置信度选实例，未按标注人脸做 GT 关联。
- ViTPose/RTMPose/PIPNet 是简化复现，不是官方代码。
- 面部/耳部测试各 42 张，置信区间宽；未做 5 折交叉验证。
