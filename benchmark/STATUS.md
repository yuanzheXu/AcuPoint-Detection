# 穴位识别基准（真人数据版）

最后更新：2026-11-21 11:25（帧组 + 严格跨会话两套实验均已完成）

## 关键修正：划分泄漏

原始手部数据的官方 train/val/test 是按视频帧随机切分的：**84% 的测试帧在训练集里有
近重复帧（aHash 距离 < 4/256）**，此前 PCK@0.05≈0.99 主要来自帧级泄漏，不是泛化。

现在用 `scripts/build_splits.py` 做近重复分组（aHash 16×16 + 并查集，阈值 6/256），
按**整组**分层（dorsum/palm）划分 70/10/20，保证任意跨划分图像对的 aHash 距离 > 6。
官方划分保留为 `splits_official`，用于泄漏对照表。

**但这仍然不是无泄漏。** 阈值 6 只挡住几乎完全相同的帧；实测分组后仍有
85% 的测试图在训练集里有 aHash 距离 ≤16 的近重复帧（37% ≤10），抽样看都是同一段
视频的相邻帧。把阈值放宽到 20，手部 1717 张图只剩 26 个视觉簇，其中两簇 1073 和
383 张——数据本质上只有少数几段录制。所以手部数字只能解释为“帧组间泛化”，
不能解释为跨人/跨场泛化。严格评估需要按会话整簇留出（见“后续可做”）。

| 数据 | 训练 | 验证 | 测试 | 分组数 | 跨划分近重复对 |
|---|---|---|---|---|---|
| hand | 1,205 | 171 | 341 | 391 | 0（最小距离 7） |
| face | 147 | 22 | 42 | 211 | 0 |
| ear | 147 | 21 | 42 | 202 | 0（最小距离 8） |

明细见 `datasets/splits/SPLITS.md`。

## 数据

- 手部：`data/hand`（1,717 张，dorsum 3 穴 TE3/LI4/LI5，palm 2 穴 LU10/HT7）
- 面部：`data/face_ear/face`（211 张，12 关键点）
- 耳部：`data/face_ear/ear`（210 张，13 关键点）

## 16 个模型

- 关键点：Hourglass、CPM、SimpleBaseline-R50、SAN-R50、HRNet-W32、ConvNeXtV2-T、
  Swin-T、ViTPose-S、SimCC-R50、RTMPose-S、PIPNet-R18、Pixel-Linear（线性像素回归，dlib 替代）
- 检测：Faster R-CNN、YOLOv5u、YOLOv8-pose、YOLO11-pose

## 评估标准（全部统一口径）

- NME（均值/中位数，按标注框对角线归一化）
- PCK@0.01 / 0.02 / 0.05 / 0.10
- AUC-PCK（α∈[0,0.1]）
- Fail@0.1（NME>0.1 的可见关键点比例）
- 逐穴位 PCK@0.05；hand 另分 dorsum/palm
- 效率：参数量、单图推理延迟
- 多种子：3 seeds（0/1/2），表格为均值，最优加粗、次优下划线
- 检测范式模型另报定位率（产生检测的可见穴位比例）

## 运行

```bash
# 划分
venv/bin/python scripts/build_splits.py
# 导出 YOLO（默认 grouped；official 另存 datasets/yolo_official）
venv/bin/python scripts/to_yolo.py --scheme grouped
venv/bin/python scripts/to_yolo.py --scheme official
# 全量：16 模型 × 3 数据集 × 3 seed = 144 作业
./slurm/submit_campaign.sh grouped "0 1 2" "hand face ear"
# 泄漏对照：官方划分 hand seed0
./slurm/submit_campaign.sh official "0" "hand"
# 汇总
venv/bin/python scripts/aggregate.py
venv/bin/python scripts/visualize.py
```

产物：`RESULTS.md`、`results_all.csv`、`latex/*.tex`、`latex/RESULTS_TABLES.tex`、
`figures/`（各数据集最优模型的测试集效果图、PCK 曲线、误差 CDF、逐穴位柱状图、失败案例）。

## 已知局限

- 手部数据无受试者 ID，近重复分组只能消除帧级泄漏，无法做严格的跨受试者划分。
- dlib 编译失败，用 `classical_hog`（线性像素回归，非真 HOG）作经典基线，表中记作 Pixel-Linear。
- 手部/面/耳图像风格差异大，跨数据集迁移不在本轮范围。

## 结果摘要（grouped split，3 seeds 均值）

| 数据 | 最优模型 | PCK@0.05 | NME | 第二名 |
|---|---|---|---|---|
| hand（严格跨会话） | YOLO11-pose | 0.4916 | 0.1490 | YOLOv8-pose 0.4674 |
| hand（帧组划分） | Swin-T | 0.9814 | 0.0181 | ConvNeXtV2-T 0.9802（基本并列） |
| face | Faster R-CNN | 0.8267 | 0.0618 | Hourglass 0.8003 |
| ear | ViTPose-S | 0.9383 | 0.0230 | Swin-T 0.9237 |

手部以“严格跨会话”为准：383 张整簇留作测试（到训练集最近邻 aHash 距离最小 76、中位数 83），
16 模型 × 3 seed 已重跑（`runs/*_strict/`）。不做图像理解的“平均位置”基线是 PCK@0.05=0.048，
最好的模型 0.492，说明跨会话确实学到了东西，但远没有帧组划分的 0.98。

- 完整表：`RESULTS.md`；中文报告：`REPORT.md`；LaTeX：`latex/RESULTS_TABLES.tex`（已编译 PDF）。
- 每数据集最优模型的测试集效果图：`figures/<dataset>_best_*.png`
  （定性网格、最差样例、PCK 曲线、误差 CDF、逐穴位柱状图、模型对比）。
- 泄漏对照：CPM 官方划分 0.954 → 去泄漏 0.745；Faster R-CNN 0.973 → 0.864；
  YOLOv8-pose 0.969 → 0.870。见 `latex/tab_leakage.tex`。

## 训练配置与重跑记录

- 手部：100 epoch，batch 32；预训练骨干 lr 5e-4，从零模型 lr 1e-3。
- 面部/耳部：**300 epoch，batch 16**。最初按 100 epoch/batch 32 跑，147 张图只有
  约 500 次参数更新，ConvNeXt/Swin 等大模型出现“零热图”退化（PCK≈0）；
  改成 300 epoch 后耳部 ViTPose 从 0.30→0.94，说明是优化步数不足而非模型能力。
  全部面部/耳部关键点模型统一重跑，表中均为 300 epoch 结果。
- Faster R-CNN 30 epoch；YOLO 100 epoch（ultralytics 自带 val 选 best）。
- 手部严格跨会话划分：16 模型 × 3 seed = 48 作业，同样 100 epoch/batch 32，
  结果在 `runs/*_strict/`；`aggregate.py` 单独出 `tab_hand_strict*.tex`。
- `runs_legacy_2026-11-20/` 是最初官方划分的旧结果，只作历史留档，不进入汇总。
- 每个 run 保存 `best.pt`、`result.json`、`test_pred.npz`，所有表格/图可由这些文件重算。

## 已知问题（2026-11-21 审计）

- 手部帧组表仍有会话级泄漏（见上文阈值 6→16 分析）；手部主表已换成严格跨会话，
  帧组表只作 2.4 节对照。
- 对角线归一化原先用近似缩放，4:3 手部图最多放宽 10%；`aggregate.py`/`visualize.py`
  已按精确缩放对角线从 `test_pred.npz` 重算，表和图已更新；`result.json` 里的旧值仍是近似值。
- 输入分辨率、检测实例关联、模型实现复现、随机种子可复现性等问题见 `REPORT.md` 第 6 节。

## 后续可做（未执行）

- 统一输入分辨率（关键点也用 320）和检测实例的 GT 关联规则。
- 严格划分只做了手部；面部/耳部数据本来跨划分无近重复，暂不重跑。
- 严格划分下 YOLO11-pose 最好（0.492），但 NME 不是最低（Swin-T 0.110）；
  两个指标给出的排名不一致，写论文时要说明主指标。
