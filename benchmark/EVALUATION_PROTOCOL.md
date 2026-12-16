# 穴位识别基准：完整评估标准

最后更新：2026-11-21。对应代码：`src/common.py`、`src/train*.py`、`scripts/aggregate.py`。

## 0. 任务与数据

任务是**穴位定位/识别**：输入一张整图，输出每个穴位的像素坐标；不是病灶分割或病灶分类，数据里没有病灶标签。

| 数据 | 来源 | 图片 | 图像尺寸 | 关键点 | 说明 |
|---|---|---|---|---|---|
| hand | github.com/fly199123/hand_acupuncture_points_dataset | 1,717 | 1600×1200 | 5 | 手背 3：TE3 中渚、LI4 合谷、LI5 阳溪；手心 2：LU10 鱼际、HT7 神门 |
| face | github.com/CS688/Acupuncture_points_datasets_face_and_ear | 211 | 250×250 | 12 | 原数据集只给 f01–f12，未给穴位名 |
| ear | 同上 | 210 | 250×250 | 13 | 原数据集只给 e01–e13，未给穴位名 |

未采用：AcuSim（Dryad，13GB，人机验证）、Roboflow 5032C（需 API key）、FAcupoint（需联系作者）。

## 1. 划分协议

三套划分都存在 manifest 里，训练脚本用 `--split` 选择。

| 协议 | 用途 | hand | face | ear |
|---|---|---|---|---|
| `official` | 原始划分，仅做泄漏对照 | 1238/137/342 | 152/17/42 | 151/17/42 |
| `grouped`（默认） | aHash≤6 近重复组整体划分 | 1205/171/341 | 147/22/42 | 147/21/42 |
| `strict` | 手部跨会话：留出整簇 | 1201/133/383 | — | — |

- **official**：手部有严重帧级泄漏（84% 测试帧在训练集有 aHash<4 的近重复帧）；耳部也有 7% 测试帧 ≤6；面部最小距离 22，基本干净。
- **grouped**：aHash 16×16、并查集、阈值 6/256 把近重复帧绑成组，再按组 70/10/20 分层（手部按 dorsum/palm）。跨划分没有 ≤6 的帧对，但同一视频 7–16 距离的相邻帧仍会跨划分（手部测试集 85% 有 ≤16 的近重复训练帧），所以只能算“帧组泛化”。
- **strict**：手部 aHash≤20 分簇后，第二大的 383 张簇整簇留作测试（手背171/手心212），其余簇按侧分层抽 10% 作验证。测试到训练最近邻 aHash 距离最小 76、中位数 83；训练/验证共享会话（验证只用于选模型）。
- 所有划分文件在 `datasets/splits/`，审计在 `SPLITS.md`。

## 2. 坐标、可见性与归一化

- 关键点模型：图像各向异性缩放到 224×224（手部 1600×1200 会被拉伸），预测和 GT 都在这个输入空间。
- 检测范式（Faster R-CNN、YOLO）：预测和 GT 在原图像素空间。
- 可见性：数据集里 `v>0` 才算可见；不可见点不参与损失，也不参与任何指标。
- 推理时**不使用 GT bbox**；bbox 只用于评分归一化。
- 归一化尺度用**精确缩放的 bbox 对角线**：
  - 关键点模型：`diag = hypot(bw * 224 / W, bh * 224 / H)`
  - 检测模型：`diag = hypot(bw, bh)`
  （旧代码用的近似缩放已在 2026-11-21 修正；`result.json` 里的旧值仍是近似值，表和图从 `test_pred.npz` 重算。）
- 误差：`err_i,k = ||pred_i,k - gt_i,k||_2`，`nme_i,k = err_i,k / diag_i`。

## 3. 指标定义

只在可见点上统计；`N` 为可见点总数。

| 指标 | 定义 | 方向 | 备注 |
|---|---|---|---|
| NME (mean) | `mean(nme)` | 越低越好 | 主指标之一 |
| NME (median) | `median(nme)` | 越低越好 | 抗尾部分布 |
| PCK@0.01 | `mean(nme ≤ 0.01)` | 越高越好 | 严格阈值 |
| PCK@0.02 | `mean(nme ≤ 0.02)` | 越高越好 | |
| PCK@0.05 | `mean(nme ≤ 0.05)` | 越高越好 | **主排序指标** |
| PCK@0.10 | `mean(nme ≤ 0.10)` | 越高越好 | 宽松阈值 |
| AUC-PCK | `(1/0.1) * ∫_0^0.1 PCK(α) dα` | 越高越好 | 101 点梯形积分 |
| Fail@0.1 | `mean(nme > 0.10)` | 越低越好 | 灾难性失败比例 |
| PCK@0.05 per keypoint | 每个穴位单独算 | 越高越好 | 逐穴位表 |
| PCK@0.05 by side | 手背/手心分别算 | 越高越好 | 仅 hand |
| Detection rate | 可见点中“产生了检测”的比例 | 越高越好 | 仅检测/姿态模型；预测为 (0,0) 记为未产生 |
| Params (M) | 模型参数量 | — | |
| Latency (ms) | 单图前向时间 | 越低越好 | 关键点 batch32；检测/姿态按单图；分辨率不同，见局限 |

补充：
- **平均位置基线**：把每个穴位固定在训练集平均 bbox 相对位置，不做任何图像理解。strict 测试 PCK@0.05=0.048、NME=0.170，用来判断模型是否真的在定位。
- **自助法 95% CI**：按图像重采样 2000 次，对最优模型的 NME/PCK@0.05 给区间（`latex/bootstrap_ci.txt`）。

## 4. 训练与模型选择

- 每个 run：固定 seed（0/1/2），AdamW，余弦退火。
- 每个 epoch 在**验证集**算一次 PCK@0.05（每 5 epoch），保存验证最优的 `best.pt`；测试集只在训练结束后用一次。
- 学习率：预训练骨干 5e-4；从零模型 1e-3；Pixel-Linear 2e-3。
- 手部 100 epoch / batch32；面部/耳部 300 epoch / batch16（147 张图在 batch32 下 100 epoch 只有约 500 次更新，大模型会退化成零热图）。
- YOLO 100 epoch（ultralytics 自带验证选 best）；Faster R-CNN 30 epoch（每 5 epoch 用验证 PCK 选 best）。

## 5. 聚合、表格与排序

- 每个模型在同一划分上跑 3 个 seed；表格给均值，NME 和 PCK@0.05 额外给标准差。
- 每一列按该指标排序：**最优加粗，次优下划线**；数值四舍五入后相同则并列。
- `Avg. rank` = 在 NME、PCK@0.02、PCK@0.05、AUC-PCK 四项上的平均名次（主表排序依据）。
- 主表：每个数据集 16 个模型；另有逐穴位表、手背/手心表、效率表、检测范式表、泄漏对照表、严格跨会话表。

## 6. 各协议的主次

- **hand**：主结果是 `strict`；`grouped` 只作同会话对照；`official` 只作泄漏对照。
- **face/ear**：主结果是 `grouped`（无 ≤6 近重复对）。面部官方划分也干净，但耳部官方有 7% 测试帧 ≤6，为统一口径都用帧组划分。
- 任何跨数据集比较都不做（图像域差异大）。

## 7. 已知偏差与解读注意

1. 输入分辨率不一致：关键点 224，YOLO 320，Faster R-CNN 约 800；检测模型的分辨率优势没有折算进延迟。
2. 检测/姿态模型按置信度选实例，没有按标注人脸做 GT 关联；多人脸图会被扣分。
3. ViTPose-S、RTMPose-S、PIPNet-R18 是简化复现，不是官方代码，数字不能直接对表。
4. 面部/耳部测试各 42 张，CI 宽；没有做 5 折交叉验证。
5. PCK 用 bbox 对角线归一化，手部严格测试的手更小（中位对角线 655 px vs 训练 1172 px），同样的绝对误差会被放大；见 `HAND_STRICT_DIAGNOSIS.md`。
6. 手部严格划分只有一次留出（383 张的一个会话），不是多折；换一个留出簇数字会变。

## 8. 复现命令

```bash
venv/bin/python scripts/build_splits.py
venv/bin/python scripts/to_yolo.py --scheme grouped
venv/bin/python scripts/to_yolo.py --scheme official
venv/bin/python scripts/to_yolo.py --scheme strict
./slurm/submit_campaign.sh grouped "0 1 2" "hand face ear"
./slurm/submit_campaign.sh official "0" "hand"
./slurm/submit_campaign.sh strict "0 1 2" "hand"
venv/bin/python scripts/aggregate.py
venv/bin/python scripts/visualize.py
venv/bin/python scripts/make_report.py
cd latex && pdflatex RESULTS_TABLES.tex
```
