# Acupoint recognition benchmark (real-image datasets)

真人穴位数据上对比 16 个关键点/检测模型。入口文档见 [STATUS.md](STATUS.md)，
结果见 [RESULTS.md](RESULTS.md)，中文报告见 [REPORT.md](REPORT.md)。

## 快速开始

```bash
cd /ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint

# 1) 数据 -> 统一清单（raw -> datasets/*.json）
venv/bin/python scripts/prepare_data.py

# 2) 去泄漏划分（近重复分组；覆盖 splits，保留 splits_official）
venv/bin/python scripts/build_splits.py

# 3) YOLO 格式导出（grouped 默认；official 供泄漏对照）
venv/bin/python scripts/to_yolo.py --scheme grouped
venv/bin/python scripts/to_yolo.py --scheme official

# 4) 16 模型 x 3 数据集 x 3 seed = 144 作业（并发占满 q_ai8 的 16 张 V100）
./slurm/submit_campaign.sh grouped "0 1 2" "hand face ear"

# 5) 官方划分泄漏对照（hand, seed 0）
./slurm/submit_campaign.sh official "0" "hand"

# 5b) 手部严格跨会话划分（留出 383 张整簇；先导出 yolo_strict）
venv/bin/python scripts/to_yolo.py --scheme strict
./slurm/submit_campaign.sh strict "0 1 2" "hand"

# 6) 汇总与图
venv/bin/python scripts/aggregate.py     # RESULTS.md / results_all.csv / latex/*.tex
venv/bin/python scripts/visualize.py     # figures/（各数据集最优模型）
venv/bin/python scripts/make_report.py   # REPORT.md
cd latex && pdflatex RESULTS_TABLES.tex  # 可直接编译的表格
```

## 单模型

```bash
PYTHONPATH=src venv/bin/python src/train.py --model hrnet_w32 --dataset hand --epochs 100
PYTHONPATH=src venv/bin/python src/train_detect.py --dataset hand --epochs 30
PYTHONPATH=src venv/bin/python src/train_yolo.py --model yolov8_pose --dataset hand
```

## 数据

- 手部：https://github.com/fly199123/hand_acupuncture_points_dataset（1,717 张，COCO 关键点）
- 面/耳：https://github.com/CS688/Acupuncture_points_datasets_face_and_ear（421 张，YOLO-pose）
- 穴位名映射：dorsum 1→TE3(中渚), 2→LI4(合谷), 3→LI5(阳溪)；
  palm 4→LU10(鱼际), 5→HT7(神门)。

## 划分（重要）

官方划分按视频帧随机切分，84% 的测试帧在训练集里有近重复帧，会把 PCK 抬到 0.99。
现在按近重复组（aHash 16×16，阈值 6/256，并查集）整组划分 70/10/20，跨划分近重复对为 0。
官方划分保留为 `splits_official`，用于泄漏对照表。明细见 `datasets/splits/SPLITS.md`。

## 指标

NME（均值/中位数）、PCK@0.01/0.02/0.05/0.10、AUC-PCK、Fail@0.1、逐穴位 PCK@0.05、
手背/手心分组、检测范式定位率、参数量、单图延迟；3 seeds 均值，最优加粗、次优下划线。

## 产物

```
runs/                 每个 run: best.pt / result.json / test_pred.npz / train.log
RESULTS.md            完整表格
results_all.csv       每个 seed 的原始指标
latex/                booktabs 表格 + 可编译 PDF
figures/              各数据集最优模型的测试集效果图、PCK 曲线、误差 CDF、逐穴位柱状图
REPORT.md             中文汇总
datasets/splits/      划分清单与审计
```
