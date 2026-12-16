# AcuPoint-Detection · 穴位识别与辅助取穴

人体体表穴位的视觉定位研究、在线识别系统与配套仿真：

| 目录 | 内容 | 状态 |
|---|---|---|
| [`web_app/`](web_app/README.md) | 穴位视觉网页平台：手 / 面 / 耳上传与实时识别、逐点置信度、管理平台与 16 模型基准实验室 | 已上线运行（本机 / 局域网 / 公网隧道） |
| [`benchmark/`](benchmark/README.md) | 真人数据上 16 个关键点/检测模型的统一基准（手/面/耳） | 已完成，3 seeds × 3 种划分 |
| [`impedance_sim/`](impedance_sim/README.md) | 四电极多频阻抗探头前期仿真：视觉误差 → 定位精度 → 信号保留 | 已完成（纯 CPU） |
| [`robot_sim/`](robot_sim/README.md) | 投影式取穴机械臂仿真：Dummy 六轴臂建模、检测反投影、闭环投影、遮挡/RL 跟踪 | 仿真链路已跑通 |
| [`legacy/`](legacy/README.md) | 早期 Faster R-CNN 检测原型归档 | 归档，不再维护 |

## 主要结果速览

真人穴位数据（手部 1,717 张 5 点，面部 211 张 12 点，耳部 210 张 13 点）上统一评估
NME、PCK@0.01/0.02/0.05/0.10、AUC-PCK、Fail@0.1、参数量与推理延迟：

| 数据 | 划分 | 最优模型 | PCK@0.05 |
|---|---|---|---|
| 手部 | 帧组划分（70/10/20，整组去重） | Swin-T | 0.9814 |
| 手部 | 严格跨会话（留出整簇 383 张） | YOLO11-pose | 0.4916 |
| 面部 | 帧组划分 | Faster R-CNN | 0.8267 |
| 耳部 | 帧组划分 | ViTPose-S | 0.9383 |

手部原始官方划分存在帧级泄漏（84% 测试帧在训练集有近重复帧），因此提供了三套划分
对照。完整 16 模型表格见 [`benchmark/RESULTS.md`](benchmark/RESULTS.md) 与
`benchmark/latex/RESULTS_TABLES.pdf`，中文报告见 [`benchmark/REPORT.md`](benchmark/REPORT.md)。

阻抗仿真结论：现有视觉模型跨会话定位误差中位数 10–20 mm，远大于四电极探头的灵敏度
区域（几十 mm²），单点测量只保留 0.1–3% 的峰值信号；5×5@3 mm 小阵列搜索可把命中率
从约 8% 提到约 53%。细节与模型假设见 [`impedance_sim/README.md`](impedance_sim/README.md)。

## 在线识别平台（web_app）

`web_app/` 是独立部署的穴位视觉网页，包含 FastAPI 推理服务、三部位模型适配器与原生 HTML/CSS/JS 前端。

- 部位与在线权重：手部 YOLO11n-pose（5 点：TE3/LI4/LI5/LU10/HT7）、面部 Keypoint R-CNN（12 点）、耳部 ViT-S/16 热图模型 + 检测器（13 点）
- 在线权重为本机复训版，不是基准表中的原始 checkpoint；复训权重测试集自评 PCK@0.05 为手 0.665、面 0.857、耳 0.865，基准最优数字（手 Swin-T 0.9814 / 面 Faster R-CNN 0.8267 / 耳 ViTPose-S 0.9383）见上表
- 支持图片上传、手机摄像头实时识别（WebSocket）、逐点置信度分级、管理端基准实验室

```bat
double-click install.bat    :: 创建 venv 并安装依赖
double-click start.bat      :: 启动服务，打开 http://127.0.0.1:8000
```

模型权重放到 `web_app/models/`（`hand_yolo11n.pt`、`face_keypointrcnn.pt`、`ear_vitpose_s.pt`、`ear_detector.pt`），权重与虚拟环境不随仓库提供；账户文件与证书首次启动自动生成。详见 [`web_app/README.md`](web_app/README.md)。

## 数据来源

- 手部：<https://github.com/fly199123/hand_acupuncture_points_dataset>（1,717 张，5 点）
- 面部 / 耳部：<https://github.com/CS688/Acupuncture_points_datasets_face_and_ear>（211 + 210 张）
- 机械臂仿真资产：Dummy V2 官方 STL、Lee Perry-Smith 扫描头、Blender Studio 手部基网格

原始图像、模型权重、训练运行目录、虚拟环境与大型网格库均未随仓库上传（共约 50 GB）；
仓库保留源码、文档、结果表、精选图表与网页端测试样张。`benchmark/datasets/` 内含各划分的清单文件。

## 引用与声明

结果用于教学、科研与辅助定位，不构成诊断或治疗建议。临床取穴与针刺应由执业医师完成。
