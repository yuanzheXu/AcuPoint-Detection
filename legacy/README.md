> 本目录为 2026-04 的早期 Faster R-CNN 原型归档，仅作历史保留。当前工作见仓库根目录
> `benchmark/`、`impedance_sim/`、`robot_sim/`。

# 📍 AcuDet: 基于 Faster R-CNN 的穴位自动检测与硬件原型系统

<p align="center">
  <a href="#-项目背景">项目背景</a> •
  <a href="#-算法表现">算法表现</a> •
  <a href="#-硬件原型">硬件原型</a> •
  <a href="#-核心特性">核心特性</a> •
  <a href="#-快速开始">快速开始</a> •
  <a href="#-引用">引用</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Medical_AI-Research-red.svg" alt="Medical AI">
  <img src="https://img.shields.io/badge/Hardware-PCB_Integrated-blue.svg" alt="Hardware">
  <img src="https://img.shields.io/badge/PyTorch-1.10+-orange.svg" alt="PyTorch">
</p>

## 🌟 项目背景

在中医智能化研究中，穴位的精准定位是自动化针灸、按摩及理疗系统的核心。本项目不仅实现了基于 **Faster R-CNN** 的深度学习算法对人体穴位的精准识别，还进一步探索了其在嵌入式硬件上的落地可能性。

我们致力于解决医学影像在复杂体表背景下的特征提取难题，通过多模态数据融合与可解释性分析，提升模型在临床环境下的鲁棒性。

## 📸 算法表现 (Detection Results)

模型在处理人体下肢等复杂解剖结构时表现出色。以下是针对腿部穴位的实时预测结果，模型能够精准捕捉解剖标志点并给出置信度。

<div align="center">
  <img src="https://raw.githubusercontent.com/yuanzheXu/AcuPoint-Detection/main/b83e1f8fc315f67451a081ce7bac81f0.jpg" width="60%" alt="腿部穴位定位结果">
  <p><b>图 1：腿部穴位自动定位效果展示</b></p>
</div>

## 🛠️ 硬件原型 (Hardware Prototype)

为了实现“可落地”的研究目标，我们设计并制造了配套的控制系统 PCB。该系统旨在承载推理模型或作为数据采集终端，实现了从算法到物理设备的闭环。

<div align="center">
  <img src="https://raw.githubusercontent.com/yuanzheXu/AcuPoint-Detection/main/094eba2b481f1de0997e055fa6f69298.jpg" width="60%" alt="PCB 硬件设计">
  <p><b>图 2：自主设计的系统主控 PCB 原型</b></p>
</div>

## 🚀 核心特性

* **端到端检测**：基于改进的 Faster R-CNN 架构，针对人体穴位这种“小目标、强解剖约束”的特性进行了 Region Proposal Network (RPN) 的参数优化。
* **多模态融合潜力**：系统架构支持后续引入深度相机数据（RGB-D），实现从 2D 定位到 3D 空间坐标的转换。
* **软硬一体化**：不仅关注算法的 mAP 指标，更通过 PCB 设计验证了系统在实际医疗场景中的部署可行性。
* **高可解释性**：采用特征图可视化技术，分析模型在定位时参考的解剖学关键特征。

## 📁 仓库结构

```text
.
├── configs/            # 训练配置 (FPN, ResNet-50 等)
├── data/               # 数据集预处理脚本
├── hardware/           # PCB 原理图及设计文档
├── models/             # Faster R-CNN 核心实现
├── outputs/            # 预测结果示例
├── predict.py          # 推理脚本
└── train.py            # 训练脚本
