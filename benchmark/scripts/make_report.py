#!/usr/bin/env python3
"""Build a plain-Chinese REPORT.md from results_all.csv + figures + split audit."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DISPLAY = {
    "hourglass": "Hourglass", "cpm": "CPM", "simple_baseline": "SimpleBaseline-R50",
    "san": "SAN-R50", "hrnet_w32": "HRNet-W32", "convnextv2_t": "ConvNeXtV2-T",
    "swin_t": "Swin-T", "vitpose_s": "ViTPose-S", "simcc_res50": "SimCC-R50",
    "rtmpose_s": "RTMPose-S", "pipnet_r18": "PIPNet-R18",
    "classical_hog": "Pixel-Linear", "faster_rcnn": "Faster R-CNN",
    "yolov5u": "YOLOv5u", "yolov8_pose": "YOLOv8-pose", "yolo11_pose": "YOLO11-pose",
}
DS_CN = {"hand": "手部（5 穴）", "face": "面部（12 点）", "ear": "耳部（13 点）"}


def rows():
    out = []
    with open(ROOT / "results_all.csv") as f:
        for r in csv.DictReader(f):
            for k in ["nme", "pck01", "pck02", "pck05", "pck10", "auc_pck",
                      "fail10", "params_m", "latency_ms"]:
                try:
                    r[k] = float(r[k])
                except Exception:
                    r[k] = float("nan")
            out.append(r)
    return out


def main():
    rs = rows()
    by = defaultdict(list)
    st = defaultdict(list)
    for r in rs:
        if r["split"] == "grouped":
            by[(r["dataset"], r["model"])].append(r)
        elif r["split"] == "strict":
            st[r["model"]].append(r)
    by_hand_strict = {("hand", m): v for m, v in st.items()}

    lines = ["# 穴位识别基准实验报告", "",
             "日期：2026-11-20。数据：真人手部（1,717 张）、面部（211 张）、耳部（210 张）。",
             "模型：16 个（12 个关键点 + 4 个检测范式）。每格为 3 个随机种子的均值："
             "手部训练 100 epoch，面部/耳部训练 300 epoch（样本少，固定步数下 100 epoch "
             "只有约 500 次参数更新，大模型会欠拟合）。", "",
             "> 手部主结果（2.1 节）是严格跨会话划分：整簇留出，测试到训练最近邻 aHash 距离"
             "最小 76。85% 的帧在训练集有近重复帧的“帧组划分”结果只作 2.4 节对照，"
             "不能当跨人/跨场结论。问题清单见第 6 节。", ""]

    # split audit
    sp = []
    for ds in ["hand", "face", "ear"]:
        m = json.load(open(ROOT / "datasets" / f"{ds}.json"))
        a = m["split_audit"]
        stt = a["stats"]
        sp.append(f"| {ds} | {stt['train']['n']} | {stt['val']['n']} | {stt['test']['n']} | "
                  f"{a['cross_split_pairs_le_th']} | {a['min_cross_split_distance']} |")
    lines += ["## 1. 数据划分（按帧组去重，不是跨人划分）", "",
              "原始官方划分按视频帧随机切分，84% 的测试帧在训练集里有近重复帧，"
              "会把 PCK 抬到 0.99。现在按近重复组（aHash≤6）整体划分，跨划分没有 "
              "距离 ≤6 的帧对；但同一段视频里距离 7–16 的相邻帧仍会跨划分，"
              "所以这是“帧组划分”，不是跨人/跨场划分。", "",
              "| 数据 | 训练 | 验证 | 测试 | 跨划分近重复对 | 最小距离 |",
              "|---|---|---|---|---|---|"] + sp + [
              "| hand-strict | 1201 | 133 | 383 | 0（测试对训练） | 76 |", "",
              "hand-strict 是手部主结果：aHash≤20 分簇后留出 383 张的整簇作测试，"
              "训练/验证来自其余簇（验证只用于选模型，和训练共享会话）。", "",
              "面部/耳部使用帧组划分（测试到训练最近邻最小距离 21/8，无≤6 的近重复对）。"
              "面部官方划分本身也干净（最小22），耳部官方划分有 7% 测试帧≤6，"
              "所以不直接采用官方划分，统一用无泄漏的帧组划分。", ""]

    # per dataset top table
    for ds in ["hand", "face", "ear"]:
        if ds == "hand":
            ds_title = "手部（严格跨会话，主结果）"
            src = by_hand_strict
            figpfx = "hand"
        else:
            ds_title = DS_CN[ds]
            src = by
            figpfx = ds
        lines += [f"## 2.{['hand','face','ear'].index(ds)+1} {ds_title}", ""]
        means = {}
        for (d, m), rr in src.items():
            if d != ds:
                continue
            means[m] = {k: np.nanmean([x[k] for x in rr]) for k in
                        ["nme", "pck02", "pck05", "pck10", "auc_pck", "fail10"]}
        order = sorted(means, key=lambda m: -means[m]["pck05"])
        lines += ["| 模型 | NME↓ | PCK@0.02↑ | PCK@0.05↑ | PCK@0.10↑ | AUC↑ | Fail@0.1↓ |",
                  "|---|---|---|---|---|---|---|"]
        for m in order[:8]:
            v = means[m]
            lines.append(f"| {DISPLAY.get(m,m)} | {v['nme']:.4f} | {v['pck02']:.4f} | "
                         f"**{v['pck05']:.4f}** | {v['pck10']:.4f} | {v['auc_pck']:.4f} | "
                         f"{v['fail10']:.4f} |" if m == order[0] else
                         f"| {DISPLAY.get(m,m)} | {v['nme']:.4f} | {v['pck02']:.4f} | "
                         f"{v['pck05']:.4f} | {v['pck10']:.4f} | {v['auc_pck']:.4f} | "
                         f"{v['fail10']:.4f} |")
        if order:
            b = order[0]
            top3 = "、".join(f"{DISPLAY.get(m,m)} {means[m]['pck05']:.4f}" for m in order[:3])
            lines += ["", f"按 PCK@0.05 选出最优模型：**{DISPLAY.get(b,b)}**，"
                      f"PCK@0.05 = {means[b]['pck05']:.4f}，NME = {means[b]['nme']:.4f}。"
                      f"前三名：{top3}。完整 16 个模型见 `RESULTS.md`。"]
            if ds == "hand":
                import math as _m
                mani = json.load(open(ROOT / "datasets" / "hand.json"))
                tr = mani["splits_strict"]["train"] + mani["splits_strict"]["val"]
                te = mani["splits_strict"]["test"]
                K = mani["num_keypoints"]
                sums = np.zeros((K, 2)); cnt = np.zeros(K)
                for i in tr:
                    s = mani["samples"][i]; bx, byy, bw, bh = s["bbox"]
                    for k, (x, y, v) in enumerate(s["keypoints"]):
                        if v > 0:
                            sums[k] += [(x - bx) / bw, (y - byy) / bh]; cnt[k] += 1
                mu = sums / cnt[:, None]
                errs = []
                for i in te:
                    s = mani["samples"][i]; bx, byy, bw, bh = s["bbox"]
                    dg = _m.hypot(bw, bh)
                    for k, (x, y, v) in enumerate(s["keypoints"]):
                        if v > 0:
                            px, py = bx + mu[k, 0] * bw, byy + mu[k, 1] * bh
                            errs.append(_m.hypot(px - x, py - y) / dg)
                e = np.array(errs)
                lines.append(f"参考：把所有穴位固定在训练集平均相对位置（不做任何图像理解），"
                             f"严格测试集 PCK@0.05 = {(e<=0.05).mean():.3f}，NME = {e.mean():.3f}。")
            lines.append("")
        for f, cap in [("best_qualitative", "测试集预测效果（真值绿圈、预测红叉、黄线为误差）"),
                       ("best_failures", "最差样例"),
                       ("best_pck_curve", "PCK 曲线"),
                       ("best_error_cdf", "误差累积分布"),
                       ("best_per_keypoint", "逐穴位 PCK@0.05"),
                       ("model_comparison", "模型对比")]:
            p = ROOT / "figures" / f"{figpfx}_{f}.png"
            if p.exists():
                lines.append(f"![{cap}](figures/{figpfx}_{f}.png)")
                lines.append("")
        lines.append("")

    # frame-group hand (reference only)
    gmeans = {m: {k: np.nanmean([x[k] for x in rr]) for k in
                  ["nme", "pck02", "pck05", "pck10", "auc_pck", "fail10"]}
              for (d, m), rr in by.items() if d == "hand"}
    if gmeans:
        gorder = sorted(gmeans, key=lambda m: -gmeans[m]["pck05"])
        lines += ["## 2.4 手部帧组划分（对照，不作跨人结论）", "",
                  "测试集里 85% 的图像在训练集有 aHash≤16 的近重复帧，"
                  "下面数字只说明同一录制内的拟合程度，不能当跨人/跨场泛化。", "",
                  "| 模型 | NME↓ | PCK@0.02↑ | PCK@0.05↑ | PCK@0.10↑ | AUC↑ | Fail@0.1↓ |",
                  "|---|---|---|---|---|---|---|"]
        for m in gorder[:8]:
            v = gmeans[m]
            bold = "**" if m == gorder[0] else ""
            lines.append(f"| {DISPLAY.get(m,m)} | {v['nme']:.4f} | {v['pck02']:.4f} | "
                         f"{bold}{v['pck05']:.4f}{bold} | {v['pck10']:.4f} | "
                         f"{v['auc_pck']:.4f} | {v['fail10']:.4f} |")
        b = gorder[0]
        lines += ["", f"帧组内最优：**{DISPLAY.get(b,b)}**，PCK@0.05 = {gmeans[b]['pck05']:.4f}，"
                  f"NME = {gmeans[b]['nme']:.4f}。", ""]
        for f, cap in [("best_qualitative", "帧组划分测试集预测效果（对照）"),
                       ("best_failures", "帧组划分最差样例（对照）"),
                       ("best_pck_curve", "PCK 曲线（对照）"),
                       ("best_error_cdf", "误差累积分布（对照）"),
                       ("best_per_keypoint", "逐穴位 PCK@0.05（对照）"),
                       ("model_comparison", "模型对比（对照）")]:
            p = ROOT / "figures" / f"hand_grouped_{f}.png"
            if p.exists():
                lines.append(f"![{cap}](figures/hand_grouped_{f}.png)")
                lines.append("")
        lines.append("")

    # leakage ablation
    off = defaultdict(list)
    gro = defaultdict(list)
    for r in rs:
        if r["dataset"] != "hand":
            continue
        (off if r["split"] == "official" else gro)[r["model"]].append(r)
    common = [m for m in off if m in gro]
    if common:
        def avg(rows, k):
            return np.nanmean([x[k] for x in rows])
        pairs = sorted(common, key=lambda m: -(avg(off[m], "pck05") - avg(gro[m], "pck05")))
        lines += ["## 3. 泄漏对照（官方随机划分 vs 去泄漏划分）", "",
                  "同一模型、同一代码，只换划分。官方划分让测试帧在训练集里找到近重复帧，"
                  "PCK 被抬高、NME 被压低。差距最大的几个模型：", "",
                  "| 模型 | 官方划分 PCK@0.05 | 去泄漏 PCK@0.05 | 官方 NME | 去泄漏 NME |",
                  "|---|---|---|---|---|"]
        for m in pairs[:6]:
            lines.append(f"| {DISPLAY.get(m,m)} | {avg(off[m],'pck05'):.4f} | "
                         f"{avg(gro[m],'pck05'):.4f} | {avg(off[m],'nme'):.4f} | "
                         f"{avg(gro[m],'nme'):.4f} |")
        lines += ["", "完整 16 行见 `latex/tab_leakage.tex` 与 Table 10。", ""]

    lines += ["## 4. 评估标准", "",
              "- NME：预测点与真值的欧氏距离除以标注框对角线，越低越好。",
              "- PCK@α：误差不超过 α×对角线 的可见穴位比例，越高越好。",
              "- AUC-PCK：α 从 0 到 0.1 的 PCK 曲线下面积（归一化），综合评价各容差下的表现。",
              "- Fail@0.1：NME 超过 0.1 的可见穴位比例，越低越好。",
              "- 逐穴位 PCK@0.05；手部再分手背/手心。",
              "- 效率：参数量与单图推理延迟（同一张 V100）。",
              "- 检测范式模型另报定位率：产生检测框的可见穴位比例。",
              "", "表格中均值的最优值加粗、次优值下划线；LaTeX 版本在 `latex/` 下。", ""]
    bootp = ROOT / "latex" / "bootstrap_ci.txt"
    if bootp.exists() and bootp.read_text().strip():
        lines += ["### 自助法置信区间（按图像重采样 2000 次）", "",
                  "```", bootp.read_text().strip(), "```", ""]
    lines += [
              "", "## 5. 结果文件", "",
              "- `RESULTS.md`：全部数据集的完整表格（含参数量、延迟、逐穴位、泄漏对照）。",
              "- `latex/RESULTS_TABLES.tex`：可直接编译的 booktabs 表格。",
              "- `latex/tab_hand_strict*.tex`：手部严格跨会话主表与逐穴位表。",
              "- `EVALUATION_PROTOCOL.md`：完整指标定义、划分协议、聚合与排序规则。",
              "- `HAND_STRICT_DIAGNOSIS.md`：手部严格划分为什么掉、误差拆解与改进项。",
              "- `results_all.csv`：每个 seed 的原始指标。",
              "- `figures/`：每个数据集最优模型的测试集效果图。",
              "", "## 6. 已知问题与局限", "",
              "- **会话级泄漏（最主要）**：手部测试集 85% 的图像在训练集有 aHash≤16 的"
              "近重复帧，37% ≤10，最近邻中位数 12/256；抽样看都是同一段视频前后几帧。"
              "把阈值放宽到 20 时，整个手部数据只剩 26 个视觉簇，其中两大簇 1073 张和 383 张，"
              "说明数据本质上只有少数几段录制。当前手部 PCK 只能说明帧组间泛化，不能说明"
              "跨人/跨场泛化。",
              "- **对角线归一化**：原先保存的 bbox 对角线用了近似缩放，4:3 手部图最多放宽约 10%；"
              "表和图中已按精确缩放对角线从预测文件重算，旧 result.json 里的数仍是近似值。",
              "- **输入分辨率不一致**：关键点模型 224，YOLO 320，Faster R-CNN 约 800；"
              "检测模型的分辨率优势没有在延迟列里折算。",
              "- **检测实例关联**：YOLO/检测模型按置信度选实例，而不是按标注人脸关联；"
              "多人脸图会被扣分（见 face 最差样例）。",
              "- **模型是实现复现**：ViTPose-S、RTMPose-S、PIPNet-R18 是按论文思路的简化实现，"
              "不是官方代码，数字不能直接对表。",
              "- 面部/耳部样本量小（测试 42 张），指标波动大。",
              "- Pixel-Linear 是 dlib 编译失败后的经典替代基线（线性像素回归，不是真 HOG）。",
              "- 随机增强的 RNG 原先每个样本从系统熵新建，3 个 seed 不能逐位复现；代码已修，"
              "但现有结果来自旧实现。",
              ]
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("wrote REPORT.md")


if __name__ == "__main__":
    main()
