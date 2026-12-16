"""Architecture sheets: one block diagram per model in the benchmark.

Diagrams follow the implementations in src/models.py (12 models) and the
torchvision / Ultralytics definitions used for the remaining four.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import collect as C
from style import (apply_rc, fig, save, title, footer, Diagram, MOD, INK,
                   INK2, MUTED, GRID, FAMILY_COLOR, legend_modules)

apply_rc()

TAB = C.model_table()


# ------------------------------------------------------------------ sheet
def sheet(fname, model, family, tagline, target, draw, note=None, ylim=(14, 48)):
    f = fig(13.333, 7.5)
    ax = f.add_axes([0.045, 0.27, 0.91, 0.47])
    d = Diagram(ax, ylo=ylim[0], yhi=ylim[1])
    draw(d)

    # header -------------------------------------------------------------
    f.text(0.045, 0.962, C.DISPLAY[model], fontsize=23, fontweight="bold",
           color=INK, va="top")
    chip_col = FAMILY_COLOR[family]
    f.patches.append(Rectangle((0.047, 0.885), 0.0055, 0.028, transform=f.transFigure,
                               facecolor=chip_col, edgecolor="none"))
    f.text(0.058, 0.897, family.upper(), fontsize=8.5, color=chip_col,
           fontweight="bold", va="center")
    f.text(0.045, 0.862, tagline, fontsize=9.6, color=MUTED, va="top")

    # metric tiles ---------------------------------------------------------
    g = TAB["hand"].set_index("model")
    vals = []
    row = TAB["hand"][TAB["hand"].model == model].iloc[0]
    vals.append(("PARAMETERS", f"{row.params:.2f} M"))
    vals.append(("LATENCY / IMAGE", f"{row.latency:.1f} ms"))
    for ds, lab in [("hand", "PCK@0.05 · HAND (STRICT)"),
                    ("face", "PCK@0.05 · FACE"),
                    ("ear", "PCK@0.05 · EAR")]:
        v = TAB[ds][TAB[ds].model == model].iloc[0].pck05
        vals.append((lab, f"{v:.3f}"))
    vals.append(("TRAINING TARGET", target))
    n = len(vals)
    x0, x1 = 0.045, 0.958
    w = (x1 - x0) / n
    for i, (lab, val) in enumerate(vals):
        x = x0 + i * w
        f.patches.append(Rectangle((x, 0.045), w - 0.008, 0.085,
                                   transform=f.transFigure, facecolor="#F4F6F8",
                                   edgecolor="none"))
        f.text(x + 0.009, 0.112, lab, fontsize=6.6, color=MUTED, va="top")
        f.text(x + 0.009, 0.082, val, fontsize=12 if i < 5 else 9.4,
               color=INK, fontweight="bold", va="center")

    # module legend --------------------------------------------------------
    y_leg = 0.215
    items = [("Input", "input"), ("Conv / CNN", "conv"), ("Attention", "attn"),
             ("Fusion", "fusion"), ("Prediction head", "head"),
             ("Output", "output")]
    for i, (name, kind) in enumerate(items):
        x = 0.045 + i * 0.148
        fc, ec = MOD[kind]
        f.patches.append(Rectangle((x, y_leg), 0.010, 0.020,
                                   transform=f.transFigure, facecolor=fc,
                                   edgecolor=ec, lw=0.8))
        f.text(x + 0.014, y_leg + 0.010, name, fontsize=7.4, color=INK2,
               va="center")
    if note:
        f.text(0.958, y_leg + 0.010, note, fontsize=7.2, color=MUTED,
               va="center", ha="right", style="italic")

    save(f, f"architecture/{fname}.png")


def flow(d, items, y=26, h=11, x0=3, total=94, gap=2.0):
    """Lay out a horizontal chain; items = [(title, sub, kind, weight)]."""
    n = len(items)
    avail = total - gap * (n - 1)
    sw = sum(it[3] for it in items)
    boxes, x = [], x0
    for title, sub, kind, wgt in items:
        w = avail * wgt / sw
        boxes.append(d.box(x, y, w, h, title, sub, kind))
        x += w + gap
    for a, b in zip(boxes[:-1], boxes[1:]):
        d.arrow(a, b)
    return boxes


# ------------------------------------------------------------------ models
def arch_hrnet(d):
    inp = d.box(3, 24, 11, 12, "Input", "224×224×3", "input")
    stem = d.box(16, 24, 12, 12, "Stem", "2× conv3, s2", "conv")
    s1 = d.box(30, 24, 12, 12, "Stage 1", "4 residual\nblocks, 64 ch", "conv")
    d.arrow(inp, stem)
    d.arrow(stem, s1)

    lanes = [("1/4 · 32 ch", 39), ("1/8 · 64 ch", 32.5),
             ("1/16 · 128 ch", 26), ("1/32 · 256 ch", 19.5)]
    xs = [43, 55.5, 68]
    stage_labels = ["Stage 2", "Stage 3", "Stage 4"]
    boxes = []
    for j, x in enumerate(xs):
        for i, (lab, y) in enumerate(lanes):
            if j == 0 and i > 0:
                continue
            boxes.append(d.box(x, y, 10, 5.2, f"{stage_labels[j]} · {lab}",
                               fs=6.3, kind="fusion" if j == 2 else "conv"))
    d.arrow(s1, boxes[0])
    d.text(40.6, 33.2, "↓2", fontsize=6.2, ha="center", va="center", color=MUTED)
    # vertical fusion between adjacent lanes after each stage
    for j, x in enumerate(xs):
        for i in range(len(lanes) - 1):
            y1, y2 = lanes[i][1], lanes[i + 1][1]
            if j == 0 and i >= 1:
                continue
            d.arrow((x + 5, y1), (x + 5, y2 + 5.2), color="#C8871B",
                    lw=0.7, style="<|-|>", shrinkA=0, shrinkB=0)
    head = d.box(81, 23, 9, 16, "Fuse + head", "1×1 conv, 256\n→ K heatmaps",
                 "head", fs=7.2, sfs=5.8)
    for lab, y in lanes:
        d.arrow((78, y + 2.6), (81, 31))
    out = d.box(93, 25, 5.5, 12, "Heat-\nmaps", "K×56×56", "output", fs=6.4,
                sfs=5.0)
    d.arrow(head, out)
    d.text(50, 47.5, "parallel multi-resolution streams with repeated fusion",
           fontsize=9, color=INK2, ha="center", style="italic")
    d.text(50, 44.5, "no single low-resolution bottleneck", fontsize=7.6,
           color=MUTED, ha="center")


def arch_simple_baseline(d):
    inp = d.box(3, 24, 11, 12, "Input", "224×224×3", "input")
    bb = d.box(17, 22, 30, 16, "ResNet-50 backbone",
               "C2 1/4 · C3 1/8 · C4 1/16 · C5 1/32", "conv", fs=9)
    d.arrow(inp, bb)
    de = d.box(50, 24, 30, 12, "3 × transposed conv",
               "4×4 / stride 2 · 256 ch · BN + ReLU", "conv")
    d.arrow(bb, de)
    hd = d.box(83, 24, 9, 12, "1×1 conv", "K channels", "head")
    d.arrow(de, hd)
    out = d.box(93.5, 25, 5.5, 10, "Heat-\nmaps", fs=7, sfs=5.4, kind="output")
    d.arrow(hd, out)
    d.text(65, 39.5, "upsample 1/32 → 1/4", fontsize=7.4, color=MUTED,
           ha="center")


def arch_san(d):
    inp = d.box(3, 24, 11, 12, "Input", "224×224×3", "input")
    jit = d.box(3, 39, 11, 10, "Style jitter", "colour · noise\n(train only)",
                "aux", dashed=True, fs=7.2, sfs=6)
    d.arrow(jit, inp, color="#9AA4AE", ls=(0, (3, 2)))
    bb = d.box(17, 22, 30, 16, "ResNet-50 backbone",
               "C2 1/4 · C3 1/8 · C4 1/16 · C5 1/32", "conv", fs=9)
    d.arrow(inp, bb)
    de = d.box(50, 24, 30, 12, "3 × transposed conv",
               "4×4 / stride 2 · 256 ch · BN + ReLU", "conv")
    d.arrow(bb, de)
    hd = d.box(83, 24, 9, 12, "1×1 conv", "K channels", "head")
    d.arrow(de, hd)
    out = d.box(93.5, 25, 5.5, 10, "Heat-\nmaps", fs=7, sfs=5.4, kind="output")
    d.arrow(hd, out)
    d.text(50, 16.0, "identical topology to SimpleBaseline; only the training "
                     "augmentation differs", fontsize=7.8, color=MUTED,
           ha="center", style="italic")


def arch_hourglass(d):
    inp = d.box(2, 25, 9, 12, "Input", "224×224×3", "input")
    stem = d.box(13, 23, 10, 15, "Stem", "7×7 conv s2\n+ max-pool\n→ 1/4", "conv",
                 fs=7.2, sfs=5.8)
    d.arrow(inp, stem)

    downs = []
    for k, (x, y) in enumerate(zip([26, 33, 40, 47], [34, 29.5, 25, 20.5])):
        downs.append(d.box(x, y, 6.4, 4.6, f"Down {k+1}", fs=6.6, kind="conv"))
    d.arrow(stem, downs[0])
    for a, b in zip(downs[:-1], downs[1:]):
        d.arrow(a, b)
    bottom = d.box(54, 14.5, 8, 5.2, "Bottleneck", fs=6.4, kind="conv")
    d.arrow(downs[-1], bottom)

    us = []
    for k, (x, y) in enumerate(zip([64, 71, 78, 85], [20.5, 25, 29.5, 34])):
        us.append(d.box(x, y, 6.4, 4.6, f"Up {4-k}", fs=6.6, kind="conv"))
    d.arrow(bottom, us[0])
    for a, b in zip(us[:-1], us[1:]):
        d.arrow(a, b)
    # skip connections arch over the U
    for k in range(4):
        d.arrow((downs[k][0] + 3.2, downs[k][1] + 4.6),
                (us[3 - k][0] + 3.2, us[3 - k][1] + 4.6),
                color="#C8871B", lw=0.75, rad=-0.22, style="-|>",
                shrinkA=1, shrinkB=1)
    d.line([(8, 46.3), (11, 46.3)], color="#C8871B", lw=1.0)
    d.text(12, 46.3, "skip connection (element-wise add)", fontsize=7.4,
           color="#C8871B", ha="left", va="center")

    head = d.box(93, 25, 5.5, 12, "1×1\nconv", fs=6.4, sfs=5.2, kind="head")
    d.arrow(us[-1], head)
    d.text(95.8, 20, "K heatmaps", fontsize=6.6, color=INK2, ha="center")

    # intermediate supervision below the bottom of each stack
    hm = d.box(54, 5.5, 12, 6, "1×1 → heatmaps", "intermediate supervision",
               "head", fs=6.4, sfs=5.4)
    d.arrow((60, 14.5), (60, 11.5), color="#7A6FA8", lw=0.7, ls=(0, (3, 2)))
    d.text(68, 8.5, "2 stacked hourglasses · 4-level encoder–decoder each",
           fontsize=7.6, color=MUTED, ha="left")


def arch_cpm(d):
    inp = d.box(2, 25, 11, 11, "Input", "224×224×3", "input")
    stem = d.box(16, 23, 13, 15, "Conv stem", "conv3 s2 ×2\n→ 1/4", "conv",
                 fs=7.6, sfs=6)
    d.arrow(inp, stem)
    stages = []
    x = 32
    for i in range(3):
        st = d.box(x, 22, 15, 17, f"Stage {i+1}", "conv3 ×2 · 128 ch", "conv",
                   fs=8, sfs=6.2)
        if i == 0:
            d.arrow(stem, st)
        stages.append(st)
        # prior branch
        pr = d.box(x + 1, 42, 13, 6.4, "1×1 → prior", fs=6.2, kind="head")
        d.arrow(st, pr, color="#7A6FA8", lw=0.7)
        x += 19
    for a, b in zip(stages[:-1], stages[1:]):
        d.arrow(a, b)
    for i, st in enumerate(stages[:-1]):
        pr = (stages[i][0] + 1, 42, 13, 6.4)
        d.arrow(pr, stages[i + 1], color="#C8871B", lw=0.7, rad=-0.25)
    out = d.box(x - 4, 22, 9, 17, "Final\nheatmaps", "K×56×56", "output", fs=7.4,
                sfs=5.8)
    d.arrow(stages[-1], out)
    d.text(50, 16.0, "conv pose machines: each stage refines from the previous "
                     "belief map", fontsize=7.8, color=MUTED, ha="center",
           style="italic")


def arch_convnext(d):
    inp = d.box(2, 24, 9, 12, "Input", "224×224×3", "input")
    st = d.box(13, 22, 13, 16, "Patch stem", "4×4 conv s4\n→ 1/4 · 96 ch",
               "conv", fs=7.4, sfs=6)
    d.arrow(inp, st)
    stages = [("Stage 1\n×3 blocks", "56² · 96", "conv"),
              ("Stage 2\n×3 blocks", "28² · 192", "conv"),
              ("Stage 3\n×9 blocks", "14² · 384", "conv"),
              ("Stage 4\n×3 blocks", "7² · 768", "conv")]
    x = 29
    prev = st
    for i, (t, s, k) in enumerate(stages):
        b = d.box(x, 23, 11.5, 14, t, s, k, fs=7.0, sfs=6)
        d.arrow(prev, b)
        if i:
            d.text(x - 2.2, 30, "↓2", fontsize=6.2, color=MUTED, ha="center")
        prev = b
        x += 13.6
    de = d.box(84, 24, 7, 12, "3 ×\ndeconv", "1/32→1/4", "conv", fs=6.6, sfs=5.6)
    d.arrow(prev, de)
    hd = d.box(92.5, 26, 5, 8, "1×1", fs=6.8, kind="head")
    d.arrow(de, hd)
    d.text(58, 16.0, "ConvNeXt-V2 blocks: 7×7 depth-wise conv + GRN + inverted bottleneck",
           fontsize=7.6, color=MUTED, ha="center", style="italic")


def arch_swin(d):
    inp = d.box(2, 24, 9, 12, "Input", "224×224×3", "input")
    st = d.box(13, 22, 13, 16, "Patch partition", "4×4 · 56² tokens\n96 ch", "attn",
               fs=7.2, sfs=6)
    d.arrow(inp, st)
    stages = [("Stage 1\n×2 blocks", "56² · 96", "attn"),
              ("Stage 2\n×2 blocks", "28² · 192", "attn"),
              ("Stage 3\n×6 blocks", "14² · 384", "attn"),
              ("Stage 4\n×2 blocks", "7² · 768", "attn")]
    x = 29
    prev = st
    for i, (t, s, k) in enumerate(stages):
        b = d.box(x, 23, 11.5, 14, t, s, k, fs=7.0, sfs=6)
        d.arrow(prev, b)
        if i:
            d.text(x - 2.2, 30, "merge", fontsize=5.8, color=MUTED, ha="center",
                   rotation=90)
        prev = b
        x += 13.6
    de = d.box(84, 24, 7, 12, "3 ×\ndeconv", "1/32→1/4", "conv", fs=6.6, sfs=5.6)
    d.arrow(prev, de)
    hd = d.box(92.5, 26, 5, 8, "1×1", fs=6.8, kind="head")
    d.arrow(de, hd)
    d.text(58, 16.0, "windowed multi-head self-attention (7×7 windows, shifted by 3)",
           fontsize=7.6, color=MUTED, ha="center", style="italic")


def arch_vitpose(d):
    inp = d.box(2, 24, 9, 12, "Input", "224×224×3", "input")
    pe = d.box(13, 22, 14, 16, "Patch embedding", "16×16 patches\n14×14 · 384-d",
               "attn", fs=7.4, sfs=6)
    d.arrow(inp, pe)
    blk = d.box(30, 22, 26, 16, "Transformer encoder", "12 × [MHSA + MLP] · 6 heads",
                "attn", fs=8.6, sfs=6.4)
    d.arrow(pe, blk)
    rs = d.box(59, 22, 11, 16, "Reshape", "tokens →\n14×14 map", "conv", fs=7.4,
               sfs=5.8)
    d.arrow(blk, rs)
    de = d.box(73, 24, 8, 12, "2 ×\ndeconv", "1/16→1/4", "conv", fs=6.8, sfs=5.6)
    d.arrow(rs, de)
    hd = d.box(84, 26, 6, 8, "1×1", fs=6.8, kind="head")
    d.arrow(de, hd)
    out = d.box(92.5, 26, 5, 8, "Heat-\nmaps", fs=6.2, sfs=5, kind="output")
    d.arrow(hd, out)
    d.text(57, 16.0, "ViT-S/16 backbone; the class token is dropped before reshaping",
           fontsize=7.6, color=MUTED, ha="center", style="italic")


def arch_simcc(d):
    inp = d.box(2, 24, 9, 12, "Input", "224×224×3", "input")
    bb = d.box(13, 22, 24, 16, "ResNet-50", "C5: 7×7 · 2048", "conv", fs=8.6,
               sfs=6.4)
    d.arrow(inp, bb)
    c1 = d.box(39, 24, 9, 12, "1×1 conv", "256 ch", "conv", fs=7.6)
    d.arrow(bb, c1)
    pool = d.box(50, 24, 8, 12, "4×4 pool", "→ 4096-d", "conv", fs=7.4, sfs=5.8)
    d.arrow(c1, pool)
    fc = d.box(60, 24, 8, 12, "FC", "→ 2·K·256", "head", fs=7.4, sfs=5.8)
    d.arrow(pool, fc)
    hx = d.box(71, 34, 15, 8, "x-bins  K×256", "softmax over x", "head", fs=7.0,
               sfs=6)
    hy = d.box(71, 21, 15, 8, "y-bins  K×256", "softmax over y", "head", fs=7.0,
               sfs=6)
    d.arrow(fc, hx)
    d.arrow(fc, hy)
    co = d.box(89, 24, 8, 12, "argmax →\n(x, y)", "per keypoint", "output",
               fs=7.0, sfs=5.8)
    d.arrow(hx, co)
    d.arrow(hy, co)
    d.text(55, 16.0, "SimCC: coordinate classification instead of heatmap regression",
           fontsize=7.8, color=MUTED, ha="center", style="italic")


def arch_rtmpose(d):
    inp = d.box(2, 24, 9, 12, "Input", "224×224×3", "input")
    stem = d.box(13, 23, 9, 14, "Stem", "2× conv s2\n→ 1/4", "conv", fs=7.0, sfs=5.8)
    d.arrow(inp, stem)
    sts = [("S1", "2 blocks", "conv"), ("S2", "2 blocks", "conv"),
           ("S3", "4 blocks", "conv"), ("S4", "2 blocks", "conv")]
    x = 25
    prev = stem
    for t, s, k in sts:
        b = d.box(x, 23, 9.5, 14, t, s, k, fs=7.2, sfs=5.8)
        d.arrow(prev, b)
        prev = b
        x += 11.5
    d.text(22, 39.6, "CSPNeXt-S · 1/4 → 1/32", fontsize=7.2, color=MUTED,
           ha="left")
    c1 = d.box(72, 24, 7, 12, "1×1", fs=7.0, kind="conv")
    d.arrow(prev, c1)
    pool = d.box(81, 24, 6, 12, "2×2\npool", fs=6.6, sfs=5.6, kind="conv")
    d.arrow(c1, pool)
    fc = d.box(89, 24.5, 4.2, 11, "FC", fs=6.6, kind="head")
    d.arrow(pool, fc)
    d.text(66, 16.0, "coordinate classification heads (x- and y-bins, 256 each)",
           fontsize=7.6, color=MUTED, ha="center", style="italic")


def arch_pipnet(d):
    inp = d.box(2, 24, 9, 12, "Input", "224×224×3", "input")
    bb = d.box(13, 22, 22, 16, "ResNet-18", "C5: 7×7 · 512", "conv", fs=8.4,
               sfs=6.2)
    d.arrow(inp, bb)
    de = d.box(37, 22, 22, 16, "3 × deconv", "1/32 → 1/4 · 256 ch", "conv",
               fs=8.0, sfs=6.2)
    d.arrow(bb, de)
    hm = d.box(61, 22, 13, 16, "Heatmaps", "K × 56 × 56", "head", fs=8.0,
               sfs=6.4)
    d.arrow(de, hm)
    sm = d.box(77, 22, 10, 16, "Softmax\n(T = 0.1)", fs=7.4, sfs=5.8, kind="conv")
    d.arrow(hm, sm)
    ex = d.box(89.5, 24, 8, 12, "Soft-\nargmax", "expectation\n× stride 4",
               "output", fs=7.0, sfs=5.6)
    d.arrow(sm, ex)
    d.text(60, 16.0, "differentiable soft-argmax: no explicit argmax at train or test time",
           fontsize=7.6, color=MUTED, ha="center", style="italic")


def arch_pixel_linear(d):
    inp = d.box(4, 24, 12, 12, "Input RGB", "224×224×3", "input")
    g = d.box(20, 24, 13, 12, "Grayscale", "channel mean", "conv")
    d.arrow(inp, g)
    pool = d.box(37, 23, 16, 14, "Adaptive pool", "32 × 32 = 1024-d", "conv",
                 fs=7.8, sfs=6.2)
    d.arrow(g, pool)
    fc = d.box(57, 23, 17, 14, "Linear layer", "1024 → 2K", "head", fs=8.0,
               sfs=6.2)
    d.arrow(pool, fc)
    out = d.box(78, 24, 13, 12, "Coordinates", "K × (x, y)", "output", fs=7.8)
    d.arrow(fc, out)
    d.text(50, 16.0, "classical lower bound: a single linear map from downsampled "
                     "intensity", fontsize=7.8, color=MUTED, ha="center",
           style="italic")


def arch_faster_rcnn(d):
    inp = d.box(2, 22, 8, 12, "Input", "variable size", "input")
    bb = d.box(12, 20, 14, 16, "ResNet-50", "C2–C5", "conv", fs=7.8, sfs=5.8)
    d.arrow(inp, bb)
    fpn = d.box(28, 20, 12, 16, "FPN", "P2 … P6", "fusion", fs=8.0, sfs=6)
    d.arrow(bb, fpn)
    rpn = d.box(43, 35, 14, 9, "RPN", "anchors + NMS\n→ proposals", "head",
                fs=7.4, sfs=5.8)
    d.arrow(fpn, rpn)
    roi = d.box(43, 20, 14, 10, "RoIAlign", "7 × 7 features", "conv", fs=7.6,
                sfs=5.8)
    d.arrow(fpn, roi)
    d.arrow(rpn, roi, color="#C8871B", lw=0.8, ls=(0, (3, 2)))
    hd = d.box(60, 18, 15, 14, "Box head", "2 × FC-1024", "head", fs=7.8, sfs=6)
    d.arrow(roi, hd)
    cls = d.box(78, 28, 10, 10, "Class + box", "one class per\nacupoint", "head",
                fs=7.0, sfs=5.6)
    d.arrow(hd, cls)
    out = d.box(90, 28, 7.5, 10, "Box\ncentre", "= keypoint", "output", fs=6.8,
                sfs=5.4)
    d.arrow(cls, out)
    d.text(45, 16.0, "acupoints are modelled as small objects; the highest-scoring "
                   "box centre is the prediction", fontsize=7.6, color=MUTED,
           ha="center", style="italic")


def _yolo_backbone(d, blocks, head_label, input_note="320×320×3"):
    inp = d.box(2, 24, 8, 12, "Input", input_note, "input")
    bb = d.box(12, 20, 20, 16, blocks[0], blocks[1], "conv", fs=8.2, sfs=5.8)
    d.arrow(inp, bb)
    neck = d.box(35, 20, 20, 16, "PAN-FPN neck", "top-down + bottom-up\nP3 · P4 · P5",
                 "fusion", fs=8.2, sfs=5.8)
    d.arrow(bb, neck)
    heads = []
    for i, (y, lab) in enumerate([(35, "P3 · 80×80"), (27, "P4 · 40×40"),
                                  (19, "P5 · 20×20")]):
        h = d.box(60, y, 17, 6.6, f"{head_label} {lab}", fs=6.8, kind="head")
        d.arrow(neck, h)
        heads.append(h)
    dec = d.box(81, 24, 9, 12, "Decode", "scores + coords", "head", fs=7.4,
                sfs=5.6)
    for h in heads:
        d.arrow(h, dec, color="#C8871B", lw=0.8, shrinkA=0, shrinkB=0)
    out = d.box(92, 25, 5.5, 10, "NMS →\npoints", fs=6.4, sfs=5.2, kind="output")
    d.arrow(dec, out)


def arch_yolov5u(d):
    _yolo_backbone(d, ("CSPDarknet53", "C3 blocks · SPPF"),
                   "Detect")
    d.text(50, 16.0, "YOLOv5u detection head: one class per acupoint; the box "
                     "centre is the keypoint", fontsize=7.8, color=MUTED,
           ha="center", style="italic")


def arch_yolov8(d):
    _yolo_backbone(d, ("CSPDarknet (C2f)", "3 stages · SPPF"),
                   "Pose head")
    d.text(50, 16.0, "decoupled head predicts box, class and K × (x, y, visibility) "
                     "simultaneously", fontsize=7.8, color=MUTED, ha="center",
           style="italic")


def arch_yolo11(d):
    _yolo_backbone(d, ("C3k2 + C2PSA", "3 stages · SPPF"),
                   "Pose head")
    d.text(50, 16.0, "C3k2 blocks and a positional self-attention stage feed the "
                     "pose head", fontsize=7.8, color=MUTED, ha="center",
           style="italic")


def build_all():
    sheet("hrnet_w32", "hrnet_w32", "Heatmap regression",
          "High-resolution network with parallel multi-resolution branches",
          "MSE heatmap", arch_hrnet)
    sheet("simple_baseline", "simple_baseline", "Heatmap regression",
          "ResNet-50 with a three-stage transposed-convolution decoder",
          "MSE heatmap", arch_simple_baseline)
    sheet("san", "san", "Heatmap regression",
          "SimpleBaseline topology with train-time style augmentation",
          "MSE heatmap", arch_san)
    sheet("hourglass", "hourglass", "Heatmap regression",
          "Stacked encoder–decoder hourglasses with intermediate supervision",
          "MSE heatmap", arch_hourglass, ylim=(2, 48))
    sheet("cpm", "cpm", "Heatmap regression",
          "Convolutional pose machines with iterative belief refinement",
          "MSE heatmap", arch_cpm)
    sheet("convnextv2_t", "convnextv2_t", "Heatmap regression",
          "ConvNeXt-V2-Tiny backbone with a deconvolution heatmap head",
          "MSE heatmap", arch_convnext)
    sheet("swin_t", "swin_t", "Heatmap regression",
          "Swin-Tiny window-attention backbone with a deconvolution head",
          "MSE heatmap", arch_swin)
    sheet("vitpose_s", "vitpose_s", "Heatmap regression",
          "ViT-S/16 patch encoder with a light deconvolution decoder",
          "MSE heatmap", arch_vitpose)
    sheet("simcc_res50", "simcc_res50", "Coordinate classification",
          "ResNet-50 features with x/y coordinate-classification heads",
          "KL divergence on bins", arch_simcc)
    sheet("rtmpose_s", "rtmpose_s", "Coordinate classification",
          "CSPNeXt-S backbone with SimCC heads",
          "KL divergence on bins", arch_rtmpose)
    sheet("pipnet_r18", "pipnet_r18", "Regression / classical",
          "ResNet-18 heatmap with differentiable soft-argmax decoding",
          "L1 on coordinates", arch_pipnet)
    sheet("pixel_linear", "classical_hog", "Regression / classical",
          "Linear regression on a 32×32 grayscale thumbnail",
          "L1 on coordinates", arch_pixel_linear)
    sheet("faster_rcnn", "faster_rcnn", "Detection",
          "Faster R-CNN with one object class per acupoint",
          "detection losses", arch_faster_rcnn)
    sheet("yolov5u", "yolov5u", "Detection",
          "YOLOv5u single-stage detector, one class per acupoint",
          "detection losses", arch_yolov5u)
    sheet("yolov8_pose", "yolov8_pose", "Detection",
          "YOLOv8-nano pose model (decoupled keypoint head)",
          "pose + detection losses", arch_yolov8)
    sheet("yolo11_pose", "yolo11_pose", "Detection",
          "YOLO11-nano pose model (C3k2 + C2PSA backbone)",
          "pose + detection losses", arch_yolo11)


# ------------------------------------------------------------- taxonomy
def fig_taxonomy():
    f = fig(13.333, 7.5)
    ax = f.add_axes([0.045, 0.075, 0.94, 0.79])
    ax.set_xlim(0, 100)
    ax.set_ylim(14, 96)
    ax.axis("off")

    cards = [
        ("Heatmap regression", "8 models",
         ["Hourglass", "CPM", "SimpleBaseline-R50", "SAN-R50", "HRNet-W32",
          "ConvNeXtV2-T", "Swin-T", "ViTPose-S"],
         "dense K × 56 × 56 heat-maps", "argmax + sub-pixel refinement",
         "MSE on Gaussian heat-maps"),
        ("Coordinate classification", "2 models",
         ["SimCC-R50", "RTMPose-S"],
         "K × 2 × 256 bin logits", "argmax per axis",
         "KL divergence on bins"),
        ("Regression / classical", "2 models",
         ["PIPNet-R18", "Pixel-Linear"],
         "K × 2 coordinates", "soft-argmax / direct",
         "L1 on coordinates"),
        ("Detection", "4 models",
         ["Faster R-CNN", "YOLOv5u", "YOLOv8-pose", "YOLO11-pose"],
         "boxes (+ K × 3 keypoints)", "NMS, box centre",
         "detection / pose losses"),
    ]
    ys = [78, 58, 38, 18]
    H = 17
    for (fam, count, models, out, dec, loss), y in zip(cards, ys):
        col = FAMILY_COLOR[fam]
        ax.add_patch(Rectangle((0, y), 100, H, facecolor="#FAFBFC",
                               edgecolor="none", zorder=0))
        ax.add_patch(Rectangle((0, y), 0.7, H, facecolor=col, edgecolor="none"))
        ax.text(1.6, y + 13.4, fam, fontsize=12.5, fontweight="bold", color=col,
                va="center")
        ax.text(1.6, y + 10.2, count, fontsize=8, color=MUTED, va="center")
        # model chips, wrapped over two rows
        rows = [models[:4], models[4:]] if len(models) > 4 else [models]
        for r, row in enumerate(rows):
            x = 1.6
            for m in row:
                w = len(m) * 0.60 + 1.4
                ax.add_patch(Rectangle((x, y + 5.4 - r * 4.1), w, 3.5,
                                       facecolor=col, alpha=0.10,
                                       edgecolor=col, lw=0.5))
                ax.text(x + w / 2, y + 7.15 - r * 4.1, m, fontsize=6.9,
                        color=INK2, ha="center", va="center")
                x += w + 1.0
        # right-hand mini table
        tx, vx = 67, 77
        for r, (lab, val) in enumerate([("Prediction", out), ("Decoder", dec),
                                        ("Objective", loss)]):
            yy = y + 13.0 - r * 4.4
            ax.text(tx, yy, lab, fontsize=6.6, color=MUTED, va="center",
                    fontweight="bold")
            ax.text(vx, yy, val, fontsize=7.6, color=INK2, va="center")

    title(f, "Sixteen models, four ways to predict an acupoint",
          "The benchmark spans heat-map regression, coordinate classification, "
          "direct regression and object detection")
    footer(f, "All keypoint models take a 224 × 224 crop and output K = 5 / 12 / 13 "
              "points; detectors run at 320 × 320 (YOLO) or native resolution "
              "(Faster R-CNN).")
    save(f, "architecture/taxonomy.png")


if __name__ == "__main__":
    fig_taxonomy()
    build_all()
