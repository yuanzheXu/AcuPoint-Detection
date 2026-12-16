"""Shared visual language for the acupoint-benchmark figure suite.

One palette, one set of rcParams, one place to change the look.  Figures are
sized for 16:9 slides (13.333 x 7.5 in) and rendered at 200 dpi.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(r"D:/acupoint")
OUT = ROOT / "figures_ppt"

# ------------------------------------------------------------------ palette
INK = "#1B2430"
INK2 = "#3C4A59"
MUTED = "#77838F"
GRID = "#E4E8EC"
PANEL = "#F5F7F9"

# model families (colour-blind-safe, muted)
FAMILY_COLOR = {
    "Heatmap regression": "#2F6DB5",
    "Coordinate classification": "#C8871B",
    "Regression / classical": "#7A6FA8",
    "Detection": "#B03A2E",
}
FAMILY_ORDER = list(FAMILY_COLOR)

# body parts
PART_COLOR = {"hand": "#2F6DB5", "face": "#1E8B84", "ear": "#C8871B"}
PART_TITLE = {
    "hand": "Hand (5 acupoints)",
    "hand_grouped": "Hand · frame-group split",
    "face": "Face (12 landmarks)",
    "ear": "Ear (13 landmarks)",
}
SPLIT_COLOR = {"train": "#C9D6E6", "val": "#8FB0D4", "test": "#2F6DB5"}

# six categorical colours for series plots (Okabe-Ito, muted)
CAT6 = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]

GT_C = "#1B9E77"
PR_C = "#D7263D"
LINK_C = "#E0A030"

# module types inside architecture diagrams
MOD = {
    "input":   ("#EDF0F3", "#B9C2CC"),
    "conv":    ("#DCE7F3", "#2F6DB5"),
    "attn":    ("#D8EDEA", "#1E8B84"),
    "fusion":  ("#F7E9CF", "#C8871B"),
    "head":    ("#EADFF0", "#7A6FA8"),
    "output":  ("#FBE3DE", "#B03A2E"),
    "aux":     ("#F2F2F2", "#9AA4AE"),
    "loss":    ("#FFFFFF", "#9AA4AE"),
}


def apply_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.labelcolor": INK2,
        "axes.edgecolor": "#9AA4AE",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.handlelength": 1.6,
        "legend.columnspacing": 1.2,
        "lines.linewidth": 1.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.10,
        "text.color": INK,
    })


def fig(w=13.333, h=7.5):
    return plt.figure(figsize=(w, h))


def panel(ax, letter, x=0.0, y=1.02, fs=11):
    """Academic panel tag (a), (b), ... in the upper-left corner."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=fs, fontweight="bold", color=INK)


def titled(ax, letter, main, pad=8):
    """Left-aligned panel title that carries its own (a) tag."""
    ax.set_title(f"({letter})  {main}", loc="left", pad=pad)


def title(fig_, main, sub=None, x=0.045, y=0.965):
    fig_.text(x, y, main, fontsize=16, fontweight="bold", color=INK,
              ha="left", va="top")
    if sub:
        fig_.text(x, y - 0.045, sub, fontsize=10, color=MUTED,
                  ha="left", va="top")


def footer(fig_, text, x=0.045, y=0.022):
    fig_.text(x, y, text, fontsize=7.5, color=MUTED, ha="left", va="bottom")


def clean(ax, grid="y", spines=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in spines)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)


def save(fig_, relpath):
    """Save under figures_ppt/<relpath> as a 200-dpi PNG."""
    p = OUT / relpath
    p.parent.mkdir(parents=True, exist_ok=True)
    fig_.savefig(p)
    plt.close(fig_)
    print("[fig]", p)


# ------------------------------------------------------------- diagrams DSL
class Diagram:
    """Tiny block-diagram helper in a 0-100 x 0-56 data space."""

    def __init__(self, ax, w=100.0, h=56.0, ylo=10.0, yhi=52.0):
        self.ax = ax
        self.w, self.h = w, h
        self.ylo, self.yhi = ylo, yhi
        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        ax.axis("off")

    # coordinates are given in percent of the canvas width/height
    def _p(self, x, y):
        return (x / 100 * self.w,
                (y - self.ylo) / (self.yhi - self.ylo) * self.h)

    def box(self, x, y, w, h, title, sub=None, kind="conv", fs=8.2,
            sfs=6.8, lw=1.0, dashed=False, alpha=1.0, tcolor=None, z=3):
        px, py = self._p(x, y)
        pw = w / 100 * self.w
        ph = h / (self.yhi - self.ylo) * self.h
        fc, ec = MOD[kind]
        shake = 0.55
        p = FancyBboxPatch(
            (px, py), pw, ph,
            boxstyle=f"round,pad=0,rounding_size={shake}",
            linewidth=lw, facecolor=fc, edgecolor=ec, alpha=alpha,
            linestyle=(0, (3, 2)) if dashed else "solid", zorder=z,
        )
        self.ax.add_patch(p)
        cx, cy = px + pw / 2, py + ph / 2
        if sub:
            self.ax.text(cx, cy + ph * 0.14, title, ha="center", va="center",
                         fontsize=fs, fontweight="bold",
                         color=tcolor or INK, zorder=z + 1)
            self.ax.text(cx, cy - ph * 0.24, sub, ha="center", va="center",
                         fontsize=sfs, color=MUTED, zorder=z + 1, linespacing=1.05)
        else:
            self.ax.text(cx, cy, title, ha="center", va="center",
                         fontsize=fs, fontweight="bold",
                         color=tcolor or INK, zorder=z + 1, linespacing=1.1)
        return (x, y, w, h)

    def arrow(self, a, b, color=INK2, lw=0.9, style="-|>", rad=0.0,
              ls="solid", z=2, shrinkA=1.5, shrinkB=1.5):
        """a/b: (x, y) in percent, or box tuples (x, y, w, h) for side anchors."""
        pa = self._anchor(a, b)
        pb = self._anchor(b, a)
        ar = FancyArrowPatch(pa, pb, arrowstyle=style, mutation_scale=9,
                             linewidth=lw, color=color, linestyle=ls,
                             connectionstyle=f"arc3,rad={rad}",
                             shrinkA=shrinkA, shrinkB=shrinkB, zorder=z)
        self.ax.add_patch(ar)

    def _anchor(self, box_or_pt, other):
        if len(box_or_pt) != 4:
            return self._p(*box_or_pt)
        x, y, w, h = box_or_pt
        if len(other) == 4:
            ox, oy = other[0] + other[2] / 2, other[1] + other[3] / 2
        else:
            ox, oy = other
        cx, cy = x + w / 2, y + h / 2
        # choose the side facing the other element
        if abs(ox - cx) >= abs(oy - cy):
            return self._p(x + w, cy) if ox > cx else self._p(x, cy)
        return self._p(cx, y + h) if oy > cy else self._p(cx, y)

    def group(self, x, y, w, h, label, color="#9AA4AE", fs=7.5, ls=(0, (4, 3))):
        px, py = self._p(x, y)
        pw = w / 100 * self.w
        ph = h / (self.yhi - self.ylo) * self.h
        self.ax.add_patch(Rectangle((px, py), pw, ph, fill=False, ec=color,
                                    lw=0.9, ls=ls, zorder=1,
                                    joinstyle="round"))
        self.ax.text(px + 0.02 * self.w, py + ph - 0.015 * self.h, label,
                     ha="left", va="top", fontsize=fs, color=MUTED,
                     fontweight="bold", zorder=2)

    def line(self, pts, color="#9AA4AE", lw=1.0, ls="solid", z=2):
        xy = [self._p(x, y) for x, y in pts]
        self.ax.plot([p[0] for p in xy], [p[1] for p in xy], color=color,
                     lw=lw, ls=ls, zorder=z, solid_capstyle="round")

    def text(self, x, y, s, **kw):
        px, py = self._p(x, y)
        kw.setdefault("fontsize", 7)
        kw.setdefault("color", MUTED)
        self.ax.text(px, py, s, **kw)

    def brace(self, x, y, w, label, fs=7):
        """Horizontal bracket under a span, used for stage grouping."""
        px, py = self._p(x, y)
        pw = w / 100 * self.w
        self.ax.annotate("", xy=(px + pw, py), xytext=(px, py),
                         arrowprops=dict(arrowstyle="|-|,widthA=2.5,widthB=2.5",
                                         color=MUTED, lw=0.8))
        self.ax.text(px + pw / 2, py - 0.022 * self.h, label, ha="center",
                     va="top", fontsize=fs, color=MUTED)


def legend_modules(ax, items=None, ncol=None, y=-0.02, x=0.0):
    """Legend of module types, drawn as patches in axes coords."""
    items = items or [
        ("Input", "input"), ("Conv / CNN block", "conv"),
        ("Attention / transformer", "attn"), ("Feature fusion", "fusion"),
        ("Prediction head", "head"), ("Output", "output"),
    ]
    handles = []
    for name, kind in items:
        fc, ec = MOD[kind]
        handles.append(Rectangle((0, 0), 1, 1, facecolor=fc, edgecolor=ec,
                                 lw=0.9))
    leg = ax.legend(handles, [n for n, _ in items], loc="lower left",
                    bbox_to_anchor=(x, y), ncol=ncol or len(items),
                    frameon=False, fontsize=7.6, handlelength=1.2,
                    handleheight=0.9, columnspacing=1.4)
    for t in leg.get_texts():
        t.set_color(INK2)
    return leg
