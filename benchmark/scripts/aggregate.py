#!/usr/bin/env python3
"""Aggregate every run into multi-metric tables (markdown + LaTeX).

- scans runs/**/result.json (skips *_smoke / _smoke_* / runs_legacy)
- prefers recomputation from test_pred.npz so all runs share one definition
- mean +- std over seeds
- LaTeX (booktabs): best bold, second underline (ties share decoration)
- outputs: RESULTS.md, results_all.csv, latex/*.tex, latex/RESULTS_TABLES.tex
"""
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LATEX = ROOT / "latex"
LATEX.mkdir(exist_ok=True)

DISPLAY = {
    "hourglass": "Hourglass", "cpm": "CPM", "simple_baseline": "SimpleBaseline-R50",
    "san": "SAN-R50", "hrnet_w32": "HRNet-W32", "convnextv2_t": "ConvNeXtV2-T",
    "swin_t": "Swin-T", "vitpose_s": "ViTPose-S", "simcc_res50": "SimCC-R50",
    "rtmpose_s": "RTMPose-S", "pipnet_r18": "PIPNet-R18",
    "classical_hog": "Pixel-Linear", "faster_rcnn": "Faster R-CNN",
    "yolov5u": "YOLOv5u", "yolov8_pose": "YOLOv8-pose", "yolo11_pose": "YOLO11-pose",
}
DATASETS = ["hand", "face", "ear"]
DS_TITLE = {"hand": "Hand (5 acupoints)", "face": "Face (12 acupoints)",
            "ear": "Ear (13 acupoints)"}
METRICS = [
    # key, label, direction(+1 higher better / -1 lower better), format
    ("nme", "NME$\\downarrow$", -1, "4"),
    ("pck01", "PCK@0.01$\\uparrow$", 1, "4"),
    ("pck02", "PCK@0.02$\\uparrow$", 1, "4"),
    ("pck05", "PCK@0.05$\\uparrow$", 1, "4"),
    ("pck10", "PCK@0.10$\\uparrow$", 1, "4"),
    ("auc_pck", "AUC$\\uparrow$", 1, "4"),
    ("fail10", "Fail@0.1$\\downarrow$", -1, "4"),
]
EFF_METRICS = [
    ("params_m", "Params (M)$\\downarrow$", -1, "2"),
    ("latency_ms", "Latency (ms)$\\downarrow$", -1, "3"),
]
WITH_STD = {"nme", "pck05"}


_MANIFESTS = {}


def exact_diag(d):
    """Recompute the bbox diagonal in the stored coordinate space.

    The dataset stored diag*|hypot(sx,sy)/sqrt(2)|, which over-estimates the
    exact resized diagonal by up to 10% on the 4:3 hand images. Detection runs
    store original-space coordinates and are unaffected.
    """
    meta = d["meta"].item()
    if isinstance(meta, bytes):
        meta = meta.decode()
    meta = json.loads(meta)
    ds = meta["dataset"]
    if ds not in _MANIFESTS:
        _MANIFESTS[ds] = json.load(open(ROOT / "datasets" / f"{ds}.json"))
    by = {str(Path(s["image"])): s for s in _MANIFESTS[ds]["samples"]}
    out = []
    for path in [str(x) for x in d["image"]]:
        s = by[path]
        bx, by_, bw, bh = s["bbox"]
        if meta.get("coord_space") == "input":
            S = float(meta["size"])
            out.append(math.hypot(bw * S / s["width"], bh * S / s["height"]))
        else:
            out.append(math.hypot(bw, bh))
    return np.asarray(out)


def npz_metrics(p):
    d = np.load(p, allow_pickle=False)
    pred, gt, mask, diag = d["pred"], d["gt"], d["mask"], exact_diag(d)
    err = np.linalg.norm(pred - gt, axis=-1) / diag[:, None]
    m = mask > 0
    if m.sum() == 0:
        return None, None
    e = err[m]
    out = {"nme": float(e.mean()), "nme_median": float(np.median(e)),
           "n": int(m.sum()), "fail10": float((e > 0.1).mean())}
    for a in [0.01, 0.02, 0.05, 0.10]:
        out[f"pck{int(round(a*100)):02d}"] = float((e <= a).mean())
    grid = np.linspace(0, 0.1, 101)
    pck = np.array([(e <= a).mean() for a in grid])
    out["auc_pck"] = float(np.trapz(pck, grid) / 0.1)
    K = pred.shape[1]
    out["pck05_per_kp"] = [float((err[:, k][mask[:, k] > 0] <= 0.05).mean())
                           if (mask[:, k] > 0).any() else float("nan") for k in range(K)]
    out["det_rate"] = float((np.abs(pred).sum(-1)[m] > 0).mean())
    return out, (err, mask, np.array(["/dorsum" in s for s in d["image"]]),
                 np.array(["/palm" in s for s in d["image"]]))


def collect():
    runs = []
    for p in ROOT.rglob("result.json"):
        rel = p.relative_to(ROOT)
        if "_smoke" in str(rel) or "runs_legacy" in str(rel):
            continue
        try:
            r = json.load(open(p))
        except Exception:
            continue
        if "test" not in r:
            continue
        run = dict(r)
        run["path"] = str(p.parent.relative_to(ROOT))
        npz = p.parent / "test_pred.npz"
        run["npz"] = str(npz) if npz.exists() else None
        if npz.exists():
            mm, aux = npz_metrics(npz)
            if mm:
                run["test_npz"] = mm
                run["_aux"] = aux
        runs.append(run)
    return runs


def get(run, key):
    """prefer npz recomputation, fall back to result.json"""
    t = run.get("test_npz") or run.get("test", {})
    if key in t:
        return t[key]
    return run.get(key)


def mean_std(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals, ddof=0))


def decorate(values, direction):
    """Return set of keys that are best / second among finite values."""
    pairs = [(k, v) for k, v in values.items() if v is not None and not math.isnan(v)]
    if not pairs:
        return set(), set()
    pairs.sort(key=lambda kv: kv[1], reverse=(direction > 0))
    best = pairs[0][1]
    best_keys = {k for k, v in pairs if abs(v - best) <= 1e-9}
    rest = [(k, v) for k, v in pairs if k not in best_keys]
    if not rest:
        return best_keys, set()
    second = rest[0][1]
    second_keys = {k for k, v in rest if abs(v - second) <= 1e-9}
    return best_keys, second_keys


def fmt(v, nd):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    return f"{v:.{nd}f}"


def main_table(runs, dataset, split="grouped"):
    """Rows = model, cols = metrics. mean +- std over seeds."""
    tab = defaultdict(lambda: defaultdict(list))
    extra = {}
    for r in runs:
        if r["dataset"] != dataset or r.get("split", "grouped") != split:
            continue
        if r["model"] not in DISPLAY:
            continue
        for key, *_ in METRICS + EFF_METRICS:
            v = get(r, key)
            if v is not None:
                tab[r["model"]][key].append(float(v))
        extra.setdefault(r["model"], []).append(r["seed"])

    models = [m for m in tab if len(tab[m].get("pck05", [])) > 0]
    means = {m: {k: mean_std(v)[0] for k, v in tab[m].items()} for m in models}
    # overall rank: mean rank across primary metrics
    prim = ["nme", "pck02", "pck05", "auc_pck"]
    rank_sums = defaultdict(float)
    for key in prim:
        vals = {m: means[m].get(key) for m in models}
        ok = {m: v for m, v in vals.items() if v is not None}
        order = sorted(ok, key=lambda m: ok[m], reverse=(dict((k, d) for k, _, d, _ in METRICS)[key] > 0))
        for i, m in enumerate(order):
            rank_sums[m] += i + 1
    avg_rank = {m: rank_sums[m] / len(prim) for m in models}

    models.sort(key=lambda m: avg_rank[m])
    dec = {}
    for key, _, direction, nd in METRICS:
        dec[key] = decorate({m: (None if means[m].get(key) is None
                                else round(means[m][key], int(nd))) for m in models}, direction)

    # LaTeX
    colspec = "l" + "c" * len(METRICS) + "c"
    split_note = (" — strict cross-session split (held-out visual cluster)"
                  if split == "strict" else "")
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             f"\\caption{{Test-set performance on {DS_TITLE[dataset]}{split_note} "
             f"(mean over seeds; best in \\textbf{{bold}}, second \\underline{{underlined}}).}}",
             f"\\label{{tab:{dataset}_{split}_main}}",
             r"\resizebox{\textwidth}{!}{%",
             f"\\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    head = "Model & " + " & ".join(lbl for _, lbl, _, _ in METRICS) + " & Avg. rank \\\\"
    lines.append(head)
    lines += [r"\midrule"]
    md = [f"### {DS_TITLE[dataset]}{split_note}", "",
          "| Model | " + " | ".join(lbl.replace("$\\uparrow$", "↑").replace("$\\downarrow$", "↓")
                                    for _, lbl, _, _ in METRICS) + " | Seeds |",
          "|" + "---|" * (len(METRICS) + 2)]
    for m in models:
        cells = []
        for key, _, _, nd in METRICS:
            mu, sd = mean_std(tab[m].get(key, []))
            s = fmt(mu, nd)
            if m in dec[key][0]:
                s = f"\\textbf{{{s}}}" if s != "--" else s
            elif m in dec[key][1]:
                s = f"\\underline{{{s}}}" if s != "--" else s
            if sd is not None and key in WITH_STD and len(tab[m].get(key, [])) > 1:
                s = s if s == "--" else f"{s}$\\pm${fmt(sd, nd)}"
            cells.append(s)
        lines.append(" & ".join([DISPLAY[m]] + cells + [f"{avg_rank[m]:.2f}"]) + r" \\")
        # markdown without +- clutter
        mc = []
        for key, _, _, nd in METRICS:
            mu, sd = mean_std(tab[m].get(key, []))
            s = fmt(mu, nd)
            if m in dec[key][0]:
                s = f"**{s}**"
            elif m in dec[key][1]:
                s = f"<u>{s}</u>"
            mc.append(s)
        md.append("| " + " | ".join([DISPLAY[m]] + mc + [str(len(tab[m]['pck05']))]) + " |")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    md += [""]
    return "\n".join(lines), "\n".join(md), models, means, tab


def efficiency_table(tab, models):
    """Params + latency (mean over runs; best bold, second underlined)."""
    mean = {m: {k: mean_std(tab[m].get(k, []))[0] for k, *_ in EFF_METRICS} for m in models}
    dec = {k: decorate({m: (None if mean[m][k] is None else round(mean[m][k], int(nd)))
                        for m in models}, d) for k, _, d, nd in EFF_METRICS}
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{Model size and single-image latency on one V100 "
             r"(batch 32 for keypoint models; detector/pose latency is per image). "
             r"Best bold, second underlined.}",
             r"\label{tab:efficiency}", r"\begin{tabular}{lcc}", r"\toprule",
             r"Model & Params (M)$\downarrow$ & Latency (ms)$\downarrow$ \\", r"\midrule"]
    md = ["### Efficiency", "", "| Model | Params (M) | Latency (ms) |", "|---|---|---|"]
    for m in models:
        cells = []
        for k, _, _, nd in EFF_METRICS:
            v = mean[m][k]
            s = fmt(v, nd)
            if m in dec[k][0]:
                s = f"\\textbf{{{s}}}"
            elif m in dec[k][1]:
                s = f"\\underline{{{s}}}"
            cells.append(s)
        lines.append(f"{DISPLAY[m]} & " + " & ".join(cells) + r" \\")
        plain = [c.replace("\\textbf{", "").replace("\\underline{", "").replace("}", "")
                 for c in cells]
        md.append(f"| {DISPLAY[m]} | {plain[0]} | {plain[1]} |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    md += [""]
    return "\n".join(lines) + "\n\n" + "\n".join(md)


def per_kp_table(runs, dataset, models, means, split="grouped"):
    names = None
    vals = defaultdict(list)
    for r in runs:
        if r["dataset"] != dataset or r.get("split", "grouped") != split:
            continue
        t = r.get("test_npz")
        if not t or r["model"] not in models:
            continue
        if names is None:
            meta = np.load(r["npz"], allow_pickle=False)["meta"].item()
            if isinstance(meta, bytes):
                meta = meta.decode()
            names = json.loads(meta)["keypoint_names"]
        vals[r["model"]].append(t["pck05_per_kp"])
    if not names:
        return ""
    k = len(names)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             f"\\caption{{Per-acupoint PCK@0.05 on {DS_TITLE[dataset]}"
             f"{' (strict cross-session)' if split == 'strict' else ''} "
             f"(mean over seeds; best bold, second underlined).}}",
             f"\\label{{tab:{dataset}_{split}_perkp}}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{l" + "c" * k + "}", r"\toprule",
             "Model & " + " & ".join(names) + r" \\", r"\midrule"]
    md = [f"### {DS_TITLE[dataset]} — per-acupoint PCK@0.05", "",
          "| Model | " + " | ".join(names) + " |", "|" + "---|" * (k + 1)]
    dec = {}
    mean_kp = {m: np.nanmean(np.stack(vals[m]), axis=0) for m in vals}
    for j in range(k):
        dec[j] = decorate({m: round(float(mean_kp[m][j]), 3) for m in mean_kp}, 1)
    for m in models:
        if m not in mean_kp:
            continue
        cells = []
        for j in range(k):
            v = float(mean_kp[m][j])
            s = "--" if math.isnan(v) else f"{v:.3f}"
            if j in dec and m in dec[j][0]:
                s = f"\\textbf{{{s}}}"
            elif j in dec and m in dec[j][1]:
                s = f"\\underline{{{s}}}"
            cells.append(s)
        lines.append(f"{DISPLAY[m]} & " + " & ".join(cells) + r" \\")
        mcells = []
        for j in range(k):
            v = float(mean_kp[m][j])
            s = "--" if math.isnan(v) else f"{v:.3f}"
            if j in dec and m in dec[j][0]:
                s = f"**{s}**"
            elif j in dec and m in dec[j][1]:
                s = f"<u>{s}</u>"
            mcells.append(s)
        md.append(f"| {DISPLAY[m]} | " + " | ".join(mcells) + " |")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    md += [""]
    return "\n".join(lines) + "\n\n" + "\n".join(md)


def side_table(runs, dataset):
    if dataset != "hand":
        return ""
    rows = defaultdict(lambda: [[], []])
    for r in runs:
        if r["dataset"] != dataset or r.get("split", "grouped") != "grouped":
            continue
        if r["model"] not in DISPLAY or not r.get("npz"):
            continue
        t = r.get("test_npz")
        if not t:
            continue
        err, mask, dors, palm = r["_aux"]
        for si, sel in enumerate([dors, palm]):
            e = err[sel][mask[sel] > 0]
            if e.size:
                rows[r["model"]][si].append(float((e <= 0.05).mean()))
    models = sorted(rows, key=lambda m: -np.mean(rows[m][0] + rows[m][1]))
    val = {m: (round(float(np.mean(rows[m][0])), 4), round(float(np.mean(rows[m][1])), 4))
           for m in models}
    d0 = decorate({m: val[m][0] for m in models}, 1)
    d1 = decorate({m: val[m][1] for m in models}, 1)

    def marked(m, j):
        s = f"{val[m][j]:.4f}"
        if m in (d0 if j == 0 else d1)[0]:
            return f"\\textbf{{{s}}}"
        if m in (d0 if j == 0 else d1)[1]:
            return f"\\underline{{{s}}}"
        return s

    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{PCK@0.05 by hand side (dorsum vs palm), seed-mean; best bold, second underlined.}",
             r"\label{tab:hand_side}", r"\begin{tabular}{lcc}", r"\toprule",
             r"Model & Dorsum & Palm \\", r"\midrule"]
    md = ["### Hand — PCK@0.05 by side", "", "| Model | Dorsum | Palm |", "|---|---|---|"]
    for m in models:
        lines.append(f"{DISPLAY[m]} & {marked(m,0)} & {marked(m,1)} \\\\")
        md.append(f"| {DISPLAY[m]} | {val[m][0]:.4f} | {val[m][1]:.4f} |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    md += [""]
    return "\n".join(lines) + "\n\n" + "\n".join(md)


def detect_table(runs):
    rows = defaultdict(dict)
    for r in runs:
        if r.get("split", "grouped") != "grouped":
            continue
        m = r["model"]
        if m not in ("faster_rcnn", "yolov5u", "yolov8_pose", "yolo11_pose"):
            continue
        t = r.get("test_npz")
        if not t:
            continue
        rows[(r["dataset"], m)][r["seed"]] = (t["det_rate"], t["pck05"], t["nme"])
    if not rows:
        return ""
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{Detection-paradigm models: localisation rate (fraction of visible "
             r"acupoints for which a detection is produced), PCK@0.05 and NME.}",
             r"\label{tab:detect}", r"\begin{tabular}{llccc}", r"\toprule",
             r"Dataset & Model & Det. rate & PCK@0.05 & NME \\", r"\midrule"]
    means = {(ds, m): (float(np.mean([v[0] for v in sd.values()])),
                       float(np.mean([v[1] for v in sd.values()])),
                       float(np.mean([v[2] for v in sd.values()])))
             for (ds, m), sd in rows.items()}
    dec = {}
    for ds in DATASETS:
        dd = {m: round(means[(ds, m)][0], 3) for (d, m) in means if d == ds}
        pp = {m: round(means[(ds, m)][1], 4) for (d, m) in means if d == ds}
        nn = {m: round(means[(ds, m)][2], 4) for (d, m) in means if d == ds}
        dec[ds] = (decorate(dd, 1), decorate(pp, 1), decorate(nn, -1))

    def mk(ds, m, j):
        v = means[(ds, m)][j]
        s = f"{v:.3f}" if j == 0 else f"{v:.4f}"
        for tag, deco in [("\\textbf", dec[ds][j][0]), ("\\underline", dec[ds][j][1])]:
            if m in deco:
                return f"{tag}{{{s}}}"
        return s

    md = ["### Detection-paradigm models", "",
          "| Dataset | Model | Det. rate | PCK@0.05 | NME |", "|---|---|---|---|---|"]
    for (ds, m) in sorted(means):
        lines.append(f"{ds} & {DISPLAY[m]} & {mk(ds,m,0)} & {mk(ds,m,1)} & {mk(ds,m,2)} \\\\")
        md.append(f"| {ds} | {DISPLAY[m]} | {means[(ds,m)][0]:.3f} | "
                  f"{means[(ds,m)][1]:.4f} | {means[(ds,m)][2]:.4f} |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    md += [""]
    return "\n".join(lines) + "\n\n" + "\n".join(md)


def leakage_table(runs):
    """grouped vs official split, PCK@0.05 / NME, seed 0 (all seeds if available)."""
    vals = defaultdict(lambda: {"grouped": [], "official": []})
    for r in runs:
        if r["dataset"] != "hand" or r["model"] not in DISPLAY:
            continue
        if not r.get("npz"):
            continue
        sp = r.get("split", "grouped")
        if sp not in ("grouped", "official"):
            continue
        vals[r["model"]][sp].append((get(r, "pck05"), get(r, "nme")))
    models = [m for m in vals if vals[m]["grouped"] and vals[m]["official"]]
    if not models:
        return ""
    models.sort(key=lambda m: -np.mean([v[0] for v in vals[m]["grouped"]]))
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{Leakage control on the hand dataset: official random split vs the "
             r"frame-group split (seed-mean). Grouping removes pairs with aHash distance $\leq 6$, "
             r"but 85\% of test frames still have a train frame within 16/256; these numbers are "
             r"frame-group, not cross-subject, performance.}",
             r"\label{tab:leakage}", r"\begin{tabular}{lcccc}", r"\toprule",
             r"Model & PCK@0.05 (official) & PCK@0.05 (grouped) & NME (official) & NME (grouped) \\",
             r"\midrule"]
    md = ["### Hand — official vs grouped split (leakage control)", "",
          "| Model | PCK@0.05 official | PCK@0.05 grouped | NME official | NME grouped |",
          "|---|---|---|---|---|"]
    mv = {m: (float(np.mean([v[0] for v in vals[m]["official"]])),
              float(np.mean([v[0] for v in vals[m]["grouped"]])),
              float(np.mean([v[1] for v in vals[m]["official"]])),
              float(np.mean([v[1] for v in vals[m]["grouped"]]))) for m in models}
    dd = [decorate({m: round(mv[m][j], 4) for m in models}, 1 if j < 2 else -1)
          for j in range(4)]

    def mk(m, j):
        s = f"{mv[m][j]:.4f}"
        if m in dd[j][0]:
            return f"\\textbf{{{s}}}"
        if m in dd[j][1]:
            return f"\\underline{{{s}}}"
        return s

    for m in models:
        lines.append(f"{DISPLAY[m]} & {mk(m,0)} & {mk(m,1)} & {mk(m,2)} & {mk(m,3)} \\\\")
        md.append(f"| {DISPLAY[m]} | " + " | ".join(f"{mv[m][j]:.4f}" for j in range(4)) + " |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    md += [""]
    return "\n".join(lines) + "\n\n" + "\n".join(md)


def bootstrap(runs, dataset, models, means, n_boot=2000, seed=0, split="grouped"):
    """Per-image bootstrap CI for the best model's NME and PCK@0.05."""
    if not models:
        return ""
    best = max(models, key=lambda m: means[m].get("pck05", -1))
    rows = [r for r in runs if r["dataset"] == dataset and r["model"] == best
            and r.get("split", "grouped") == split and r.get("npz")]
    if not rows:
        return ""
    # use median-seed run
    rows.sort(key=lambda r: r["seed"])
    r = rows[len(rows) // 2]
    err, mask, _, _ = r["_aux"]
    rng = np.random.default_rng(seed)
    n = err.shape[0]
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        e = err[idx][mask[idx] > 0]
        stats.append((e.mean(), (e <= 0.05).mean()))
    stats = np.array(stats)
    lo, hi = np.percentile(stats, [2.5, 97.5], axis=0)
    mu = stats.mean(0)
    txt = (f"Best {dataset}{' [strict cross-session]' if split == 'strict' else ''} "
           f"model ({DISPLAY[best]}) test-set bootstrap 95% CI "
           f"({n_boot} image resamples, seed {r['seed']}): "
           f"NME = {mu[0]:.4f} [{lo[0]:.4f}, {hi[0]:.4f}], "
           f"PCK@0.05 = {mu[1]:.4f} [{lo[1]:.4f}, {hi[1]:.4f}], "
           f"N_test_images = {n}.")
    with open(LATEX / "bootstrap_ci.txt", "a") as f:
        f.write(txt + "\n")
    return txt


def main():
    runs = collect()
    print(f"collected {len(runs)} runs")
    tex_parts, md_parts = [], [
        "# Acupoint benchmark — results\n",
        "> Hand: the primary result is the **strict cross-session** table "
        "(search `strict cross-session`). The first hand table is the frame-group "
        "split and is only a reference (it still contains near-duplicate frames).\n",
    ]
    (LATEX / "bootstrap_ci.txt").write_text("")
    all_models = {}
    for ds in DATASETS:
        tex, md, models, means, tab = main_table(runs, ds)
        if not models:
            continue
        all_models[ds] = (models, means)
        tex_parts.append(tex)
        md_parts.append(md)
        (LATEX / f"tab_{ds}_main.tex").write_text(tex + "\n")
        pk = per_kp_table(runs, ds, models, means)
        if pk:
            tex, mdt = pk.split("\n\n", 1)
            tex_parts.append(tex)
            md_parts.append(mdt)
            (LATEX / f"tab_{ds}_perkp.tex").write_text(tex + "\n")
        if ds == "hand":
            eff = efficiency_table(tab, models)
            if eff:
                tex, mdt = eff.split("\n\n", 1)
                tex_parts.append(tex)
                md_parts.append(mdt)
                (LATEX / "tab_efficiency.tex").write_text(tex + "\n")
            st = side_table(runs, ds)
            if st:
                tex, mdt = st.split("\n\n", 1)
                tex_parts.append(tex)
                md_parts.append(mdt)
                (LATEX / "tab_hand_side.tex").write_text(tex + "\n")
        boot = bootstrap(runs, ds, models, means)
        if boot:
            if len([p for p in md_parts if p.startswith("### Bootstrap CI")]) == 0:
                md_parts.append("### Bootstrap CI")
            md_parts.append(boot + "\n")

        if ds == "hand":
            stex, smd, smodels, smeans, stab = main_table(runs, "hand", split="strict")
            if smodels:
                tex_parts.append(stex)
                md_parts.append(smd)
                (LATEX / "tab_hand_strict.tex").write_text(stex + "\n")
                pk = per_kp_table(runs, "hand", smodels, smeans, split="strict")
                if pk:
                    tex, mdt = pk.split("\n\n", 1)
                    tex_parts.append(tex)
                    md_parts.append(mdt)
                    (LATEX / "tab_hand_strict_perkp.tex").write_text(tex + "\n")
                sboot = bootstrap(runs, "hand", smodels, smeans, split="strict")
                if sboot:
                    md_parts.append(sboot + "\n")

    dt = detect_table(runs)
    if dt:
        tex, mdt = dt.split("\n\n", 1)
        tex_parts.append(tex)
        md_parts.append(mdt)
        (LATEX / "tab_detect.tex").write_text(tex + "\n")
    lk = leakage_table(runs)
    if lk:
        tex, mdt = lk.split("\n\n", 1)
        tex_parts.append(tex)
        md_parts.append(mdt)
        (LATEX / "tab_leakage.tex").write_text(tex + "\n")

    # Put the strict cross-session hand tables first; the frame-group hand
    # tables follow as a reference. Rename the files accordingly so that
    # tab_hand_main.tex is the honest (strict) hand result.
    def take_tex(label):
        for i, p in enumerate(tex_parts):
            if f"\\label{{{label}}}" in p:
                return tex_parts.pop(i)
        return None

    sm = take_tex("tab:hand_strict_main")
    spk = take_tex("tab:hand_strict_perkp")
    gm = take_tex("tab:hand_grouped_main")
    gpk = take_tex("tab:hand_grouped_perkp")
    front = [x for x in [sm, spk, gm, gpk] if x]
    if front:
        tex_parts = front + tex_parts
    if sm:
        (LATEX / "tab_hand_main.tex").write_text(sm + "\n")
    if spk:
        (LATEX / "tab_hand_perkp.tex").write_text(spk + "\n")
    if gm:
        (LATEX / "tab_hand_grouped_main.tex").write_text(gm + "\n")
    if gpk:
        (LATEX / "tab_hand_grouped_perkp.tex").write_text(gpk + "\n")

    pre = (r"\documentclass{article}" "\n" r"\usepackage{booktabs}" "\n"
           r"\usepackage{graphicx}" "\n"
           r"\usepackage[margin=1in]{geometry}" "\n" r"\begin{document}" "\n"
           r"Tables for the acupoint benchmark. Best bold, second underlined." "\n\n")
    (LATEX / "RESULTS_TABLES.tex").write_text(pre + "\n\n".join(tex_parts) + "\n\\end{document}\n")
    (ROOT / "RESULTS.md").write_text("\n".join(md_parts) + "\n")

    # raw CSV
    keys = ["dataset", "model", "split", "seed", "nme", "nme_median", "pck01", "pck02",
            "pck05", "pck10", "auc_pck", "fail10", "n", "params_m", "latency_ms", "run"]
    with open(ROOT / "results_all.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in sorted(runs, key=lambda r: (r["dataset"], r["model"], r["seed"])):
            t = r.get("test_npz") or r.get("test", {})
            row = [r["dataset"], r["model"], r.get("split", "grouped"), r["seed"]]
            for k in ["nme", "nme_median", "pck01", "pck02", "pck05", "pck10", "auc_pck",
                      "fail10", "n"]:
                row.append(t.get(k))
            row.append(r.get("params_m"))
            row.append(r.get("latency_ms"))
            row.append(r["path"])
            w.writerow(row)
    print("wrote RESULTS.md, results_all.csv, latex/*.tex")


if __name__ == "__main__":
    main()
