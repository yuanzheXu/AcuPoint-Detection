"""Localization error budget from the strict cross-session hand runs in D:/acupoint.

Reads runs/*_strict/test_pred.npz, converts normalized localization error (NME) to
millimetres via an assumed physical hand-bbox diagonal, and exports:
  outputs/localization_error_summary.csv   per-model summary
  outputs/localization_error_by_point.csv  per-acupoint summary for best models
  outputs/localization_error_vectors.npz   normalized 2D error vectors (for coupling)
  outputs/localization_error_summary.md    human-readable table
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Benchmark root containing runs/**/hand_*_strict/test_pred.npz (not bundled in this repo).
ACU_ROOT = Path(os.environ.get("ACU_ROOT", "D:/acupoint"))
OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

HAND_DIAG_MM = 200.0          # assumed adult hand bbox diagonal
DIAG_MM_RANGE = (180.0, 200.0, 220.0)  # sensitivity range
KP_NAMES = ["TE3", "LI4", "LI5", "LU10", "HT7"]
TOL_MM = [3, 5, 8, 10, 15, 20, 30]


def find_strict_runs() -> list[tuple[str, Path]]:
    runs = []
    for p in sorted((ACU_ROOT / "runs").glob("hand_*_strict/test_pred.npz")):
        m = re.match(r"hand_(.+)_seed(\d+)_strict$", p.parent.name)
        if m:
            runs.append((m.group(1), p))
    for p in sorted((ACU_ROOT / "runs/yolo").glob("hand_*_strict/test_pred.npz")):
        m = re.match(r"hand_(.+)_seed(\d+)_strict$", p.parent.name)
        if m:
            runs.append((m.group(1), p))
    return runs


def load_run(path: Path):
    d = np.load(path, allow_pickle=True)
    pred, gt, mask, diag = d["pred"], d["gt"], d["mask"], d["diag"]
    vis = mask > 0
    # errors in the native coordinate space of the npz; diag is in the same space
    vec = pred - gt                                  # (N,K,2)
    nme_vec = vec / diag[:, None, None]              # normalized vector
    nme = np.linalg.norm(nme_vec, axis=-1)
    return nme_vec, nme, vis, diag


def main():
    runs = find_strict_runs()
    print(f"found {len(runs)} strict-split prediction files")

    rows = []
    pooled_vectors: dict[str, np.ndarray] = {}
    pooled_nme: dict[str, list[np.ndarray]] = {}
    pooled_vis: dict[str, list[np.ndarray]] = {}

    for model, path in runs:
        seed = int(re.search(r"seed(\d+)", path.parent.name).group(1))
        nme_vec, nme, vis, diag = load_run(path)
        e = nme[vis]
        emm = e * HAND_DIAG_MM
        row = dict(model=model, seed=seed, n_visible=int(vis.sum()),
                   nme_mean=float(e.mean()), nme_median=float(np.median(e)),
                   pck05=float((e <= 0.05).mean()),
                   mm_mean=float(emm.mean()), mm_median=float(np.median(emm)),
                   mm_p75=float(np.percentile(emm, 75)),
                   mm_p90=float(np.percentile(emm, 90)))
        for t in TOL_MM:
            row[f"within_{t}mm"] = float((emm <= t).mean())
        rows.append(row)

        v = nme_vec[vis]                              # (M,2) normalized vectors
        pooled_vectors.setdefault(model, []).append(
            np.concatenate([v, np.full((len(v), 1), seed)], axis=1))
        pooled_nme.setdefault(model, []).append(e)
        pooled_vis.setdefault(model, []).append(vis)

    df = pd.DataFrame(rows)

    # average over seeds per model (same convention as RESULTS.md)
    num_cols = [c for c in df.columns if c not in ("model", "seed")]
    agg = df.groupby("model")[num_cols].mean().reset_index()
    agg = agg.sort_values("mm_median")

    # sensitivity of mm numbers to the assumed hand diagonal
    for d in DIAG_MM_RANGE:
        agg[f"mm_median_diag{int(d)}"] = agg["nme_median"] * d

    agg.to_csv(OUT / "localization_error_summary.csv", index=False)

    # wave: save pooled normalized error vectors for coupling
    np.savez_compressed(
        OUT / "localization_error_vectors.npz",
        **{m.replace("_", ""): np.concatenate(v) for m, v in pooled_vectors.items()},
        keypoints=np.array(KP_NAMES),
    )

    # per-acupoint for the top models (by mm_median)
    top_models = list(agg["model"].head(4))
    per_point = []
    for model, path in runs:
        if model not in top_models:
            continue
        nme_vec, nme, vis, diag = load_run(path)
        for k, name in enumerate(KP_NAMES):
            m = vis[:, k]
            if m.sum() == 0:
                continue
            e = nme[m, k]
            per_point.append(dict(model=model, keypoint=name, n=int(m.sum()),
                                  nmm_median=float(e.mean()),  # kept for compatibility
                                  nme_mean=float(e.mean()), nme_median=float(np.median(e)),
                                  mm_median=float(np.median(e) * HAND_DIAG_MM),
                                  mm_mean=float(e.mean() * HAND_DIAG_MM),
                                  within_5mm=float((e * HAND_DIAG_MM <= 5).mean()),
                                  within_10mm=float((e * HAND_DIAG_MM <= 10).mean()),
                                  within_15mm=float((e * HAND_DIAG_MM <= 15).mean())))
    pp = pd.DataFrame(per_point)
    pp.drop(columns=["nmm_median"]).groupby(["model", "keypoint"]).mean(numeric_only=True).reset_index().to_csv(
        OUT / "localization_error_by_point.csv", index=False)

    # markdown summary for the top models
    show = agg.head(10)
    md = ["# 手部穴位定位误差（strict 跨会话划分，3 seeds 平均）", "",
          f"- 物理换算假设：手框对角线 = {HAND_DIAG_MM:.0f} mm（敏感范围 {DIAG_MM_RANGE[0]:.0f}–{DIAG_MM_RANGE[-1]:.0f} mm，见 CSV）",
          "- NME = 像素误差 / 标注框对角线；mm 误差 = NME × 对角线的物理长度",
          "- 数据来自 D:/acupoint/runs/**/hand_*_strict/test_pred.npz（仅可见关键点）", "",
          "| 模型 | NME中位 | NME均值 | PCK@0.05 | 中位误差mm | 均值mm | P90mm | ≤5mm | ≤10mm | ≤15mm | ≤20mm |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in show.iterrows():
        md.append(f"| {r['model']} | {r['nme_median']:.3f} | {r['nme_mean']:.3f} | {r['pck05']:.3f} | "
                  f"{r['mm_median']:.1f} | {r['mm_mean']:.1f} | {r['mm_p90']:.1f} | "
                  f"{r['within_5mm']:.1%} | {r['within_10mm']:.1%} | {r['within_15mm']:.1%} | {r['within_20mm']:.1%} |")
    (OUT / "localization_error_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(agg[["model", "nme_median", "nme_mean", "mm_median", "mm_mean", "mm_p90",
               "within_5mm", "within_10mm", "within_15mm"]].to_string(index=False))
    print("\nwrote:")
    for f in ["localization_error_summary.csv", "localization_error_by_point.csv",
              "localization_error_vectors.npz", "localization_error_summary.md"]:
        print("  outputs/" + f)


if __name__ == "__main__":
    main()
