#!/usr/bin/env python3
"""Collect all result.json files into a sortable markdown table."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

rows = []
for p in sorted(ROOT.rglob("result.json")):
    try:
        r = json.load(open(p))
    except Exception:
        continue
    t = r.get("test", {})
    rows.append({
        "dataset": r.get("dataset", "?"),
        "model": r.get("model", p.parent.name),
        "seed": r.get("seed", 0),
        "nme": t.get("nme"),
        "pck02": t.get("pck02"),
        "pck05": t.get("pck05"),
        "pck10": t.get("pck10"),
        "n": t.get("n"),
        "params_m": r.get("params_m"),
        "path": str(p.parent.relative_to(ROOT)),
    })

rows.sort(key=lambda r: (-(r["pck05"] or 0)))

lines = ["# Acupoint benchmark results\n",
         "| # | dataset | model | seed | NME | PCK@0.02 | PCK@0.05 | PCK@0.10 | n | params(M) | run |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for i, r in enumerate(rows, 1):
    def f(x, d=4):
        return "-" if x is None else f"{x:.{d}f}"
    lines.append(f"| {i} | {r['dataset']} | {r['model']} | {r['seed']} | {f(r['nme'])} | "
                 f"{f(r['pck02'])} | {f(r['pck05'])} | {f(r['pck10'])} | {r['n']} | "
                 f"{f(r['params_m'],1)} | {r['path']} |")
out = "\n".join(lines) + "\n"
(ROOT / "RESULTS.md").write_text(out)
print(out)
