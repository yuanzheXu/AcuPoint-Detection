#!/usr/bin/env python3
"""Unified trainer for heatmap / SimCC / regression acupoint models.

Saves per run:
  best.pt         best-val checkpoint (selected on val PCK@0.05)
  result.json     test + val metrics, params, latency
  test_pred.npz   test predictions (enables every downstream metric/figure)
  train.log       per-epoch JSON
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import models as zoo
from common import (AcuDataset, evaluate_coords, heatmap_to_coords, load_manifest,
                    make_heatmaps, save_preds, set_seed, simcc_targets, simcc_to_coords)

ROOT = Path(__file__).resolve().parents[1]


def predict(model, x, size=224):
    out = model(x)
    if model.kind == "heatmap":
        return heatmap_to_coords(out, model.stride)
    if model.kind == "simcc":
        px, py = out
        return simcc_to_coords(px, py, model.bins, size)
    return out


def loss_fn(model, out, kps, mask, size=224):
    if model.kind == "heatmap":
        hm = make_heatmaps(kps, mask, out.shape[-2], out.shape[-1], model.stride)
        return (((out - hm) ** 2) * mask[..., None, None]).sum() / (mask.sum() * out.shape[-2] * out.shape[-1] + 1e-6)
    if model.kind == "simcc":
        tx, ty = simcc_targets(kps, mask, out[0].shape[-1], size)
        px, py = out
        return (((px - tx) ** 2).mean(-1) * mask).sum() / (mask.sum() + 1e-6) + \
               (((py - ty) ** 2).mean(-1) * mask).sum() / (mask.sum() + 1e-6)
    # regression
    d = (out - kps) ** 2
    return (d.sum(-1) * mask).sum() / (mask.sum() * 2 + 1e-6)


@torch.no_grad()
def evaluate(model, loader, device, size=224):
    model.eval()
    preds, gts, msks, diags = [], [], [], []
    for img, kps, mask, diag in loader:
        pred = predict(model, img.to(device), size).cpu()
        preds.append(pred); gts.append(kps); msks.append(mask); diags.append(diag)
    return evaluate_coords(torch.cat(preds), torch.cat(gts), torch.cat(msks), torch.cat(diags))


@torch.no_grad()
def collect_and_time(model, loader, device, size=224):
    """Collect test predictions and measure pure forward latency (ms/image)."""
    model.eval()
    preds, gts, msks, diags = [], [], [], []
    for img, kps, mask, diag in loader:
        img = img.to(device)
        pred = predict(model, img, size).cpu()
        preds.append(pred); gts.append(kps); msks.append(mask); diags.append(diag)
    # latency: fixed batch of 32, 10 timed iterations after warmup
    if device == "cuda":
        x = torch.randn(32, 3, size, size, device=device)
        for _ in range(3):
            predict(model, x, size)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            predict(model, x, size)
        torch.cuda.synchronize()
        ms = (time.time() - t0) / (10 * 32) * 1000
    else:
        ms = float("nan")
    return (torch.cat(preds), torch.cat(gts), torch.cat(msks), torch.cat(diags)), ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="hand", choices=["hand", "face", "ear"])
    ap.add_argument("--split", default="grouped", choices=["grouped", "official", "strict"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke-test: limit samples")
    ap.add_argument("--out", default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_manifest(args.dataset, args.split)
    K = m["num_keypoints"]
    train_ds = AcuDataset(m, "train", args.size, train=True)
    val_ds = AcuDataset(m, "val", args.size, train=False)
    test_ds = AcuDataset(m, "test", args.size, train=False)
    if args.limit:
        train_ds.idx = train_ds.idx[:args.limit]
        val_ds.idx = val_ds.idx[:max(8, args.limit // 4)]
        test_ds.idx = test_ds.idx[:max(8, args.limit // 4)]
    def worker_init_fn(wid):
        # per-worker, reproducible augmentation stream
        seed = (torch.initial_seed() + wid) % (2 ** 32)
        random.seed(seed)

    tl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers,
                    drop_last=False, pin_memory=True, worker_init_fn=worker_init_fn)
    vl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers)
    testl = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers)

    model = zoo.build(args.model, K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    suffix = "" if args.split == "grouped" else f"_{args.split}"
    outdir = Path(args.out) if args.out else \
        ROOT / "runs" / f"{args.dataset}_{args.model}_seed{args.seed}{suffix}"
    outdir.mkdir(parents=True, exist_ok=True)
    log = open(outdir / "train.log", "w")

    best = -1.0
    best_state = None
    best_ep = -1
    best_val = None
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        tot, n = 0.0, 0
        for img, kps, mask, _ in tl:
            img, kps, mask = img.to(device), kps.to(device), mask.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                out = model(img)
                loss = loss_fn(model, out, kps, mask, args.size)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(img); n += len(img)
        sched.step()
        msg = {"epoch": ep, "loss": round(tot / max(n, 1), 6), "sec": round(time.time() - t0, 1)}
        if ep % 5 == 0 or ep == args.epochs:
            vm = evaluate(model, vl, device, args.size)
            msg.update({f"val_{k}": round(v, 4) if isinstance(v, float) else v for k, v in vm.items()})
            if vm["pck05"] > best:
                best, best_ep, best_val = vm["pck05"], ep, vm
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(best_state, outdir / "best.pt")
        print(json.dumps(msg), file=log, flush=True)
        print(json.dumps(msg), flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    (pred, gt, mask, diag), latency = collect_and_time(model, testl, device, args.size)
    test = evaluate_coords(pred, gt, mask, diag)
    res = {"model": args.model, "dataset": args.dataset, "seed": args.seed,
           "split": args.split, "best_val_pck05": best, "best_epoch": best_ep,
           "val": best_val, "test": test, "epochs": args.epochs,
           "lr": args.lr, "batch": args.batch, "size": args.size,
           "latency_ms": latency,
           "params_m": sum(p.numel() for p in model.parameters()) / 1e6}
    json.dump(res, open(outdir / "result.json", "w"), indent=2)
    save_preds(outdir / "test_pred.npz", pred, gt, mask, diag,
               [m["samples"][i]["image"] for i in test_ds.idx],
               meta={"model": args.model, "dataset": args.dataset, "seed": args.seed,
                     "split": args.split, "keypoint_names": m["keypoint_names"],
                     "coord_space": "input", "size": args.size})
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
