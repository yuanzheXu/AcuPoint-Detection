#!/usr/bin/env python3
"""Faster R-CNN baseline: each acupoint is a small detection box; box centre = keypoint."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import evaluate_coords, load_manifest, save_preds

ROOT = Path(__file__).resolve().parents[1]


class DetDataset(Dataset):
    def __init__(self, manifest, split, yolo_root, train=False):
        self.m = manifest
        self.idx = manifest["splits"][split]
        self.root = yolo_root
        self.train = train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        orig_i = self.idx[i]
        s = self.m["samples"][orig_i]
        img = Image.open(s["image"]).convert("RGB")
        img_t = torchvision.transforms.functional.to_tensor(img)
        labels = []
        for sp in ["train", "val", "test"]:
            p = self.root / "labels" / sp / f"{self.m['name']}_{orig_i:06d}.txt"
            if p.exists():
                lines = [l for l in p.read_text().strip().splitlines() if l.strip()]
                labels.append((sp, lines))
                break
        boxes, cls = [], []
        if labels:
            W, H = s["width"], s["height"]
            for line in labels[0][1]:
                c, cx, cy, bw, bh = line.split()
                c, cx, cy, bw, bh = int(c), float(cx) * W, float(cy) * H, float(bw) * W, float(bh) * H
                boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
                cls.append(c + 1)
        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4))
        cls = torch.tensor(cls, dtype=torch.int64) if cls else torch.zeros((0,), dtype=torch.int64)
        return img_t, {"boxes": boxes, "labels": cls}, orig_i


def collate(batch):
    imgs, tgts, ids = zip(*batch)
    return list(imgs), list(tgts), list(ids)


@torch.no_grad()
def collect(model, ds, device, K, batch=1):
    preds, gts, msks, diags, paths = [], [], [], [], []
    model.eval()
    for img_t, _, oid in DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=collate):
        s = ds.m["samples"][oid[0]]
        out = model([img_t[0].to(device)])[0]
        p = torch.zeros(K, 2)
        for k in range(K):
            mm = out["labels"] == (k + 1)
            if mm.any():
                j = int(out["scores"][mm].argmax())
                b = out["boxes"][mm][j]
                p[k] = torch.tensor([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        bx, by, bw, bh = s["bbox"]
        preds.append(p)
        gts.append(torch.tensor([[x, y] for x, y, _ in s["keypoints"]], dtype=torch.float32))
        msks.append(torch.tensor([1.0 if v > 0 else 0.0 for _, _, v in s["keypoints"]]))
        diags.append(torch.tensor(math.hypot(bw, bh)))
        paths.append(s["image"])
    return (torch.stack(preds), torch.stack(gts), torch.stack(msks), torch.stack(diags)), paths


@torch.no_grad()
def latency_ms(model, ds, device, n=16):
    model.eval()
    imgs = [ds[i][0].to(device) for i in range(min(n, len(ds)))]
    for i in range(3):
        model([imgs[i % len(imgs)]])
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for i in range(n):
        model([imgs[i % len(imgs)]])
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hand")
    ap.add_argument("--split", default="grouped", choices=["grouped", "official", "strict"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_manifest(args.dataset, args.split)
    K = m["num_keypoints"]
    yroot = ROOT / "datasets" / ("yolo" if args.split == "grouped" else f"yolo_{args.split}") / \
        args.dataset / "det"

    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, K + 1)
    model.to(device)

    tr = DetDataset(m, "train", yroot, True)
    va = DetDataset(m, "val", yroot, False)
    if args.smoke:
        tr.idx = tr.idx[:24]; va.idx = va.idx[:8]
    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    suffix = "" if args.split == "grouped" else f"_{args.split}"
    if args.smoke:
        suffix += "_smoke"
    outdir = ROOT / "runs" / f"{args.dataset}_faster_rcnn_seed{args.seed}{suffix}"
    outdir.mkdir(parents=True, exist_ok=True)
    log = open(outdir / "train.log", "w")

    best, best_ep, best_val = -1.0, -1, None
    nepochs = 1 if args.smoke else args.epochs
    for ep in range(1, nepochs + 1):
        model.train()
        tot, n = 0.0, 0
        t0 = time.time()
        for imgs, tgts, _ in tl:
            imgs = [i.to(device) for i in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                loss = sum(model(imgs, tgts).values())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item(); n += 1
        msg = {"epoch": ep, "loss": round(tot / max(n, 1), 5), "sec": round(time.time() - t0, 1)}
        if ep % 5 == 0 or ep == nepochs:
            (p, g, mk, d), _ = collect(model, va, device, K)
            vm = evaluate_coords(p, g, mk, d)
            msg.update({f"val_{k}": round(v, 4) if isinstance(v, float) else v for k, v in vm.items()})
            if vm["pck05"] > best:
                best, best_ep, best_val = vm["pck05"], ep, vm
                torch.save(model.state_dict(), outdir / "model.pt")
        print(json.dumps(msg), file=log, flush=True)
        print(json.dumps(msg), flush=True)
    log.close()

    if (outdir / "model.pt").exists():
        model.load_state_dict(torch.load(outdir / "model.pt", map_location=device))

    te = DetDataset(m, "test", yroot)
    if args.smoke:
        te.idx = te.idx[:8]
    (pred, gt, mask, diag), paths = collect(model, te, device, K)
    test = evaluate_coords(pred, gt, mask, diag)
    out = {"model": "faster_rcnn", "dataset": args.dataset, "seed": args.seed,
           "split": args.split, "best_val_pck05": best, "best_epoch": best_ep,
           "val": best_val, "test": test,
           "latency_ms": latency_ms(model, te, device),
           "params_m": sum(p.numel() for p in model.parameters()) / 1e6}
    json.dump(out, open(outdir / "result.json", "w"), indent=2)
    save_preds(outdir / "test_pred.npz", pred, gt, mask, diag, paths,
               meta={"model": "faster_rcnn", "dataset": args.dataset, "seed": args.seed,
                     "split": args.split, "keypoint_names": m["keypoint_names"],
                     "coord_space": "original"})
    print(json.dumps(out))


if __name__ == "__main__":
    main()
