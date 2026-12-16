#!/usr/bin/env python3
"""Train/evaluate YOLO pose (v8/v11) or YOLOv5u detection as acupoint localizers."""
import argparse
import json
import math
from pathlib import Path

import torch

from common import evaluate_coords, load_manifest, save_preds

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {
    "yolov8_pose": "yolov8n-pose.pt",
    "yolo11_pose": "yolo11n-pose.pt",
    "yolov5u": "yolov5nu.pt",
}


def gt_for(manifest, i):
    s = manifest["samples"][i]
    bx, by, bw, bh = s["bbox"]
    return s, math.hypot(bw, bh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(WEIGHTS))
    ap.add_argument("--dataset", default="hand")
    ap.add_argument("--split", default="grouped", choices=["grouped", "official", "strict"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO
    is_pose = args.model.endswith("pose")
    yroot = ROOT / "datasets" / ("yolo" if args.split == "grouped" else f"yolo_{args.split}")
    data = yroot / args.dataset / ("pose" if is_pose else "det") / \
        f"{args.dataset}_{'pose' if is_pose else 'det'}.yaml"
    if not data.exists():
        raise FileNotFoundError(f"{data} missing; run scripts/to_yolo.py --scheme {args.split}")
    suffix = "" if args.split == "grouped" else f"_{args.split}"
    if args.smoke:
        suffix += "_smoke"
    outname = f"{args.dataset}_{args.model}_seed{args.seed}{suffix}"
    model = YOLO(str(ROOT / WEIGHTS[args.model]))
    model.train(data=str(data), epochs=1 if args.smoke else args.epochs,
                imgsz=args.imgsz, batch=args.batch, device=args.device,
                project=str(ROOT / "runs" / "yolo"), name=outname, seed=args.seed,
                workers=4, exist_ok=True, verbose=False, amp=False, plots=False)

    manifest = load_manifest(args.dataset, args.split)
    K = manifest["num_keypoints"]
    test_idx = manifest["splits"]["test"]
    if args.smoke:
        test_idx = test_idx[:8]
    preds, gts, msks, diags, paths = [], [], [], [], []
    tot_ms, n_ms = 0.0, 0
    for i in test_idx:
        s, diag = gt_for(manifest, i)
        r = model.predict(s["image"], imgsz=args.imgsz, verbose=False, device=args.device)[0]
        p = torch.zeros(K, 2)
        if is_pose and r.keypoints is not None and len(r.keypoints) > 0:
            kxy = r.keypoints.xy.cpu()
            conf = r.keypoints.conf.cpu()
            j = int(conf.mean(-1).argmax())          # best instance by mean confidence
            p = kxy[j]
            vis = (conf[j] > 0.1).float()
            for k in range(K):
                if vis[k] == 0:
                    p[k] = 0
        elif not is_pose and r.boxes is not None and len(r.boxes) > 0:
            cls = r.boxes.cls.cpu().long()
            conf = r.boxes.conf.cpu()
            xyxy = r.boxes.xyxy.cpu()
            for k in range(K):
                m = cls == k
                if m.any():
                    j = int(conf[m].argmax())
                    b = xyxy[m][j]
                    p[k] = torch.tensor([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        try:
            tot_ms += float(r.speed.get("inference", 0)); n_ms += 1
        except Exception:
            pass
        gt = torch.tensor([[x, y] for x, y, _ in s["keypoints"]], dtype=torch.float32)
        msk = torch.tensor([1.0 if v > 0 else 0.0 for _, _, v in s["keypoints"]])
        preds.append(p); gts.append(gt); msks.append(msk); diags.append(torch.tensor(diag))
        paths.append(s["image"])

    pred, gt, mask, diag = torch.stack(preds), torch.stack(gts), torch.stack(msks), torch.stack(diags)
    res = evaluate_coords(pred, gt, mask, diag)
    n_params = sum(p.numel() for p in model.model.parameters()) / 1e6
    out = {"model": args.model, "dataset": args.dataset, "seed": args.seed,
           "split": args.split, "test": res, "epochs": args.epochs,
           "imgsz": args.imgsz, "params_m": n_params,
           "latency_ms": tot_ms / max(n_ms, 1), "weights": str(model.ckpt_path)}
    d = ROOT / "runs" / "yolo" / outname
    d.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(d / "result.json", "w"), indent=2)
    save_preds(d / "test_pred.npz", pred, gt, mask, diag, paths,
               meta={"model": args.model, "dataset": args.dataset, "seed": args.seed,
                     "split": args.split, "keypoint_names": manifest["keypoint_names"],
                     "coord_space": "original", "imgsz": args.imgsz})
    print(json.dumps(out))


if __name__ == "__main__":
    main()
