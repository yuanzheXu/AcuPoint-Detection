"""Ear ViTPose-S, top-down: crop around the ear (GT box in training, YOLO box at inference)."""
from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
from ear_model import ViTPoseS  # noqa: E402
from common import image_paths, load_pair  # noqa: E402

K = 13
SIZE = 224
HEAT = 56
EPOCHS = 200
BATCH = 16
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
VIT_CKPT = r"C:/Users/35143/.cache/huggingface/hub/models--timm--vit_small_patch16_224.augreg_in21k_ft_in1k/snapshots/7e2c55630205e1266030f18370f4c6ed1a514b52/pytorch_model.bin"


def crop_box(bbox, train: bool):
    cx, cy, bw, bh = bbox
    factor = random.uniform(1.08, 1.3) if train else 1.18
    side = max(bw, bh) * factor
    jx = random.uniform(-0.025, 0.025) if train else 0
    jy = random.uniform(-0.025, 0.025) if train else 0
    x0 = cx + jx - side / 2
    y0 = cy + jy - side / 2
    x1, y1 = x0 + side, y0 + side
    # keep inside the image
    if x0 < 0: x1 -= x0; x0 = 0
    if y0 < 0: y1 -= y0; y0 = 0
    if x1 > 1: x0 -= (x1 - 1); x1 = 1
    if y1 > 1: y0 -= (y1 - 1); y1 = 1
    return max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)


class EarCropDS(Dataset):
    def __init__(self, split: str, train: bool):
        self.split = split
        self.train = train
        self.items = image_paths("ear", split)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        im, (bbox, pts) = load_pair("ear", self.split, self.items[i])
        arr = np.array(im)
        h, w = arr.shape[:2]
        x0, y0, x1, y1 = crop_box(bbox, self.train)
        px0, py0, px1, py1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        px1, py1 = max(px0 + 8, px1), max(py0 + 8, py1)
        crop = arr[py0:py1, px0:px1]
        crop = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        gt = pts.copy()
        gt[:, 0] = (gt[:, 0] - x0) / (x1 - x0)
        gt[:, 1] = (gt[:, 1] - y0) / (y1 - y0)
        if self.train:
            ang = random.uniform(-6, 6)
            sc = random.uniform(0.94, 1.06)
            M = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), ang, sc)
            M[0, 2] += random.uniform(-0.03, 0.03) * SIZE
            M[1, 2] += random.uniform(-0.03, 0.03) * SIZE
            crop = cv2.warpAffine(crop, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pxy = gt[:, :2] * SIZE
            pxy = (M[:, :2] @ pxy.T).T + M[:, 2]
            gt[:, :2] = pxy / SIZE
            crop = np.array(ImageEnhance.Brightness(Image.fromarray(crop)).enhance(random.uniform(0.9, 1.08)))
            crop = np.array(ImageEnhance.Contrast(Image.fromarray(crop)).enhance(random.uniform(0.9, 1.08)))
        gt[:, :2] = np.clip(gt[:, :2], 0, 1)
        x = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
        x = (x - MEAN) / STD
        crop_box_t = torch.tensor([x0, y0, x1, y1], dtype=torch.float32)
        return x, torch.from_numpy(gt).float(), crop_box_t, torch.from_numpy(np.array(bbox, dtype=np.float32))


def heatmap_target(gt: torch.Tensor) -> torch.Tensor:
    b = gt.shape[0]
    yy, xx = torch.meshgrid(torch.arange(HEAT), torch.arange(HEAT), indexing="ij")
    yy, xx = yy.float().to(gt.device), xx.float().to(gt.device)
    out = torch.zeros(b, K, HEAT, HEAT, device=gt.device)
    sigma = 1.5
    for k in range(K):
        vx = gt[:, k, 0] * (HEAT - 1)
        vy = gt[:, k, 1] * (HEAT - 1)
        valid = gt[:, k, 2] > 0
        g = torch.exp(-((xx[None] - vx[:, None, None]) ** 2 + (yy[None] - vy[:, None, None]) ** 2) / (2 * sigma ** 2))
        out[:, k] = g * valid[:, None, None]
    return out


def soft_argmax(heat: torch.Tensor, beta: float = 30.0):
    b, c, hh, ww = heat.shape
    p = torch.softmax((heat * beta).flatten(2), dim=2)
    ys, xs = torch.meshgrid(torch.arange(hh, device=heat.device).float(),
                            torch.arange(ww, device=heat.device).float(), indexing="ij")
    x = (p * xs.flatten()).sum(-1) / (ww - 1)
    y = (p * ys.flatten()).sum(-1) / (hh - 1)
    return torch.stack([x, y], dim=-1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    errs, hits, n = [], 0, 0
    for x, gt, crop, bbox in loader:
        x = x.to(device)
        pred = soft_argmax(torch.sigmoid(model(x))).cpu().numpy()
        gt = gt.numpy(); crop = crop.numpy(); bb = bbox.numpy()
        for i in range(gt.shape[0]):
            cw = (crop[i, 2] - crop[i, 0]) * 250.0
            ch = (crop[i, 3] - crop[i, 1]) * 250.0
            diag = math.hypot(bb[i, 2] * 250.0, bb[i, 3] * 250.0)
            for k in range(K):
                if gt[i, k, 2] <= 0:
                    continue
                e = math.hypot((pred[i, k, 0] - gt[i, k, 0]) * cw, (pred[i, k, 1] - gt[i, k, 1]) * ch) / diag
                errs.append(e); hits += e <= 0.05; n += 1
    model.train()
    return (sum(errs) / len(errs) if errs else 9), (hits / n if n else 0), n


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = EarCropDS("train", True)
    val_ds = EarCropDS("val", False)
    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    model = ViTPoseS(num_points=K, pretrained_path=VIT_CKPT).to(device)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 6e-5},
        {"params": model.head.parameters(), "lr": 6e-4},
    ], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    best = 0.0
    out = ROOT / "models" / "ear_vitpose_s.pt"
    print(f"train={len(train_ds)} val={len(val_ds)} device={device}", flush=True)
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tot, cnt = 0.0, 0
        for x, gt, _, _ in train_ld:
            x, gt = x.to(device), gt.to(device)
            heat = model(x)
            tgt = heatmap_target(gt)
            loss = F.mse_loss(torch.sigmoid(heat), tgt)
            pred = soft_argmax(torch.sigmoid(heat))
            valid = (gt[..., 2] > 0).float()
            loss = loss + 0.3 * ((pred - gt[..., :2]).abs().mean(-1) * valid).sum() / valid.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item(); cnt += 1
        sched.step()
        if ep % 10 == 0 or ep == EPOCHS:
            nme, pck, n = evaluate(model, val_ld, device)
            mark = ""
            if pck > best:
                best = pck
                torch.save({"model": model.state_dict(), "epoch": ep, "val_pck": pck, "crop": 1.18}, out)
                mark = " saved"
            print(f"ep {ep:3d} loss {tot/cnt:.4f} val NME {nme:.4f} PCK@.05 {pck:.4f} n={n} ({time.time()-t0:.1f}s){mark}", flush=True)
    print("best val PCK@0.05", best, flush=True)


if __name__ == "__main__":
    main()
