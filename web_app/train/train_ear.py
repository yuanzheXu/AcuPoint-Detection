"""Train a simplified ViTPose-S (ViT-S/16 + 4x deconv) for the 13 ear points."""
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

VIT_CKPT = r"C:/Users/35143/.cache/huggingface/hub/models--timm--vit_small_patch16_224.augreg_in21k_ft_in1k/snapshots/7e2c55630205e1266030f18370f4c6ed1a514b52/pytorch_model.bin"

K = 13
SIZE = 224
HEAT = 56
EPOCHS = 300
BATCH = 16
LR = 2e-4
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class EarDataset(Dataset):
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
        if self.train:
            ang = random.uniform(-7, 7)
            sc = random.uniform(0.94, 1.06)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
            M[0, 2] += random.uniform(-0.035, 0.035) * w
            M[1, 2] += random.uniform(-0.035, 0.035) * h
            arr = cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            px = pts[:, :2] * np.array([w, h])
            px = (M[:, :2] @ px.T).T + M[:, 2]
            pts = np.concatenate([px / np.array([w, h]), pts[:, 2:3]], axis=1)
            im = ImageEnhance.Brightness(Image.fromarray(arr)).enhance(random.uniform(0.9, 1.08))
            im = ImageEnhance.Contrast(im).enhance(random.uniform(0.9, 1.08))
            arr = np.array(im)
        arr = cv2.resize(arr, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        x = (x - MEAN) / STD
        pts = np.clip(pts, 0, 1)
        return x, torch.from_numpy(pts).float(), torch.from_numpy(np.array(bbox, dtype=np.float32))


def heatmap_target(gt: torch.Tensor) -> torch.Tensor:
    b = gt.shape[0]
    yy, xx = torch.meshgrid(torch.arange(HEAT), torch.arange(HEAT), indexing="ij")
    yy = yy.float().to(gt.device)
    xx = xx.float().to(gt.device)
    out = torch.zeros(b, K, HEAT, HEAT, device=gt.device)
    sigma = 1.8
    for k in range(K):
        vx = gt[:, k, 0] * (HEAT - 1)
        vy = gt[:, k, 1] * (HEAT - 1)
        valid = gt[:, k, 2] > 0
        g = torch.exp(-((xx[None] - vx[:, None, None]) ** 2 + (yy[None] - vy[:, None, None]) ** 2) / (2 * sigma ** 2))
        out[:, k] = g * valid[:, None, None]
    return out


def soft_argmax(heat: torch.Tensor, beta: float = 20.0):
    b, c, hh, ww = heat.shape
    p = torch.softmax((heat * beta).flatten(2), dim=2)
    ys_grid, xs_grid = torch.meshgrid(
        torch.arange(hh, device=heat.device).float(),
        torch.arange(ww, device=heat.device).float(), indexing="ij")
    x = (p * xs_grid.flatten()).sum(-1) / (ww - 1)
    y = (p * ys_grid.flatten()).sum(-1) / (hh - 1)
    return torch.stack([x, y], dim=-1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    errs, hits, n = [], 0, 0
    for x, gt, bbox in loader:
        x = x.to(device)
        heat = model(x)
        pred = soft_argmax(torch.sigmoid(heat))
        gt = gt.cpu().numpy()
        pr = pred.cpu().numpy()
        bb = bbox.numpy()
        for i in range(gt.shape[0]):
            wpx, hpx = 250.0, 250.0
            diag = math.hypot(bb[i, 2] * wpx, bb[i, 3] * hpx)
            for k in range(K):
                if gt[i, k, 2] <= 0:
                    continue
                e = math.hypot((pr[i, k, 0] - gt[i, k, 0]) * wpx, (pr[i, k, 1] - gt[i, k, 1]) * hpx) / diag
                errs.append(e)
                hits += e <= 0.05
                n += 1
    model.train()
    return (sum(errs) / len(errs) if errs else 9), (hits / n if n else 0), n


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = EarDataset("train", True)
    val_ds = EarDataset("val", False)
    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True, pin_memory=False)
    val_ld = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    model = ViTPoseS(num_points=K, pretrained_path=VIT_CKPT).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.02)
    best = 0.0
    out = ROOT / "models" / "ear_vitpose_s.pt"
    out.parent.mkdir(exist_ok=True)
    print(f"train={len(train_ds)} val={len(val_ds)} device={device}", flush=True)
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tot, cnt = 0.0, 0
        for x, gt, _ in train_ld:
            x, gt = x.to(device), gt.to(device)
            heat = model(x)
            tgt = heatmap_target(gt)
            loss = F.mse_loss(torch.sigmoid(heat), tgt)
            pred = soft_argmax(torch.sigmoid(heat))
            valid = (gt[..., 2] > 0).float()
            loss = loss + 0.08 * ((pred - gt[..., :2]).abs().mean(-1) * valid).sum() / valid.sum().clamp(min=1)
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
                torch.save({"model": model.state_dict(), "epoch": ep, "val_pck": pck}, out)
                mark = " saved"
            print(f"ep {ep:3d} loss {tot/cnt:.4f} val NME {nme:.4f} PCK@.05 {pck:.4f} n={n} ({time.time()-t0:.1f}s){mark}", flush=True)
        elif ep % 50 == 0:
            print(f"ep {ep:3d} loss {tot/cnt:.4f}", flush=True)
    print("best val PCK@0.05", best)


if __name__ == "__main__":
    main()
