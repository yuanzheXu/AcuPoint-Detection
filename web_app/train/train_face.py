"""Fine-tune torchvision Keypoint R-CNN (Faster R-CNN family) for 12 face points."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn
from torchvision.models.detection.keypoint_rcnn import KeypointRCNNPredictor
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent.parent
from common import image_paths, load_pair  # noqa: E402

K = 12
EPOCHS = 80
BATCH = 2
LR = 0.003
MIN_SIZE = 320


class FaceDataset(Dataset):
    def __init__(self, split: str):
        self.split = split
        self.items = image_paths("face", split)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        im, (bbox, pts) = load_pair("face", self.split, self.items[i])
        w, h = im.size
        cx, cy, bw, bh = bbox
        x1 = max(0.0, (cx - bw / 2) * w)
        y1 = max(0.0, (cy - bh / 2) * h)
        x2 = min(float(w), (cx + bw / 2) * w)
        y2 = min(float(h), (cy + bh / 2) * h)
        kp = np.zeros((K, 3), dtype=np.float32)
        kp[:, 0] = pts[:, 0] * w
        kp[:, 1] = pts[:, 1] * h
        kp[:, 2] = np.where(pts[:, 2] > 0, 2, 0)
        target = {
            "boxes": torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
            "keypoints": torch.tensor(kp[None], dtype=torch.float32),
            "area": torch.tensor([(x2 - x1) * (y2 - y1)], dtype=torch.float32),
            "iscrowd": torch.tensor([0], dtype=torch.int64),
        }
        return TF.to_tensor(im), target


def collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    errs, hits, n = [], 0, 0
    for images, targets in loader:
        out = model([im.to(device) for im in images])
        for o, t in zip(out, targets):
            if len(o["scores"]) == 0:
                continue
            best = int(torch.argmax(o["scores"]).item())
            kp = o["keypoints"][best].cpu().numpy()
            gt = t["keypoints"][0].numpy()
            bx = t["boxes"][0].numpy()
            diag = math.hypot(bx[2] - bx[0], bx[3] - bx[1])
            for k in range(K):
                if gt[k, 2] <= 0:
                    continue
                e = math.hypot(kp[k, 0] - gt[k, 0], kp[k, 1] - gt[k, 1]) / diag
                errs.append(e)
                hits += e <= 0.05
                n += 1
    model.train()
    return (sum(errs) / len(errs) if errs else 9), (hits / n if n else 0), n


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = FaceDataset("train")
    val_ds = FaceDataset("val")
    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0, collate_fn=collate)
    val_ld = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate)
    model = keypointrcnn_resnet50_fpn(
        weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1,
        min_size=MIN_SIZE, max_size=MIN_SIZE,
        box_score_thresh=0.05, box_nms_thresh=0.5, box_detections_per_img=20,
    )
    model.roi_heads.keypoint_predictor = KeypointRCNNPredictor(512, K)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=LR, momentum=0.9, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.01)
    best = 0.0
    out = ROOT / "models" / "face_keypointrcnn.pt"
    print(f"train={len(train_ds)} val={len(val_ds)} device={device}", flush=True)
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tot, cnt = 0.0, 0
        for images, targets in train_ld:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            losses = model(images, targets)
            loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            tot += loss.item(); cnt += 1
        sched.step()
        if ep % 5 == 0 or ep == EPOCHS:
            nme, pck, n = evaluate(model, val_ld, device)
            mark = ""
            if pck > best:
                best = pck
                torch.save(model.state_dict(), out)
                mark = " saved"
            print(f"ep {ep:3d} loss {tot/cnt:.3f} val NME {nme:.4f} PCK@.05 {pck:.4f} n={n} ({time.time()-t0:.1f}s){mark}", flush=True)
        elif ep % 10 == 0:
            print(f"ep {ep:3d} loss {tot/cnt:.3f}", flush=True)
    print("best val PCK@0.05", best)


if __name__ == "__main__":
    main()
