"""Shared data pipeline, targets, and metrics for acupoint keypoint models."""
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_manifest(name, scheme="grouped"):
    """grouped (default) / official (raw) / strict (cross-session, hand only)."""
    m = json.load(open(ROOT / "datasets" / f"{name}.json"))
    if scheme == "official":
        if "splits_official" not in m:
            raise KeyError(f"{name}: no splits_official; run scripts/build_splits.py")
        m = dict(m)
        m["splits"] = m["splits_official"]
    elif scheme == "strict":
        if "splits_strict" not in m:
            raise KeyError(f"{name}: no splits_strict; run scripts/build_splits.py")
        m = dict(m)
        m["splits"] = m["splits_strict"]
    return m


class AcuDataset(Dataset):
    """Returns image tensor, keypoints (K,2) in input-space, mask (K,), bbox diag."""

    def __init__(self, manifest, split, size=256, train=False):
        self.m = manifest
        self.idx = manifest["splits"][split]
        self.samples = manifest["samples"]
        self.size = size
        self.train = train
        self.num_kpts = manifest["num_keypoints"]
        # NB: augmentation draws from the module-level `random` RNG, which is
        # seeded once by set_seed() and per worker by worker_init_fn in the
        # trainers. An earlier version used random.Random() here, which is
        # seeded from OS entropy and made runs non-reproducible.


    def __len__(self):
        return len(self.idx)

    def _aug(self, img, kps, mask, rng):
        H, W = img.shape[:2]
        ang = rng.uniform(-30, 30) if rng.random() < 0.7 else 0.0
        sc = rng.uniform(0.8, 1.2)
        tx, ty = rng.uniform(-0.06, 0.06) * W, rng.uniform(-0.06, 0.06) * H
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
        M[0, 2] += tx
        M[1, 2] += ty
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        pts = kps @ M[:, :2].T + M[:, 2]
        if rng.random() < 0.5:
            img = img[:, ::-1].copy()
            pts[:, 0] = W - 1 - pts[:, 0]
        # color jitter
        if rng.random() < 0.5:
            img = img.astype(np.float32)
            img *= rng.uniform(0.8, 1.2)
            img += rng.uniform(-15, 15)
            img = np.clip(img, 0, 255).astype(np.uint8)
        return img, pts

    def __getitem__(self, i):
        s = self.samples[self.idx[i]]
        img = np.array(Image.open(s["image"]).convert("RGB"))
        h, w = img.shape[:2]
        kps = np.array([[p[0], p[1]] for p in s["keypoints"]], dtype=np.float32)
        mask = np.array([1.0 if p[2] > 0 else 0.0 for p in s["keypoints"]], dtype=np.float32)
        bx, by, bw, bh = s["bbox"]
        diag = math.hypot(bw, bh)

        if self.train:
            img, kps = self._aug(img, kps.copy(), mask, random)

        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        sx, sy = self.size / w, self.size / h
        kps[:, 0] *= sx
        kps[:, 1] *= sy
        diag *= math.hypot(sx, sy) / math.sqrt(2)  # isotropic-ish scale

        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        img = torch.from_numpy(img.transpose(2, 0, 1)).float()
        kps = torch.from_numpy(kps).float()
        kps[mask == 0] = 0.0
        return img, kps, torch.from_numpy(mask), torch.tensor(diag, dtype=torch.float32)


def make_heatmaps(kps, mask, out_h, out_w, stride, sigma=2.0):
    """kps: (B,K,2) input-space coords. Returns (B,K,out_h,out_w)."""
    B, K, _ = kps.shape
    device = kps.device
    xs = kps[..., 0] / stride
    ys = kps[..., 1] / stride
    yy = torch.arange(out_h, device=device).float()[None, None, :, None]
    xx = torch.arange(out_w, device=device).float()[None, None, None, :]
    d2 = (xx - xs[..., None, None]) ** 2 + (yy - ys[..., None, None]) ** 2
    hm = torch.exp(-d2 / (2 * sigma * sigma))
    return hm * mask[..., None, None]


def _parabolic_offset(center, lo, hi, eps=1e-8):
    """Sub-pixel offset from three log-response samples (exact for a Gaussian).
    center/lo/hi: tensors of identical shape; returns values in [-0.6, 0.6]."""
    l0 = torch.log(center.clamp_min(0) + eps)
    lm = torch.log(lo.clamp_min(0) + eps)
    lp = torch.log(hi.clamp_min(0) + eps)
    den = (lm - 2 * l0 + lp)
    d = 0.5 * (lm - lp) / torch.where(den.abs() < 1e-6, torch.full_like(den, 1e-6), den)
    return d.clamp(-0.6, 0.6)


def heatmap_to_coords(hm, stride, refine=True):
    """Decode heatmaps. refine=True: log-parabola (3-point) sub-pixel refinement,
    which removes the +-stride/2 quantisation floor of plain argmax."""
    B, K, H, W = hm.shape
    flat = hm.clamp_min(0).reshape(B, K, -1)
    idx = flat.argmax(-1)
    x = (idx % W).float()
    y = torch.div(idx, W, rounding_mode="floor").float()
    if not refine:
        return torch.stack([x, y], dim=-1) * stride
    xl = x - 1
    xr = x + 1
    yl = y - 1
    yr = y + 1
    xin = (xl >= 0) & (xr < W)
    yin = (yl >= 0) & (yr < H)
    xl_, xr_ = xl.clamp(0, W - 1).long(), xr.clamp(0, W - 1).long()
    yl_, yr_ = yl.clamp(0, H - 1).long(), yr.clamp(0, H - 1).long()
    x_, y_ = x.long(), y.long()
    l0 = flat.gather(2, (y_ * W + x_)[..., None])[..., 0]
    xm = flat.gather(2, (y_ * W + xl_)[..., None])[..., 0]
    xp = flat.gather(2, (y_ * W + xr_)[..., None])[..., 0]
    ym = flat.gather(2, (yl_ * W + x_)[..., None])[..., 0]
    yp = flat.gather(2, (yr_ * W + x_)[..., None])[..., 0]
    dx = torch.where(xin, _parabolic_offset(l0, xm, xp), torch.zeros_like(x))
    dy = torch.where(yin, _parabolic_offset(l0, ym, yp), torch.zeros_like(y))
    return torch.stack([x + dx, y + dy], dim=-1) * stride


def simcc_targets(kps, mask, bins, size=224, sigma=2.0):
    """1D Gaussian targets for SimCC. Returns (x_t, y_t), each (B,K,bins)."""
    device = kps.device
    t = torch.arange(bins, device=device).float()[None, None, :]
    ratio = bins / float(size)
    def g(coord):
        c = coord * ratio
        return torch.exp(-((t - c[..., None]) ** 2) / (2 * sigma * sigma))
    x = g(kps[..., 0]) * mask[..., None]
    y = g(kps[..., 1]) * mask[..., None]
    return x, y


def _soft_1d(prob, bins):
    """Sub-bin log-parabola refinement along the response axis."""
    idx = prob.argmax(-1)
    im = (idx - 1).clamp(0, bins - 1)
    ip = (idx + 1).clamp(0, bins - 1)
    l0 = prob.gather(2, idx[..., None])[..., 0]
    lm = prob.gather(2, im[..., None])[..., 0]
    lp = prob.gather(2, ip[..., None])[..., 0]
    d = _parabolic_offset(l0, lm, lp)
    ok = (idx > 0) & (idx < bins - 1)
    return idx.float() + torch.where(ok, d, torch.zeros_like(d))


def simcc_to_coords(px, py, bins, size=256, refine=True):
    ratio = bins / float(size)
    if refine:
        x = _soft_1d(px.clamp_min(0), bins) / ratio
        y = _soft_1d(py.clamp_min(0), bins) / ratio
    else:
        x = px.argmax(-1).float() / ratio
        y = py.argmax(-1).float() / ratio
    return torch.stack([x, y], dim=-1)


PCK_ALPHAS = [0.01, 0.02, 0.05, 0.10]


@torch.no_grad()
def evaluate_coords(pred, gt, mask, diag):
    """pred/gt (N,K,2); mask (N,K); diag (N,). Returns a dict of metrics.

    nme (mean / median), pck@0.01/0.02/0.05/0.10, auc_pck (mean PCK over the
    alpha grid [0, 0.1], higher=better), fail10 (fraction of visible keypoints
    with NME>0.1), pck05_per_kp, n.
    """
    err = torch.linalg.norm(pred - gt, dim=-1)          # N,K
    m = mask > 0
    N = pred.shape[0]
    if m.sum() == 0:
        return {"nme": float("nan"), "nme_median": float("nan"), "n": 0}
    nr = err / diag[:, None].expand_as(err)
    e = nr[m]
    out = {"nme": e.mean().item(), "nme_median": e.median().item(), "n": int(m.sum())}
    for a in PCK_ALPHAS:
        out[f"pck{int(round(a*100)):02d}"] = (e <= a).float().mean().item()
    grid = torch.linspace(0.0, 0.10, 51)
    curve = torch.stack([(e <= a).float().mean() for a in grid])
    out["auc_pck"] = torch.trapz(curve, grid).item() / 0.10
    out["fail10"] = (e > 0.10).float().mean().item()
    per_kp = []
    K = pred.shape[1]
    for k in range(K):
        ek = nr[:, k][m[:, k]]
        per_kp.append((ek <= 0.05).float().mean().item() if ek.numel() else float("nan"))
    out["pck05_per_kp"] = per_kp
    return out


def save_preds(path, pred, gt, mask, diag, image_paths, meta=None):
    """Persist test-set predictions so every metric/table is recomputable."""
    np.savez_compressed(
        path,
        pred=pred.cpu().numpy(), gt=gt.cpu().numpy(),
        mask=mask.cpu().numpy(), diag=diag.cpu().numpy(),
        image=np.asarray(image_paths, dtype=str),
        meta=json.dumps(meta or {}),
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
