"""Keypoint model zoo: classic (Hourglass/CPM/SimpleBaseline/HRNet/SAN/Dlib-style),
modern (ConvNeXt/Swin/ViT/ViTPose/RTMPose/PIPNet/SimCC).

Every model exposes .forward(x) -> output consumed by train.py based on model.kind:
  kind = "heatmap"    -> (B,K,H',W')    (decode with argmax * stride)
  kind = "simcc"      -> (B,K,BINS),(B,K,BINS)
  kind = "regression" -> (B,K,2) coords in input space
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    HAS_TIMM = True
except Exception:  # pragma: no cover
    HAS_TIMM = False


def _timm(name, pretrained=True, **kw):
    if not HAS_TIMM:
        raise RuntimeError("timm not installed")
    try:
        return timm.create_model(name, pretrained=pretrained, **kw)
    except Exception as e:
        print(f"[warn] pretrained {name} unavailable ({e}); random init", flush=True)
        return timm.create_model(name, pretrained=False, **kw)


class DeconvHead(nn.Module):
    """SimpleBaseline-style 3 x deconv head."""

    def __init__(self, in_ch, num_kpts, upsample=3):
        super().__init__()
        layers = []
        ch = in_ch
        for _ in range(upsample):
            layers += [nn.ConvTranspose2d(ch, 256, 4, 2, 1, bias=False),
                       nn.BatchNorm2d(256), nn.ReLU(inplace=True)]
            ch = 256
        layers += [nn.Conv2d(256, num_kpts, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SimpleBaseline(nn.Module):
    kind = "heatmap"
    stride = 4

    def __init__(self, num_kpts, backbone="resnet50", style_aug=False):
        super().__init__()
        self.backbone = _timm(backbone, features_only=True)
        ch = self.backbone.feature_info.channels()[-1]
        self.head = DeconvHead(ch, num_kpts, upsample=3)
        self.style_aug = style_aug

    def forward(self, x):
        if self.style_aug and self.training:
            # SAN-style: random per-channel style jitter + input noise
            b = x.shape[0]
            scale = torch.rand(b, 1, 1, 1, device=x.device) * 0.4 + 0.8
            shift = (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4
            x = x * scale + shift + torch.randn_like(x) * 0.02
        f = self.backbone(x)[-1]
        return self.head(f)


class TimmHeatmap(nn.Module):
    """Backbone (convnext/swin/vit) + deconv heatmap head at stride 4."""
    kind = "heatmap"

    def __init__(self, num_kpts, backbone, pretrained=True, stride=32):
        super().__init__()
        self.backbone = _timm(backbone, pretrained=pretrained, features_only=True)
        self.ch = self.backbone.feature_info.channels()[-1]
        n_up = int(math.log2(stride // 4))
        self.head = DeconvHead(self.ch, num_kpts, upsample=n_up)
        self.stride = 4

    def forward(self, x):
        f = self.backbone(x)[-1]
        if f.shape[1] != self.ch and f.shape[-1] == self.ch:  # NHWC (swin)
            f = f.permute(0, 3, 1, 2).contiguous()
        return self.head(f)


class ViTPoseS(nn.Module):
    """ViT-S/16 + deconv head (ViTPose-style)."""
    kind = "heatmap"
    stride = 4

    def __init__(self, num_kpts, size=224, patch=16):
        super().__init__()
        self.vit = _timm("vit_small_patch16_224", num_classes=0, img_size=size,
                         dynamic_img_size=True)
        ch = self.vit.num_features
        grid = size // patch
        self.grid = grid
        self.head = nn.Sequential(
            nn.Conv2d(ch, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, num_kpts, 1),
        )

    def forward(self, x):
        f = self.vit.forward_features(x)          # (B, 1+grid^2, C) or (B,grid^2,C)
        if f.dim() == 3:
            f = f[:, -self.grid * self.grid:]
            B, N, C = f.shape
            f = f.transpose(1, 2).reshape(B, C, self.grid, self.grid)
        return self.head(f)


# --------------------------- from-scratch classics ---------------------------
class Hourglass(nn.Module):
    kind = "heatmap"
    stride = 4

    def __init__(self, num_kpts, stacks=2, ch=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, ch, 7, 2, 3), nn.BatchNorm2d(ch), nn.ReLU(True),
                                  nn.MaxPool2d(2, 2))  # 1/4
        self.stacks = stacks
        self._hg = lambda: nn.ModuleDict({
            "down": nn.ModuleList([self._block(ch, ch) for _ in range(4)]),
            "up": nn.ModuleList([self._block(ch, ch) for _ in range(4)]),
            "pool": nn.ModuleList([nn.MaxPool2d(2, 2) for _ in range(4)]),
            "mid": self._block(ch, ch),
        })
        self.hgs = nn.ModuleList([self._hg() for _ in range(stacks)])
        self.outs = nn.ModuleList([nn.Conv2d(ch, num_kpts, 1) for _ in range(stacks)])
        self.remap = nn.ModuleList([nn.Conv2d(num_kpts, ch, 1) for _ in range(stacks - 1)])
        self.last = nn.Conv2d(ch, num_kpts, 1)

    @staticmethod
    def _block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(True),
                             nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(True))

    def _hg_forward(self, hg, x):
        downs = []
        for k in range(4):
            downs.append(hg["down"][k](x))
            x = hg["pool"][k](downs[-1])
        x = hg["mid"](x)
        for k in reversed(range(4)):
            x = F.interpolate(x, size=downs[k].shape[-2:], mode="nearest") + downs[k]
            x = hg["up"][k](x)
        return x

    def forward(self, x):
        x = self.stem(x)
        out = None
        for s in range(self.stacks):
            if s > 0:
                x = x + self.remap[s - 1](out)
            x = self._hg_forward(self.hgs[s], x)
            out = self.outs[s](x)
        return self.last(x)


class CPM(nn.Module):
    kind = "heatmap"
    stride = 4

    def __init__(self, num_kpts, stages=3, ch=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 2, 1), nn.ReLU(True),
                                  nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(True))
        self.stages = nn.ModuleList()
        self.outs = nn.ModuleList()
        for s in range(stages):
            inc = 64 if s == 0 else ch + num_kpts
            self.stages.append(nn.Sequential(
                nn.Conv2d(inc, ch, 3, 1, 1), nn.ReLU(True),
                nn.Conv2d(ch, ch, 3, 1, 1), nn.ReLU(True)))
            self.outs.append(nn.Conv2d(ch, num_kpts, 1))

    def forward(self, x):
        feat = self.stem(x)
        out = None
        for s in range(len(self.stages)):
            inp = feat if s == 0 else torch.cat([feat, out], 1)
            feat = self.stages[s](inp)
            out = self.outs[s](feat)
        return out


class _BasicBlock(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(o)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.skip = (nn.Identity() if (i == o and stride == 1) else
                     nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o)))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        return F.relu(y + self.skip(x), inplace=True)


def _make_hr_layer(i, o, n):
    return nn.Sequential(_BasicBlock(i, o), *[_BasicBlock(o, o) for _ in range(n - 1)])


class _HRStage(nn.Module):
    def __init__(self, in_chs, branches, blocks):
        super().__init__()
        self.branches = nn.ModuleList([_make_hr_layer(c, c, b) for c, b in zip(in_chs, blocks)])
        self.fuse = nn.ModuleList()
        for i in range(len(branches)):
            row = nn.ModuleList()
            for j in range(len(branches)):
                if i == j:
                    row.append(nn.Identity())
                else:
                    row.append(nn.Sequential(nn.Conv2d(in_chs[j], branches[i], 1, bias=False),
                                             nn.BatchNorm2d(branches[i])))
            self.fuse.append(row)

    def forward(self, ys):
        ys = [m(y) for m, y in zip(self.branches, ys)]
        outs = []
        for i in range(len(ys)):
            acc = None
            for j in range(len(ys)):
                if i == j:
                    t = ys[j]
                elif j < i:
                    t = F.max_pool2d(self.fuse[i][j](ys[j]), 2 ** (i - j))
                else:
                    t = F.interpolate(self.fuse[i][j](ys[j]), size=ys[i].shape[-2:], mode="nearest")
                acc = t if acc is None else acc + t
            outs.append(F.relu(acc, inplace=True))
        return outs


class HRNetW32(nn.Module):
    kind = "heatmap"
    stride = 4

    def __init__(self, num_kpts, w=(32, 64, 128, 256), blocks=(4, 4, 4, 4)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True))
        self.layer1 = _make_hr_layer(64, w[0], 4)
        self.tr1 = nn.ModuleList([nn.Identity(),
                                  nn.Sequential(nn.Conv2d(w[0], w[1], 3, 2, 1, bias=False),
                                                nn.BatchNorm2d(w[1]), nn.ReLU(True))])
        self.stage2 = _HRStage([w[0], w[1]], [w[0], w[1]], blocks[:2])
        self.tr2 = nn.ModuleList([nn.Identity(),
                                  nn.Identity(),
                                  nn.Sequential(nn.Conv2d(w[1], w[2], 3, 2, 1, bias=False),
                                                nn.BatchNorm2d(w[2]), nn.ReLU(True))])
        self.stage3 = _HRStage([w[0], w[1], w[2]], [w[0], w[1], w[2]], blocks[:3])
        self.tr3 = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity(),
                                  nn.Sequential(nn.Conv2d(w[2], w[3], 3, 2, 1, bias=False),
                                                nn.BatchNorm2d(w[3]), nn.ReLU(True))])
        self.stage4 = _HRStage([w[0], w[1], w[2], w[3]], [w[0], w[1], w[2], w[3]], blocks)
        self.head = nn.Sequential(
            nn.Conv2d(sum(w), 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, num_kpts, 1))

    def forward(self, x):
        x = self.layer1(self.stem(x))
        ys = [x, self.tr1[1](x)]
        ys = self.stage2(ys)
        ys = [self.tr2[0](ys[0]), self.tr2[1](ys[1]), self.tr2[2](ys[1])]
        ys = self.stage3(ys)
        ys = [self.tr3[0](ys[0]), self.tr3[1](ys[1]),
              self.tr3[2](ys[2]), self.tr3[3](ys[2])]
        ys = self.stage4(ys)
        out = torch.cat([F.interpolate(y, size=ys[0].shape[-2:], mode="bilinear",
                                       align_corners=False) for y in ys], dim=1)
        return self.head(out)


# ------------------------------ SimCC models ------------------------------
class SimCCHead(nn.Module):
    def __init__(self, in_ch, num_kpts, bins=256, pool=4):
        super().__init__()
        self.pool = pool
        self.conv = nn.Sequential(nn.Conv2d(in_ch, 256, 1), nn.BatchNorm2d(256), nn.ReLU(True))
        self.fc = nn.Linear(256 * pool * pool, num_kpts * 2 * bins)
        self.num_kpts, self.bins = num_kpts, bins

    def forward(self, f):
        f = self.conv(f)
        f = F.adaptive_avg_pool2d(f, self.pool).flatten(1)
        o = self.fc(f).reshape(-1, self.num_kpts, 2, self.bins)
        return o[:, :, 0], o[:, :, 1]


class SimCCRes50(nn.Module):
    kind = "simcc"
    bins = 256

    def __init__(self, num_kpts, backbone="resnet50"):
        super().__init__()
        self.backbone = _timm(backbone, features_only=True)
        ch = self.backbone.feature_info.channels()[-1]
        self.head = SimCCHead(ch, num_kpts, bins=self.bins)

    def forward(self, x):
        return self.head(self.backbone(x)[-1])


class CSPNeXtS(nn.Module):
    """Compact CSPNeXt-S style backbone (stride 32)."""

    def __init__(self, widths=(32, 64, 128, 256), blocks=(2, 2, 4, 2)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, 2, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.SiLU(),
            nn.Conv2d(widths[0], widths[0], 3, 2, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.SiLU())
        layers = []
        cin = widths[0]
        for i, (w, b) in enumerate(zip(widths, blocks)):
            for j in range(b):
                s = 2 if (j == 0 and i > 0) else 1
                layers.append(self._csp_block(cin, w, s))
                cin = w
        self.body = nn.Sequential(*layers)
        self.out_ch = cin

    @staticmethod
    def _csp_block(i, o, s):
        return nn.Sequential(
            nn.Conv2d(i, o, 3, s, 1, groups=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(),
            nn.Conv2d(o, o, 3, 1, 1, groups=o, bias=False), nn.BatchNorm2d(o), nn.SiLU(),
            nn.Conv2d(o, o, 1, 1, 0, bias=False), nn.BatchNorm2d(o), nn.SiLU())

    def forward(self, x):
        return self.body(self.stem(x))


class RTMPoseS(nn.Module):
    kind = "simcc"
    bins = 256

    def __init__(self, num_kpts):
        super().__init__()
        self.backbone = CSPNeXtS()
        self.head = SimCCHead(self.backbone.out_ch, num_kpts, bins=self.bins, pool=2)

    def forward(self, x):
        return self.head(self.backbone(x))


# ------------------------------ PIPNet-style ------------------------------
class PIPNetRes18(nn.Module):
    """PIPNet-style: resnet18 features + soft-argmax coordinate prediction."""
    kind = "regression"
    stride = 4

    def __init__(self, num_kpts, temperature=0.1):
        super().__init__()
        self.backbone = _timm("resnet18", features_only=True)
        ch = self.backbone.feature_info.channels()[-1]
        self.head = nn.Sequential(
            nn.ConvTranspose2d(ch, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, num_kpts, 1))
        self.T = temperature

    def forward(self, x):
        hm = self.head(self.backbone(x)[-1])       # (B,K,64,64)
        B, K, H, W = hm.shape
        p = F.softmax(hm.reshape(B, K, -1) / self.T, dim=-1).reshape(B, K, H, W)
        xs = torch.arange(W, device=hm.device).float()[None, None, :]
        ys = torch.arange(H, device=hm.device).float()[None, None, :]
        x = (p.sum(-2) * xs).sum(-1) * self.stride
        y = (p.sum(-1) * ys).sum(-1) * self.stride
        return torch.stack([x, y], -1)


# ------------------------------ classical ------------------------------
class ClassicalHOG(nn.Module):
    """Classical baseline: linear regression on downsampled grayscale pixels
    (stands in for dlib/HOG-ridge, which does not compile here).
    Outputs normalised [0,1] coordinates scaled to the input size: predicting in
    pixel units directly makes the linear layer converge extremely slowly."""
    kind = "regression"

    def __init__(self, num_kpts, size=224, feat=32):
        super().__init__()
        self.feat = feat
        self.size = size
        self.fc = nn.Linear(feat * feat, num_kpts * 2)
        nn.init.zeros_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0.5)

    def forward(self, x):
        g = x.mean(1, keepdim=True)
        g = F.adaptive_avg_pool2d(g, self.feat).flatten(1)
        return self.fc(g).reshape(-1, self.fc.out_features // 2, 2) * self.size


REGISTRY = {
    "hourglass": lambda k: Hourglass(k),
    "cpm": lambda k: CPM(k),
    "simple_baseline": lambda k: SimpleBaseline(k, "resnet50"),
    "san": lambda k: SimpleBaseline(k, "resnet50", style_aug=True),
    "hrnet_w32": lambda k: HRNetW32(k),
    "convnextv2_t": lambda k: TimmHeatmap(k, "convnextv2_tiny"),
    "swin_t": lambda k: TimmHeatmap(k, "swin_tiny_patch4_window7_224"),
    "vitpose_s": lambda k: ViTPoseS(k),
    "simcc_res50": lambda k: SimCCRes50(k),
    "rtmpose_s": lambda k: RTMPoseS(k),
    "pipnet_r18": lambda k: PIPNetRes18(k),
    "classical_hog": lambda k: ClassicalHOG(k),
}

KEYPOINT_MODELS = list(REGISTRY)
DETECTION_MODELS = ["faster_rcnn", "yolov5u"]
YOLO_POSE_MODELS = ["yolov8_pose", "yolo11_pose"]


def build(name, num_kpts):
    return REGISTRY[name](num_kpts)
