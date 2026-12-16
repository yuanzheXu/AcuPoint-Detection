"""Simplified ViTPose-S: ViT-S/16 backbone + 4x deconv heatmap head."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn


class ViTPoseS(nn.Module):
    def __init__(self, num_points: int = 13, pretrained: bool = False, pretrained_path: str | None = None):
        super().__init__()
        self.backbone = timm.create_model("vit_small_patch16_224", pretrained=pretrained, num_classes=0)
        if pretrained_path:
            sd = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(sd, strict=False)
        self.head = nn.Sequential(
            nn.ConvTranspose2d(384, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.ConvTranspose2d(256, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, num_points, 1),
        )
        nn.init.normal_(self.head[-1].weight, std=0.001)
        nn.init.constant_(self.head[-1].bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone.forward_features(x)
        if f.dim() == 3:
            f = f[:, 1:]
        b, n, c = f.shape
        h = int(n ** 0.5)
        f = f.transpose(1, 2).reshape(b, c, h, h)
        return self.head(f)
