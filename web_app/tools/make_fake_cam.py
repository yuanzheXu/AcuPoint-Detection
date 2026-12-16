"""生成 Y4M 假摄像头视频，用于在无真机情况下驱动实时页。

用法: python tools/make_fake_cam.py ear|hand|face [frames] [scale] [WxH]
  scale  主体占画面短边的比例（0.86=特写，0.30=手机端正常距离）
  WxH    画布尺寸，默认 640x360；竖屏用 360x640
示例:
  python tools/make_fake_cam.py ear 30 0.30 360x640   -> shots/diag/fake_ear_30_360x640.y4m
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"D:\acupoint_web")
SAMPLE = {"ear": "ear_000009.jpg", "hand": "hand_000005.jpg", "face": "face_000010.jpg"}
N_DEFAULT, FPS = 45, 15


def rgb_to_yuv420(arr: np.ndarray, H: int, W: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = arr.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    u = u.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
    v = v.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3))
    return (np.clip(y, 0, 255).astype(np.uint8),
            np.clip(u, 0, 255).astype(np.uint8),
            np.clip(v, 0, 255).astype(np.uint8))


def build(mod: str, frames: int, scale: float, size: tuple[int, int]) -> Path:
    W, H = size
    src = Image.open(ROOT / "web" / "assets" / "samples" / mod / SAMPLE[mod]).convert("RGB")
    sw, sh = src.size
    s = min(W / sw, H / sh) * scale
    nw, nh = max(2, round(sw * s)), max(2, round(sh * s))
    tag = f"{int(scale * 100)}_{W}x{H}"
    out = ROOT / "shots" / "diag" / f"fake_{mod}_{tag}.y4m"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{mod}: {sw}x{sh} -> {nw}x{nh} on {W}x{H} (scale {scale})")
    with out.open("wb") as fh:
        fh.write(f"YUV4MPEG2 W{W} H{H} F{FPS}:1 Ip A1:1 C420jpeg\n".encode())
        for i in range(frames):
            t = i / max(1, frames - 1)
            dx = int(round(W * 0.045 * np.sin(2 * np.pi * t)))
            dy = int(round(H * 0.028 * np.sin(4 * np.pi * t)))
            canvas = Image.new("RGB", (W, H), (26, 24, 21))
            canvas.paste(src.resize((nw, nh), Image.BILINEAR), ((W - nw) // 2 + dx, (H - nh) // 2 + dy))
            y, u, v = rgb_to_yuv420(np.asarray(canvas), H, W)
            fh.write(b"FRAME\n")
            fh.write(y.tobytes())
            fh.write(u.tobytes())
            fh.write(v.tobytes())
    print(f"wrote {out.name}  {out.stat().st_size / 1e6:.1f} MB  {frames} frames @ {FPS}fps")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    mod = args[0] if args else "ear"
    n = int(args[1]) if len(args) > 1 else N_DEFAULT
    scale = float(args[2]) if len(args) > 2 else 0.86
    size = (640, 360)
    if len(args) > 3:
        w, h = args[3].lower().split("x")
        size = (int(w), int(h))
    build(mod, n, scale, size)

