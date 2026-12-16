"""测量各模型的有效取景范围：主体占画面比例 vs 出点情况。

把样张按 scale 贴进 1280x720 画布（模拟手机取景），再缩到 capture 长边送 /api/predict。
答案用于确定实时链路需要多高的输入分辨率 / 是否需要先裁 ROI。
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(r"D:\acupoint_web")
SAMPLES = ROOT / "web" / "assets" / "samples"
BASE = "http://127.0.0.1:8000"
SCALES = [0.95, 0.80, 0.65, 0.50, 0.40, 0.30, 0.22]
CAPTURES = [512, 1024]
N_SAMPLES = 5


def post(modality: str, data: bytes) -> dict:
    boundary = "----env"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"f.jpg\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode()
    body = head + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{BASE}/api/predict?modality={modality}", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def jpg(img: Image.Image, q: int = 62) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=q)
    return buf.getvalue()


def frame(img: Image.Image, scale: float, cw: int = 1280, ch: int = 720) -> Image.Image:
    canvas = Image.new("RGB", (cw, ch), (24, 22, 20))
    w, h = img.size
    s = min(cw / w, ch / h) * scale
    nw, nh = max(2, round(w * s)), max(2, round(h * s))
    canvas.paste(img.convert("RGB").resize((nw, nh), Image.BILINEAR), ((cw - nw) // 2, (ch - nh) // 2))
    return canvas


def capture(img: Image.Image, long_side: int) -> bytes:
    w, h = img.size
    s = min(1.0, long_side / max(w, h))
    return jpg(img.resize((max(2, round(w * s)), max(2, round(h * s))), Image.BILINEAR))


def main() -> None:
    files = {m: sorted((SAMPLES / m).glob("*.jpg"))[:N_SAMPLES] for m in ("hand", "face", "ear")}
    for modality, fs in files.items():
        imgs = [Image.open(f).convert("RGB") for f in fs]
        print(f"\n=== {modality} ===")
        print(f"{'scale':>6} {'cap':>5} | {'出点率':>7} {'平均点数':>8} {'平均score':>9} {'平均conf':>8}")
        for cap in CAPTURES:
            for scale in SCALES:
                hits = 0
                ns, scores, confs = [], [], []
                for img in imgs:
                    out = post(modality, capture(frame(img, scale), cap))
                    pts = out.get("points") or []
                    ns.append(len(pts))
                    if pts:
                        hits += 1
                    sc = out.get("score")
                    if sc is not None:
                        scores.append(sc)
                    c = [p["conf"] for p in pts if p.get("conf") is not None]
                    if c:
                        confs.append(sum(c) / len(c))
                print(f"{scale:>6.2f} {cap:>5} | {hits/len(imgs):>6.0%} {sum(ns)/len(ns):>8.1f} "
                      f"{(sum(scores)/len(scores) if scores else 0):>9.2f} "
                      f"{(sum(confs)/len(confs) if confs else 0):>8.2f}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
