"""诊断：上传路径 vs 实时路径的点位一致性；耳部为何不出点。

三种输入都走真实服务（8000 端口）：
  upload   原图 POST /api/predict             — 与「上传照片」一致
  live512  长边 512 + JPEG q62 走 WebSocket   — 与实时页 captureLiveFrame 一致
  phone720 贴进 1280x720 画布再缩到 512 长边  — 模拟手机摄像头取景（主体变小、比例变宽）

输出：终端表格 + shots/diag/*.jpg 叠加图（红=upload，蓝=phone720）。
"""
from __future__ import annotations

import asyncio
import io
import json
import sys
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE = "http://127.0.0.1:8000"
ROOT = Path(r"D:\acupoint_web")
SAMPLES = ROOT / "web" / "assets" / "samples"
OUT = ROOT / "shots" / "diag"
MODALITIES = ("hand", "face", "ear")
FONT = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 13) if Path(r"C:\Windows\Fonts\msyh.ttc").exists() else None


def post_predict(modality: str, data: bytes, filename: str = "frame.jpg") -> dict:
    boundary = "----acudiag"
    head = (f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n").encode()
    body = head + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{BASE}/api/predict?modality={modality}", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def jpeg(img: Image.Image, q: int = 62) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=q)
    return buf.getvalue()


def shrink(img: Image.Image, long_side: int, q: int = 62) -> bytes:
    w, h = img.size
    s = min(1.0, long_side / max(w, h))
    return jpeg(img.resize((max(2, round(w * s)), max(2, round(h * s))), Image.BILINEAR), q)


def phone_frame(img: Image.Image, cw: int = 1280, ch: int = 720) -> Image.Image:
    """把样张按 contain 贴到 16:9 画布，模拟手机对着耳朵/手拍、主体只占画面一部分。"""
    canvas = Image.new("RGB", (cw, ch), (18, 18, 16))
    w, h = img.size
    s = min(cw / w, ch / h) * 0.92
    nw, nh = max(2, round(w * s)), max(2, round(h * s))
    canvas.paste(img.convert("RGB").resize((nw, nh), Image.BILINEAR), ((cw - nw) // 2, (ch - nh) // 2))
    return canvas


async def ws_batch(modality: str, frames: dict[str, bytes]) -> dict[str, dict]:
    import websockets

    out: dict[str, dict] = {}
    async with websockets.connect(f"ws://127.0.0.1:8000/ws/predict?modality={modality}",
                                  max_size=None, open_timeout=30) as ws:
        for name, blob in frames.items():
            await ws.send(blob)
            out[name] = json.loads(await asyncio.wait_for(ws.recv(), timeout=180))
    return out


def pct(v):
    return "—" if v is None else f"{v:.2f}"


def summarize(reply: dict, modality: str) -> dict:
    if reply.get("results"):
        r = reply["results"].get(modality) or {}
        score = r.get("score")
        pts = r.get("points") or []
    else:
        score = reply.get("score")
        pts = reply.get("points") or []
    confs = [p.get("conf") for p in pts if p.get("conf") is not None]
    return {"n": len(pts), "score": score, "mean_conf": (sum(confs) / len(confs)) if confs else None,
            "points": pts, "error": reply.get("error") or (reply.get("results", {}).get(modality, {}) or {}).get("error")}


def delta(a: dict, b: dict) -> float | None:
    pa = {p["code"]: p for p in a.get("points") or []}
    pb = {p["code"]: p for p in b.get("points") or []}
    both = set(pa) & set(pb)
    if not both:
        return None
    return sum(((pa[c]["x"] - pb[c]["x"]) ** 2 + (pa[c]["y"] - pb[c]["y"]) ** 2) ** 0.5 for c in both) / len(both)


def overlay(img: Image.Image, red: list[dict], blue: list[dict], title: str, path: Path) -> None:
    canvas = img.convert("RGB").copy()
    d = ImageDraw.Draw(canvas)
    w, h = canvas.size
    r = max(4, round(min(w, h) * 0.012))
    for pts, color, tag in ((red, (200, 40, 30), "A"), (blue, (40, 110, 210), "B")):
        for p in pts:
            x, y = p["x"] * w, p["y"] * h
            d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=max(2, r // 2))
            d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=color)
            if FONT:
                d.text((x + r + 2, y - r - 2), f"{p['code']}", fill=color, font=FONT)
    if FONT:
        d.rectangle([0, 0, w, 22], fill=(0, 0, 0))
        d.text((6, 3), title, fill=(255, 255, 255), font=FONT)
    canvas.save(path, quality=88)


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = {m: sorted((SAMPLES / m).glob("*.jpg")) for m in MODALITIES}
    report: dict[str, list[dict]] = {}

    for modality in MODALITIES:
        rows = []
        for f in files[modality]:
            img = Image.open(f).convert("RGB")
            up = summarize(post_predict(modality, jpeg(img, 92), f.name), modality)
            live_reply = (await ws_batch(modality, {"live512": shrink(img, 512), "phone720": shrink(phone_frame(img), 512)}))
            live = summarize(live_reply["live512"], modality)
            phone = summarize(live_reply["phone720"], modality)
            row = {"file": f.name, "up": up, "live": live, "phone": phone,
                   "d_live": delta(up, live), "d_phone": delta(up, phone)}
            rows.append(row)
            print(f"{modality:5s} {f.name:18s} "
                  f"上传 n={up['n']} conf={pct(up['mean_conf'])} score={pct(up['score'])} | "
                  f"实时 n={live['n']} conf={pct(live['mean_conf'])} score={pct(live['score'])} | "
                  f"手机 n={phone['n']} score={pct(phone['score'])} | "
                  f"偏移 live={pct(row['d_live'])} phone={pct(row['d_phone'])}"
                  + (f"  ERR={up['error'] or live['error']}" if (up['error'] or live['error']) else ""))
            if f is files[modality][0]:
                overlay(img, up["points"], phone["points"], f"{f.name}  A=上传原图  B=手机取景帧", OUT / f"{modality}_overlay.jpg")
                if phone["points"]:
                    phone_img = phone_frame(img).resize((512, round(512 * phone_frame(img).height / phone_frame(img).width)), Image.BILINEAR)
                    overlay(phone_img, [], phone["points"], f"{f.name} 手机取景帧 · 实时路径", OUT / f"{modality}_phone.jpg")
        report[modality] = rows

    print("\n=== 汇总 ===")
    for modality in MODALITIES:
        rows = report[modality]
        for key, label in (("up", "上传原图"), ("live", "实时512"), ("phone", "手机取景")):
            ns = [r[key]["n"] for r in rows]
            scores = [r[key]["score"] for r in rows if r[key]["score"] is not None]
            empty = sum(1 for n in ns if n == 0)
            print(f"{modality:5s} {label:6s} 出点图 {len(ns) - empty}/{len(ns)}  "
                  f"平均点数 {sum(ns)/len(ns):.1f}  平均score {pct(sum(scores)/len(scores) if scores else None)}")
        for key, label in (("d_live", "实时512"), ("d_phone", "手机取景")):
            ds = [r[key] for r in rows if r[key] is not None]
            if ds:
                print(f"      与上传路径平均偏移 {label}: {sum(ds)/len(ds):.3f}  最大 {max(ds):.3f}")
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        pass
    asyncio.run(main())
