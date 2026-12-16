"""浏览器端端到端检查：真实页面 + 真实渲染，验证「上传照片」与「实时摄像头」两条链路的标记。

用法:
  python tools/e2e_browser.py upload
  python tools/e2e_browser.py live <ear|hand|face> [all|hand|face|ear]
"""
from __future__ import annotations

import base64
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
ROOT = Path(r"D:\acupoint_web")
OUT = ROOT / "shots" / "diag"
BASE = "http://127.0.0.1:8000"


class CDP:
    def __init__(self, ws_url: str):
        self.ws = connect(ws_url, max_size=None, open_timeout=20)
        self.n = 0

    def call(self, method: str, **params):
        self.n += 1
        mid = self.n
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv(timeout=90))
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def eval(self, expr: str, object_id: bool = False):
        r = self.call("Runtime.evaluate", expression=expr, returnByValue=not object_id,
                      awaitPromise=True, userGesture=True)
        if "exceptionDetails" in r:
            raise RuntimeError(str(r["exceptionDetails"].get("exception", {}).get("description"))[:400])
        return r["result"].get("objectId") if object_id else r["result"].get("value")

    def shot(self, path: Path, clip: dict | None = None) -> None:
        params = {"format": "png", "captureBeyondViewport": False}
        if clip:
            params["clip"] = {**clip, "scale": 1}
        data = self.call("Page.captureScreenshot", **params)["data"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(data))
        print(f"  shot -> {path.name} ({path.stat().st_size // 1024} KB)")

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(url: str, fake_cam: Path | None = None, size: str = "1280,900") -> tuple[subprocess.Popen, CDP]:
    profile = Path(tempfile.mkdtemp(prefix="acuedge-"))
    port = free_port()
    args = [EDGE, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
            "--hide-scrollbars", f"--user-data-dir={profile}", f"--window-size={size}",
            f"--remote-debugging-port={port}"]
    if fake_cam:
        args += ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                 "--autoplay-policy=no-user-gesture-required", f"--use-file-for-fake-video-capture={fake_cam}"]
    args.append(url)
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ws_url = None
    for _ in range(75):
        time.sleep(0.4)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                targets = json.loads(r.read())
        except Exception:
            continue
        for t in targets:
            if t.get("type") == "page" and t.get("webSocketDebuggerUrl") and (t.get("url") or "").startswith(BASE):
                ws_url = t["webSocketDebuggerUrl"]
                break
        if ws_url:
            break
    if not ws_url:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        raise RuntimeError(f"无法连接 Edge 调试端口 {port}")
    cdp = CDP(ws_url)
    cdp.call("Page.enable")
    cdp.call("Runtime.enable")
    return proc, cdp


def shutdown(proc: subprocess.Popen, cdp: CDP) -> None:
    try:
        cdp.close()
    except Exception:
        pass
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)


UPLOAD_STATE = """JSON.stringify({
    n: Demo.points.length,
    codes: Demo.points.map(p=>p.code),
    pts: Demo.points.map(p=>({c:p.code,x:+p.x.toFixed(3),y:+p.y.toFixed(3),conf:p.conf})),
    th: Demo.threshold, onlyVisible: Demo.onlyVisible,
    badge: document.getElementById('stageBadge').textContent,
    count: document.getElementById('resultCount').textContent,
    meta: document.getElementById('stageMeta').textContent,
    uiModality: (document.querySelector('#demoModality .modality-item.active')||{dataset:{}}).dataset.modality,
    modality: Demo.modality, imgName: Demo.imgName,
    rect: imgRect(), cw: Demo.cw, ch: Demo.ch
})"""

LIVE_STATE = """JSON.stringify({
    modality: Live.modality,
    status: document.getElementById('liveStatus').textContent,
    hudN: document.getElementById('liveN').textContent,
    scores: document.getElementById('liveScores').textContent,
    fps: document.getElementById('liveFps').textContent,
    ms: document.getElementById('liveMs').textContent,
    vw: Live.video && Live.video.videoWidth, vh: Live.video && Live.video.videoHeight,
    tracks: {hand: Live.tracks.hand.size, face: Live.tracks.face.size, ear: Live.tracks.ear.size},
    scoreVals: Live.scores, rect: Live.rect, cw: Live.cw, ch: Live.ch,
    sample: (function(){var o={};LIVE_ORDER.forEach(function(m){var a=[];Live.tracks[m].forEach(function(t){a.push({c:t.code,x:+t.x.toFixed(3),y:+t.y.toFixed(3),conf:t.conf})});o[m]=a});return o})()
})"""


def scenario_upload() -> None:
    proc, cdp = launch(f"{BASE}/#/user/demo")
    try:
        time.sleep(3)
        print("  location:", cdp.eval("location.href"), "| typeof Demo =", cdp.eval("typeof Demo"))
        for modality, sample in (("hand", "hand_000005.jpg"), ("face", "face_000010.jpg"), ("ear", "ear_000009.jpg")):
            cdp.eval("document.querySelector('#demoModality [data-modality=\"%s\"]').click()" % modality)
            oid = cdp.eval("document.getElementById('fileInput')", object_id=True)
            path = ROOT / "web" / "assets" / "samples" / modality / sample
            cdp.call("DOM.setFileInputFiles", files=[str(path)], objectId=oid)
            time.sleep(5)
            d = json.loads(cdp.eval(UPLOAD_STATE))
            inb = [p for p in d["pts"] if 0 <= p["x"] <= 1 and 0 <= p["y"] <= 1]
            print(f"\n[上传] {modality:4s} {sample}: 点位 {d['n']}  越界 {len(d['pts']) - len(inb)}  "
                  f"阈值 {d['th']}  onlyVisible={d['onlyVisible']}")
            print(f"       标记 {d['codes']}")
            print(f"       置信度 {[p['conf'] for p in d['pts']]}")
            print(f"       结果条 {d['count']} | {d['meta']}")
            print(f"       界面部位 {d['uiModality']} / Demo.modality={d['modality']} / img={d['imgName']}")
            cdp.eval("document.querySelector('.workbench').scrollIntoView({block:'start'})")
            time.sleep(0.6)
            cdp.shot(OUT / f"upload_{modality}.png")
    finally:
        shutdown(proc, cdp)


def scenario_live(video: str, modality: str, zoom: int = 1) -> None:
    fake = OUT / (video if video.endswith(".y4m") else f"fake_{video}.y4m")
    if not fake.exists():
        raise SystemExit(f"缺少假摄像头视频：{fake}（先跑 tools/make_fake_cam.py）")
    proc, cdp = launch(f"{BASE}/?autostart=1#/user/live", fake_cam=fake, size="1200,860")
    try:
        time.sleep(6)
        for _ in range(max(0, zoom - 1)):
            cdp.eval("document.getElementById('liveZoom').click()")
            time.sleep(0.4)
        cdp.eval("document.querySelector('#liveModality button[data-modality=\"%s\"]').click()" % modality)
        time.sleep(9)
        d = json.loads(cdp.eval(LIVE_STATE))
        d["zoom"] = cdp.eval("Live.zoom")
        d["zoomLabel"] = cdp.eval("document.getElementById('liveZoom').textContent")
        print(f"\n[实时] {video} / {modality} / zoom={d['zoom']} ({d['zoomLabel']})")
        print(f"       视频 {d['vw']}x{d['vh']}  画布 {d['cw']:.0f}x{d['ch']:.0f}  rect={d['rect']}")
        print(f"       状态 {d['status']}")
        print(f"       HUD 点数 {d['hudN']}  fps {d['fps']} ms {d['ms']}")
        print(f"       分数 {d['scores']}  raw={d['scoreVals']}")
        print(f"       轨迹 {d['tracks']}")
        for m in ("hand", "face", "ear"):
            if d["sample"][m]:
                print(f"       {m}: " + ", ".join(f"{p['c']}({p['x']},{p['y']})" for p in d["sample"][m][:6]))
        cdp.shot(OUT / f"live_{video}_{modality}.png")
    finally:
        shutdown(proc, cdp)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "upload"
    if cmd == "upload":
        scenario_upload()
    elif cmd == "live":
        scenario_live(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "hand",
                      int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    else:
        print(__doc__)
