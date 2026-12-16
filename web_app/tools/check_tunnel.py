"""Verify the public tunnel: HTTP + WebSocket predict round-trip."""
from __future__ import annotations

import asyncio
import json
import sys
import time
import urllib.request

import websockets

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "https://screw-puzzles-cap-patrick.trycloudflare.com"
WS = BASE.replace("https://", "wss://").replace("http://", "ws://")
SAMPLE = r"D:\acupoint_web\web\assets\samples\hand\hand_000005.jpg"


def http_checks() -> None:
    for path in ("/api/health", "/", "/js/live.js"):
        t0 = time.time()
        with urllib.request.urlopen(BASE + path, timeout=30) as r:
            body = r.read()
        print(f"HTTP {path:<14} {r.status} {len(body):>7} B  {time.time() - t0:.2f}s")


async def ws_check() -> None:
    t0 = time.time()
    async with websockets.connect(f"{WS}/ws/predict?modality=hand", open_timeout=30) as ws:
        print(f"WS   connected in {time.time() - t0:.2f}s")
        await ws.send("ping")
        print("WS   pong:", await asyncio.wait_for(ws.recv(), timeout=20))
        with open(SAMPLE, "rb") as fh:
            frame = fh.read()
        t1 = time.time()
        await ws.send(frame)
        reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
        if "error" in reply:
            print("WS   predict error:", reply["error"])
            return
        pts = reply.get("points") or reply.get("keypoints") or []
        print(f"WS   predict ok in {time.time() - t1:.2f}s  points={len(pts)}  keys={list(reply)[:6]}")


if __name__ == "__main__":
    http_checks()
    asyncio.run(ws_check())
