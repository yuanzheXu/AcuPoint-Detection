"""Acupoint Vision web service."""
from __future__ import annotations

import asyncio
import io
import os
import sys
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import qrcode
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from auth import COOKIE, TTL, auth  # noqa: E402
from inference import Registry  # noqa: E402
from make_cert import lan_ips  # noqa: E402

registry = Registry()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[boot] loading models ...")
    registry.load_all()
    for k, v in registry.status.items():
        print(f"[boot] {k}: ready={v['ready']} {'' if v['ready'] else v['error']}")
    yield


app = FastAPI(title="Acupoint Vision", version="1.0", lifespan=lifespan)

# ---------------- auth ----------------
# 失败尝试按 IP 计数，5 分钟内超过 8 次暂停登录
LOGIN_FAILS: dict[str, deque[float]] = {}
LOGIN_WINDOW = 300
LOGIN_MAX_FAILS = 8


class LoginBody(BaseModel):
    username: str
    password: str


class PasswordBody(BaseModel):
    old_password: str
    new_password: str


def _cookie_secure(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return proto == "https" or request.url.scheme == "https"


def _session_user(request: Request) -> dict | None:
    return auth.parse(request.cookies.get(COOKIE))


def require_user(request: Request) -> dict:
    user = _session_user(request)
    if not user:
        raise HTTPException(401, "请先登录")
    return user


def require_admin(request: Request) -> dict:
    user = require_user(request)
    if user["role"] != "admin":
        raise HTTPException(403, "需要管理员账号")
    return user


def _client_ip(request: Request) -> str:
    # Cloudflare 隧道下 request.client 都是 127.0.0.1，必须看代理头，
    # 否则一个人输错密码会把所有访客一起锁住。
    for name in ("cf-connecting-ip", "x-forwarded-for"):
        value = request.headers.get(name)
        if value:
            return value.split(",")[0].strip()
    return request.client.host if request.client else "?"


def _rate_limited(ip: str) -> bool:
    now = time.time()
    hits = LOGIN_FAILS.setdefault(ip, deque())
    while hits and now - hits[0] > LOGIN_WINDOW:
        hits.popleft()
    return len(hits) >= LOGIN_MAX_FAILS


def _set_session(response: Response, user: dict, request: Request) -> None:
    response.set_cookie(COOKIE, auth.token(user), max_age=TTL, httponly=True,
                        samesite="lax", secure=_cookie_secure(request), path="/")


@app.post("/api/login")
def login(body: LoginBody, request: Request, response: Response):
    ip = _client_ip(request)
    if _rate_limited(ip):
        raise HTTPException(429, "尝试次数过多，请 5 分钟后再试")
    user = auth.verify(body.username.strip(), body.password)
    if not user:
        LOGIN_FAILS.setdefault(ip, deque()).append(time.time())
        raise HTTPException(401, "用户名或密码不正确")
    LOGIN_FAILS.pop(ip, None)
    _set_session(response, user, request)
    return {"ok": True, "user": user}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@app.get("/api/me")
def me(request: Request):
    user = _session_user(request)
    return JSONResponse({"ok": bool(user), "user": user},
                        headers={"Cache-Control": "no-store"})


@app.post("/api/password")
def change_password(body: PasswordBody, request: Request, response: Response,
                    user: dict = Depends(require_user)):
    try:
        auth.change_password(user["username"], body.old_password, body.new_password)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    # 旧 token 的版本号随密码一起失效，这里直接换发新 cookie
    _set_session(response, user, request)
    return {"ok": True}


@app.get("/api/health")
def health():
    ready = {k: v["ready"] for k, v in registry.status.items()}
    return {
        "ok": True,
        "device": "CUDA" if registry.device == "cuda" else "CPU",
        "models": registry.status,
        "ready": ready,
    }


@app.get("/api/network")
def network(request: Request):
    ips = lan_ips()
    ip = ips[0] if ips else "127.0.0.1"
    scheme = request.url.scheme
    port = request.url.port or (443 if scheme == "https" else 80)
    base = str(request.base_url).rstrip("/")
    return {
        "current": base,
        "scheme": scheme,
        "port": port,
        "lan_ip": ip,
        "lan_url": f"{scheme}://{ip}:{port}",
        "secure_url": f"https://{ip}:8443",
        "secure": scheme == "https",
        "ca": (ROOT / "certs" / "ca.crt").exists(),
    }


@app.get("/api/qr")
def qr_png(text: str = Query(..., min_length=1, max_length=500)):
    img = qrcode.make(text)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "public, max-age=300"})


@app.get("/ca.crt")
def ca_cert():
    path = ROOT / "certs" / "ca.crt"
    if not path.exists():
        raise HTTPException(404, "证书尚未生成，请先运行 start_lan.bat")
    return FileResponse(path, media_type="application/x-x509-ca-cert", filename="acupoint-ca.crt")


@app.websocket("/ws/predict")
async def predict_ws(ws: WebSocket):
    user = auth.parse(ws.cookies.get(COOKIE))
    await ws.accept()
    if not user:
        await ws.close(code=4401, reason="login required")
        return
    modality = ws.query_params.get("modality", "hand")
    if modality not in ("hand", "face", "ear", "all"):
        await ws.send_json({"error": "modality 必须是 hand / face / ear / all"})
        await ws.close()
        return
    if modality == "all":
        if not any(v["ready"] for v in registry.status.values()):
            await ws.send_json({"error": "三部位模型均未就绪"})
            await ws.close()
            return
    elif not registry.status[modality]["ready"]:
        await ws.send_json({"error": f"{modality} 模型未就绪"})
        await ws.close()
        return
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if not data:
                if msg.get("text") == "ping":
                    await ws.send_json({"pong": True})
                continue
            if len(data) > 4 * 1024 * 1024:
                await ws.send_json({"error": "帧超过 4 MB"})
                continue
            try:
                img = Image.open(io.BytesIO(data))
                img = ImageOps.exif_transpose(img).convert("RGB")
            except Exception:
                await ws.send_json({"error": "无法解析帧"})
                continue
            try:
                if modality == "all":
                    out = await asyncio.to_thread(registry.predict_all, img)
                else:
                    out = await asyncio.to_thread(registry.predict, modality, img)
            except Exception as exc:  # noqa: BLE001
                await ws.send_json({"error": f"推理失败：{exc}"})
                continue
            await ws.send_json(out)
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        try:
            await ws.send_json({"error": str(exc)})
        except Exception:
            pass


@app.post("/api/predict")
async def predict(modality: str = Query("hand"), file: UploadFile = File(...),
                  user: dict = Depends(require_user)):
    if modality not in ("hand", "face", "ear"):
        raise HTTPException(400, "modality 必须是 hand / face / ear")
    data = await file.read()
    if len(data) > 30 * 1024 * 1024:
        raise HTTPException(413, "图片超过 30 MB")
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise HTTPException(400, "无法解析图片，请上传 JPG / PNG / WEBP")
    if not registry.status[modality]["ready"]:
        detail = registry.status[modality].get("error") or "模型未加载"
        raise HTTPException(503, f"{modality} 模型尚未就绪：{detail}")
    try:
        out = registry.predict(modality, img)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"推理失败：{exc}")
    return JSONResponse(out)


def index_file() -> FileResponse:
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache, must-revalidate"})


@app.get("/")
def index():
    return index_file()


@app.get("/user")
@app.get("/user/")
def user_entry():
    return RedirectResponse("/#/user/demo")


@app.get("/admin")
@app.get("/admin/")
def admin_entry():
    return RedirectResponse("/#/admin/overview")


app.mount("/", StaticFiles(directory=str(WEB), html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("ACU_HOST", "127.0.0.1")
    port = int(os.environ.get("ACU_PORT", "8000"))
    cert = os.environ.get("ACU_SSL_CERT") or None
    key = os.environ.get("ACU_SSL_KEY") or None
    uvicorn.run(app, host=host, port=port, log_level="info", ssl_certfile=cert, ssl_keyfile=key)
