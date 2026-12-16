"""Cookie session auth for the acupoint demo site.

Accounts live in server/users.json (created on first boot with demo accounts).
Sessions are HMAC-signed cookies; no third-party dependency.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path
from threading import Lock

BASE = Path(__file__).resolve().parent
USERS_FILE = BASE / "users.json"
SECRET_FILE = BASE / "session_secret"
COOKIE = "acu_session"
TTL = 12 * 3600
ITER = 200_000
MIN_PASSWORD = 6
DEFAULT_USERS = {"user": ("user123", "user"), "admin": ("admin123", "admin")}


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITER).hex()


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class Auth:
    def __init__(self) -> None:
        self._lock = Lock()
        self.secret = self._load_secret()
        self.users = self._load_users()

    # ---------------- storage ----------------
    def _load_secret(self) -> bytes:
        if SECRET_FILE.exists():
            return SECRET_FILE.read_bytes()
        secret = secrets.token_bytes(32)
        SECRET_FILE.write_bytes(secret)
        try:
            SECRET_FILE.chmod(0o600)
        except OSError:
            pass
        return secret

    def _load_users(self) -> dict:
        if USERS_FILE.exists():
            try:
                data = json.loads(USERS_FILE.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data:
                    return data
            except (OSError, ValueError):
                pass
        data = {}
        for name, (password, role) in DEFAULT_USERS.items():
            salt = secrets.token_bytes(16)
            data[name] = {"role": role, "salt": salt.hex(), "hash": _hash(password, salt)}
        self._save(data)
        return data

    def _save(self, data: dict) -> None:
        tmp = USERS_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(USERS_FILE)

    # ---------------- accounts ----------------
    def verify(self, username: str, password: str) -> dict | None:
        rec = self.users.get(username)
        if not rec:
            return None
        digest = _hash(password, bytes.fromhex(rec["salt"]))
        if not hmac.compare_digest(digest, rec["hash"]):
            return None
        return {"username": username, "role": rec["role"]}

    def change_password(self, username: str, old: str, new: str) -> None:
        if len(new) < MIN_PASSWORD:
            raise ValueError(f"新密码至少 {MIN_PASSWORD} 位")
        rec = self.users.get(username)
        if not rec or not hmac.compare_digest(_hash(old, bytes.fromhex(rec["salt"])), rec["hash"]):
            raise ValueError("原密码不正确")
        with self._lock:
            salt = secrets.token_bytes(16)
            rec["salt"] = salt.hex()
            rec["hash"] = _hash(new, salt)
            self._save(self.users)

    # ---------------- sessions ----------------
    def token(self, user: dict) -> str:
        rec = self.users[user["username"]]
        payload = {
            "u": user["username"],
            "r": rec["role"],
            # 密码变更后旧 cookie 自动失效
            "v": rec["hash"][:12],
            "exp": int(time.time()) + TTL,
        }
        body = _b64(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        sig = hmac.new(self.secret, body.encode("ascii"), hashlib.sha256).digest()
        return f"{body}.{_b64(sig)}"

    def parse(self, token: str | None) -> dict | None:
        if not token or "." not in token:
            return None
        try:
            body, sig = token.split(".", 1)
            want = hmac.new(self.secret, body.encode("ascii"), hashlib.sha256).digest()
            if not hmac.compare_digest(want, _unb64(sig)):
                return None
            data = json.loads(_unb64(body))
            if int(data.get("exp", 0)) < time.time():
                return None
            username = data.get("u")
            rec = self.users.get(username)
            if not rec or rec["role"] != data.get("r") or rec["hash"][:12] != data.get("v"):
                return None
            return {"username": username, "role": rec["role"]}
        except (ValueError, KeyError, TypeError):
            return None


auth = Auth()
