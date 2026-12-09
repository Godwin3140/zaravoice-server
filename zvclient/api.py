"""Small client for the HTTP API (used by `zv client ...` and the end-to-end test)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from server.auth import make_token


class Api:
    def __init__(self, base: str, secret: str, audience: str):
        self.base, self.secret, self.aud = base.rstrip("/"), secret, audience

    def token(self, user: str, action: str, voice: str = None, sid: str = None, max_s: float = None,
              ttl: float = 600) -> str:
        return make_token(self.secret, self.aud, user, action, voice, sid, max_s, ttl)

    def call(self, method: str, path: str, token: str = None, body: bytes = None, headers: dict = None,
             timeout: float = 300):
        h = dict(headers or {})
        if token:
            h["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except Exception:
                return e.code, {}

    def health(self):
        return self.call("GET", "/v1/health")

    def upload(self, user: str, voice: str, data: bytes, filename: str = "sample.wav", source: str = "upload"):
        return self.call("POST", f"/v1/voices?source={source}", self.token(user, "voice_upload", voice), data,
                         {"Content-Type": "application/octet-stream"})

    def voice(self, user: str, voice: str):
        return self.call("GET", f"/v1/voices/{voice}", self.token(user, "voice_read"))

    def voices(self, user: str):
        return self.call("GET", "/v1/voices", self.token(user, "voice_read"))

    def delete(self, user: str, voice: str):
        return self.call("DELETE", f"/v1/voices/{voice}", self.token(user, "voice_delete", voice))

    def usage(self, day_from: str = None, day_to: str = None, user: str = None):
        q = "&".join(f"{k}={v}" for k, v in (("from", day_from), ("to", day_to), ("user_id", user)) if v)
        return self.call("GET", "/v1/usage" + (f"?{q}" if q else ""), self.token("zaraface-website", "usage_read"))

    def wait_ready(self, user: str, voice: str, timeout: float = 300, on_progress=None) -> dict:
        t0 = time.time()
        last = None
        while time.time() - t0 < timeout:
            st, v = self.voice(user, voice)
            key = (v.get("status"), v.get("stage"), v.get("progress"))
            if key != last and on_progress:
                on_progress(round(time.time() - t0, 1), v)
            last = key
            if v.get("status") in ("ready", "rejected", "failed") or st == 404:
                return v
            time.sleep(1.0)
        raise TimeoutError("voice not ready in time")
