"""Structured logs: one JSON object per line on stdout (Modal shows and keeps them: `modal app logs`).

Rules: never log audio, file names, voice names typed by customers, e-mail addresses, IP addresses or tokens.
User ids are logged only as a short one-way hash (`uh`), enough to follow one customer's events in the logs
without showing who it is. Voice ids and session ids are random ids made by the website/server and are logged.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

ENV = os.environ.get("ZV_ENV", "staging")
CONTAINER = os.environ.get("MODAL_TASK_ID", "local")[-12:]
_FORBIDDEN = {"token", "secret", "audio", "pcm", "email", "ip", "filename", "name", "authorization"}


def user_hash(user_id: str) -> str:
    return hashlib.sha256(f"zaravoice:{user_id}".encode()).hexdigest()[:12] if user_id else ""


def log(event: str, level: str = "info", **kv):
    rec = {"ts": round(time.time(), 3), "level": level, "event": event, "env": ENV, "ctr": CONTAINER}
    for k, v in kv.items():
        if k in _FORBIDDEN:
            continue
        if k in ("user", "user_id", "uid"):
            rec["uh"] = user_hash(v)
            continue
        rec[k] = v
    try:
        sys.stdout.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")
        sys.stdout.flush()
    except Exception:
        pass
