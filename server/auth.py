"""Short-lived tokens signed by the ZaraFace website, and signatures on the usage callbacks.

TOKENS are standard JWTs (RFC 7519) signed with HMAC-SHA256 ("HS256") using the shared secret. Any JWT library on
the website can make them (PHP firebase/php-jwt, Node jsonwebtoken, Python PyJWT...). Claims:

  iss  "zaraface"                         who signed it
  aud  "zaravoice-staging" | "zaravoice-prod"   which server it is for (a staging token never works in prod)
  sub  user id                            [A-Za-z0-9_-]{1,64}  (the website's own user id; no e-mail addresses)
  act  "live" | "voice_upload" | "voice_read" | "voice_delete" | "usage_read"
  vid  voice id                           required for live, voice_upload, voice_delete; optional for voice_read
  sid  live session id                    required for live: [A-Za-z0-9_-]{8,64}, chosen by the website, unique
  max_s  seconds the session may use      required for live: the customer's remaining voice seconds
  iat, exp                                issued / expires (unix seconds); exp - iat <= 15 minutes
  jti  optional unique id

Verification: signature (constant time) against the current secret and, during a rotation, the previous one;
alg must be HS256; aud must match this server; exp not passed (with 60 s clock tolerance); lifetime <= max ttl.

CALLBACK SIGNATURES (server -> website): header  X-ZaraVoice-Signature: t=<unix seconds>,v1=<hex>
where hex = HMAC-SHA256(secret, f"{t}.{raw body}"). The website recomputes it and rejects anything older than
5 minutes. Same scheme the other way if ever needed (verify_body).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
from dataclasses import dataclass
from typing import Optional

ACTIONS = ("live", "voice_upload", "voice_read", "voice_delete", "usage_read")
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
ISSUER = "zaraface"


class AuthError(Exception):
    """code: BAD_TOKEN | TOKEN_EXPIRED | FORBIDDEN"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(frozen=True)
class Claims:
    user_id: str
    action: str
    voice_id: Optional[str]
    session_id: Optional[str]
    max_seconds: Optional[float]
    issued_at: float
    expires_at: float
    raw: dict


def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def sign(claims: dict, secret: str) -> str:
    """Make a token (used by the zv test tools and tests; the website does the same with its JWT library)."""
    h = _b64e(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    p = _b64e(json.dumps(claims, separators=(",", ":")).encode())
    sig = hmac.new(secret.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest()
    return f"{h}.{p}.{_b64e(sig)}"


def make_token(secret: str, audience: str, user_id: str, action: str, voice_id: str = None, session_id: str = None,
               max_seconds: float = None, ttl_s: float = 600, now: float = None) -> str:
    now = time.time() if now is None else now
    c = {"iss": ISSUER, "aud": audience, "sub": user_id, "act": action, "iat": int(now), "exp": int(now + ttl_s)}
    if voice_id is not None:
        c["vid"] = voice_id
    if session_id is not None:
        c["sid"] = session_id
    if max_seconds is not None:
        c["max_s"] = max_seconds
    return sign(c, secret)


def verify(token: Optional[str], secrets: list, audience: str, max_ttl_s: float = 900, skew_s: float = 60,
           now: float = None, allow_expired: bool = False) -> Claims:
    """Check a token; raises AuthError. allow_expired: only for resuming a live session that is already running
    (server/live.py), never for starting anything new."""
    if not secrets:
        raise AuthError("BAD_TOKEN", "server has no shared secret configured")
    if not token or not isinstance(token, str) or token.count(".") != 2 or len(token) > 4096:
        raise AuthError("BAD_TOKEN", "missing or malformed token")
    h, p, s = token.split(".")
    try:
        header = json.loads(_b64d(h))
        sig = _b64d(s)
    except Exception:
        raise AuthError("BAD_TOKEN", "malformed token")
    if header.get("alg") != "HS256":
        raise AuthError("BAD_TOKEN", "token must be signed with HS256")
    msg = f"{h}.{p}".encode()
    if not any(hmac.compare_digest(hmac.new(k.encode(), msg, hashlib.sha256).digest(), sig) for k in secrets):
        raise AuthError("BAD_TOKEN", "bad signature")
    try:
        c = json.loads(_b64d(p))
        assert isinstance(c, dict)
    except Exception:
        raise AuthError("BAD_TOKEN", "malformed claims")
    now = time.time() if now is None else now
    if c.get("iss") != ISSUER:
        raise AuthError("BAD_TOKEN", "wrong issuer")
    if c.get("aud") != audience:
        raise AuthError("BAD_TOKEN", f"token is not for this server ({audience})")
    try:
        iat, exp = float(c["iat"]), float(c["exp"])
    except Exception:
        raise AuthError("BAD_TOKEN", "iat and exp are required")
    if exp - iat > max_ttl_s + 1:
        raise AuthError("BAD_TOKEN", f"token lifetime longer than {int(max_ttl_s)} s")
    if iat > now + skew_s:
        raise AuthError("BAD_TOKEN", "token issued in the future (check the website's clock)")
    if now > exp + skew_s and not allow_expired:
        raise AuthError("TOKEN_EXPIRED", "token expired")
    uid, act = c.get("sub"), c.get("act")
    if not isinstance(uid, str) or not ID_RE.match(uid):
        raise AuthError("BAD_TOKEN", "bad user id (sub)")
    if act not in ACTIONS:
        raise AuthError("BAD_TOKEN", "unknown action (act)")
    vid = c.get("vid")
    if vid is not None and (not isinstance(vid, str) or not ID_RE.match(vid)):
        raise AuthError("BAD_TOKEN", "bad voice id (vid)")
    sid = c.get("sid")
    max_s = c.get("max_s")
    if act in ("live", "voice_upload", "voice_delete") and vid is None:
        raise AuthError("BAD_TOKEN", f"vid is required for {act}")
    if act == "live":
        if not isinstance(sid, str) or not SID_RE.match(sid):
            raise AuthError("BAD_TOKEN", "sid (8-64 characters A-Z a-z 0-9 _ -) is required for live")
        if not isinstance(max_s, (int, float)) or max_s < 0:
            raise AuthError("BAD_TOKEN", "max_s (seconds allowed) is required for live")
    return Claims(uid, act, vid, sid, float(max_s) if max_s is not None else None, iat, exp, c)


def require(claims: Claims, *actions: str, voice_id: str = None):
    """The token must be for one of these actions and, if voice_id is given and the token names a voice, that voice."""
    if claims.action not in actions:
        raise AuthError("FORBIDDEN", f"this token is for '{claims.action}', not {' / '.join(actions)}")
    if voice_id is not None and claims.voice_id is not None and claims.voice_id != voice_id:
        raise AuthError("FORBIDDEN", "this token is for another voice")


# ---------------- callback signatures ----------------
SIG_HEADER = "X-ZaraVoice-Signature"


def sign_body(body: bytes, secret: str, ts: int = None) -> str:
    ts = int(time.time()) if ts is None else int(ts)
    mac = hmac.new(secret.encode(), str(ts).encode() + b"." + body, hashlib.sha256).hexdigest()
    return f"t={ts},v1={mac}"


def verify_body(body: bytes, header: Optional[str], secrets: list, tolerance_s: float = 300, now: float = None) -> bool:
    if not header:
        return False
    try:
        parts = dict(kv.split("=", 1) for kv in header.split(","))
        ts = int(parts["t"])
        got = parts["v1"]
    except Exception:
        return False
    now = time.time() if now is None else now
    if abs(now - ts) > tolerance_s:
        return False
    return any(hmac.compare_digest(hmac.new(k.encode(), str(ts).encode() + b"." + body, hashlib.sha256).hexdigest(),
                                   got) for k in secrets)
