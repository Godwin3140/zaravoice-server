"""Usage metering for live sessions: the per-session ledger and the signed callbacks to the ZaraFace website.

WHAT IS COUNTED: seconds of audio the customer streamed through the voice changer in a session (every 0.25 s
chunk received counts 0.25 s, speech or silence). Time spent reconnecting is not counted; the same seconds are
never counted twice, even across a reconnect to another container.

SESSION LEDGER (modal.Dict "sessions", shared by all containers), one entry per session id (sid, from the token):
  {sid, user_id, voice_id, status: active|paused|ended, gen, seconds_used, seconds_allowed, seq, started_at,
   last_seen, reconnects, end_reason, ...}
* open(): new sid -> status active, "session.start" callback. Known sid that is active/paused -> RESUME: gen+1
  (the older connection, if still half-open somewhere, sees the newer gen and stops), seconds continue from the
  ledger. Ended sid -> SESSION_ENDED.
* the connection calls progress() every report_every_s (30 s): ledger updated, "session.progress" callback.
* stop / out of minutes / limit / replaced: end() -> status ended, "session.end" callback with the summary, and a
  usage record on the volume (for the reconciliation endpoint).
* network drop: pause(). If the client does not come back within resume_grace_s (60 s), sweep() ends it
  ("disconnected"). sweep() also ends sessions whose container vanished (no progress for 3 report intervals).
One live session per user at a time: a NEW session for the same user replaces the old one (SESSION_REPLACED),
so two sessions can never spend the same minutes twice.

CALLBACKS (outbox): every event has a stable event_id "<sid>:<seq>" and carries the CUMULATIVE seconds_used.
The website must (1) verify the signature, (2) ignore an event_id it has seen, (3) treat seconds_used as "total so
far" (use the highest value per session). Then a retried or duplicated event can never be counted twice.
Events wait in the outbox (modal.Dict "outbox") until the website answers 2xx; retries back off 5 s, 10 s, 20 s
... up to every 10 minutes, for about 2 days, then the event is marked dead (shown on /v1/health; the usage
endpoint still has the record).
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Callable, Optional

from server.auth import SIG_HEADER, sign_body
from server.errors import ApiError
from server.log import log

MAX_ATTEMPTS = 300
MAX_BACKOFF_S = 600


def default_post(url: str, body: bytes, headers: dict, timeout: float = 5.0) -> int:
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


class Outbox:
    def __init__(self, kv, url: str, secret: Optional[str], env: str, post: Callable = default_post):
        self.kv, self.url, self.secret, self.env, self.post = kv, url, secret, env, post

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.secret)

    def add(self, event: dict, send_now: bool = True) -> bool:
        """Queue an event (once per event_id). Returns True if delivered right away."""
        event = {**event, "env": self.env}
        if not self.enabled:
            return False
        if not self.kv.put_new(event["event_id"], {"event": event, "attempts": 0, "next_at": 0.0}):
            return False       # already queued (or delivered and kept as a marker): never twice
        return self._try(event["event_id"]) if send_now else False

    def _try(self, eid: str, now: float = None) -> bool:
        now = time.time() if now is None else now
        item = self.kv.get(eid)
        if not item or item.get("delivered") or item.get("dead"):
            return bool(item and item.get("delivered"))
        ev = {**item["event"], "sent_at": round(now, 3), "attempt": item["attempts"] + 1}
        body = json.dumps(ev, separators=(",", ":")).encode()
        headers = {"Content-Type": "application/json", SIG_HEADER: sign_body(body, self.secret, int(now)),
                   "User-Agent": "zaravoice-server", "Idempotency-Key": eid}
        try:
            status = self.post(self.url, body, headers)
        except Exception as ex:
            status = None
            err = type(ex).__name__
        else:
            err = None
        item["attempts"] += 1
        if status is not None and 200 <= status < 300:
            # keep a small "delivered" marker so a late duplicate add() of the same id is refused
            self.kv.put(eid, {"delivered": True, "at": now, "type": item["event"].get("type")})
            return True
        if item["attempts"] >= MAX_ATTEMPTS:
            item["dead"] = True
            log("usage_callback_dead", level="error", event_id=eid, status=status)
        item["next_at"] = now + min(MAX_BACKOFF_S, 5 * 2 ** (item["attempts"] - 1))
        item["last_status"], item["last_error"] = status, err
        self.kv.put(eid, item)
        log("usage_callback_failed", level="warning", event_id=eid, status=status, error=err,
            attempts=item["attempts"])
        return False

    def flush(self, now: float = None, limit: int = 200) -> dict:
        now = time.time() if now is None else now
        out = {"sent": 0, "failed": 0, "waiting": 0, "dead": 0, "pruned": 0}
        if not self.enabled:
            return out
        for eid, item in self.kv.items():
            if item.get("delivered"):
                if now - item.get("at", now) > 3 * 86400:      # markers are kept 3 days, then dropped
                    self.kv.pop(eid)
                    out["pruned"] += 1
                continue
            if item.get("dead"):
                out["dead"] += 1
                continue
            if item.get("next_at", 0) > now or limit <= 0:
                out["waiting"] += 1
                continue
            limit -= 1
            out["sent" if self._try(eid, now) else "failed"] += 1
        return out

    def stats(self) -> dict:
        s = {"pending": 0, "dead": 0, "delivered_recent": 0}
        for _, item in self.kv.items():
            if item.get("delivered"):
                s["delivered_recent"] += 1
            elif item.get("dead"):
                s["dead"] += 1
            else:
                s["pending"] += 1
        return s


class Ledger:
    def __init__(self, sessions, users, outbox: Outbox, settings, save_record: Callable = None):
        self.sessions, self.users, self.outbox, self.s = sessions, users, outbox, settings
        self.save_record = save_record or (lambda r: None)

    # ---- events ----
    def _event(self, st: dict, typ: str, **extra) -> dict:
        st["seq"] = int(st.get("seq", -1)) + 1
        return {"event_id": f"{st['session_id']}:{st['seq']:05d}", "type": typ, "seq": st["seq"],
                "session_id": st["session_id"], "user_id": st["user_id"], "voice_id": st["voice_id"],
                "seconds_used": round(float(st["seconds_used"]), 2), "seconds_allowed": st["seconds_allowed"],
                "started_at": st["started_at"], "occurred_at": round(time.time(), 3), **extra}

    # ---- session life ----
    def open(self, claims, container: str = "", gpu: str = "", now: float = None) -> tuple:
        """-> (state, resumed). Raises ApiError (SESSION_ENDED, OUT_OF_MINUTES, FORBIDDEN)."""
        now = time.time() if now is None else now
        sid, uid = claims.session_id, claims.user_id
        st = self.sessions.get(sid)
        if st is not None:
            if st["user_id"] != uid or st["voice_id"] != claims.voice_id:
                raise ApiError("FORBIDDEN", "this session id belongs to another user or voice")
            if st["status"] == "ended":
                raise ApiError("SESSION_ENDED", end_reason=st.get("end_reason"))
            st["gen"] = int(st["gen"]) + 1
            st["status"], st["last_seen"] = "active", now
            st["reconnects"] = int(st.get("reconnects", 0)) + 1
            st["container"], st["gpu"] = container, gpu
            self.sessions.put(sid, st)
            self._claim_user(uid, sid, now)
            log("session_resumed", session=sid, user=uid, gen=st["gen"], seconds_used=st["seconds_used"])
            return st, True
        allowed = min(float(claims.max_seconds or 0), float(self.s.max_session_s))
        st = {"session_id": sid, "user_id": uid, "voice_id": claims.voice_id, "status": "active", "gen": 1,
              "seconds_used": 0.0, "seconds_allowed": round(allowed, 2), "max_s_token": claims.max_seconds,
              "seq": -1, "started_at": round(now, 3), "last_seen": now, "reconnects": 0, "container": container,
              "gpu": gpu, "chunks": 0, "dropped": 0}
        if not self.sessions.put_new(sid, st):        # another container opened it a moment ago: resume that
            return self.open(claims, container, gpu, now)
        self._claim_user(uid, sid, now)
        self.outbox.add(self._event(st, "session.start"))
        self.sessions.put(sid, st)
        log("session_start", session=sid, user=uid, voice=claims.voice_id, allowed_s=st["seconds_allowed"])
        return st, False

    def _claim_user(self, uid: str, sid: str, now: float):
        """One live session per user: the newest one wins; the older one is ended."""
        old = self.users.get(uid)
        self.users.put(uid, {"session_id": sid, "at": now})
        if old and old.get("session_id") != sid:
            ost = self.sessions.get(old["session_id"])
            if ost and ost["status"] != "ended":
                self.end(old["session_id"], None, "replaced")

    def check(self, sid: str, gen: int) -> Optional[str]:
        """None if this connection still owns the session, else the reason it must stop."""
        st = self.sessions.get(sid)
        if st is None:
            return "SESSION_ENDED"
        if st["status"] == "ended":
            return "SESSION_REPLACED" if st.get("end_reason") == "replaced" else "SESSION_ENDED"
        if int(st["gen"]) != int(gen):
            return "SESSION_REPLACED"
        return None

    def progress(self, sid: str, gen: int, seconds_used: float, chunks: int = 0, dropped: int = 0,
                 now: float = None) -> Optional[str]:
        """Persist the count and send the 30-second callback. Returns a stop reason, or None."""
        now = time.time() if now is None else now
        why = self.check(sid, gen)
        if why:
            return why
        st = self.sessions.get(sid)
        st["seconds_used"] = max(float(st["seconds_used"]), round(float(seconds_used), 2))
        st["last_seen"], st["chunks"], st["dropped"] = now, chunks, dropped
        ev = self._event(st, "session.progress")
        self.sessions.put(sid, st)
        self.outbox.add(ev)
        return None

    def pause(self, sid: str, gen: int, seconds_used: float, chunks: int = 0, dropped: int = 0):
        st = self.sessions.get(sid)
        if not st or st["status"] == "ended" or int(st["gen"]) != int(gen):
            return
        st["seconds_used"] = max(float(st["seconds_used"]), round(float(seconds_used), 2))
        st["status"], st["last_seen"], st["chunks"], st["dropped"] = "paused", time.time(), chunks, dropped
        self.sessions.put(sid, st)
        log("session_paused", session=sid, seconds_used=st["seconds_used"])

    def end(self, sid: str, gen: Optional[int], reason: str, seconds_used: float = None, summary: dict = None,
            now: float = None) -> Optional[dict]:
        """Finish a session once (later calls do nothing). gen=None: end whatever connection holds it."""
        now = time.time() if now is None else now
        st = self.sessions.get(sid)
        if not st or st["status"] == "ended":
            return None
        if gen is not None and int(st["gen"]) != int(gen):
            return None
        if seconds_used is not None:
            st["seconds_used"] = max(float(st["seconds_used"]), round(float(seconds_used), 2))
        st["status"], st["end_reason"], st["ended_at"] = "ended", reason, round(now, 3)
        summ = {"seconds_used": round(float(st["seconds_used"]), 2), "wall_seconds": round(now - st["started_at"], 1),
                "reconnects": st.get("reconnects", 0), "chunks": st.get("chunks", 0),
                "dropped_chunks": st.get("dropped", 0), "gpu": st.get("gpu"), **(summary or {})}
        ev = self._event(st, "session.end", reason=reason, final=True, summary=summ)
        st["summary"] = summ
        self.sessions.put(sid, st)
        self.outbox.add(ev)
        rec = {k: st.get(k) for k in ("session_id", "user_id", "voice_id", "seconds_used", "seconds_allowed",
                                      "started_at", "ended_at", "end_reason", "reconnects")}
        rec["summary"] = summ
        try:
            self.save_record(rec)
        except Exception as ex:
            log("usage_record_failed", level="error", session=sid, error=type(ex).__name__)
        u = self.users.get(st["user_id"])
        if u and u.get("session_id") == sid:
            self.users.pop(st["user_id"])
        log("session_end", session=sid, user=st["user_id"], reason=reason, seconds_used=summ["seconds_used"],
            wall_s=summ["wall_seconds"], reconnects=summ["reconnects"])
        return rec

    def sweep(self, now: float = None) -> dict:
        """End sessions whose client did not come back, or whose container disappeared."""
        now = time.time() if now is None else now
        out = {"ended": 0, "pruned": 0, "active": 0, "paused": 0}
        stale = max(3 * self.s.report_every_s, 120)
        for sid, st in self.sessions.items():
            if st["status"] == "ended":
                if now - st.get("ended_at", now) > 2 * 86400:     # ledgers kept 2 days after the end
                    self.sessions.pop(sid)
                    out["pruned"] += 1
                continue
            idle = now - float(st.get("last_seen", now))
            if st["status"] == "paused" and idle > self.s.resume_grace_s:
                self.end(sid, None, "disconnected", now=now)
                out["ended"] += 1
            elif st["status"] == "active" and idle > stale:
                self.end(sid, None, "lost", now=now)
                out["ended"] += 1
            else:
                out[st["status"]] = out.get(st["status"], 0) + 1
        return out

    def active(self) -> list:
        return [st for _, st in self.sessions.items() if st["status"] in ("active", "paused")]
