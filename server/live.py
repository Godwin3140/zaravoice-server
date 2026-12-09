"""The live voice server (GPU container): WebSocket sessions, RVC v2 conversion, metering. Protocol: docs/API.md.

Per connection, in order:
  1. token (query ?token=, header Authorization: Bearer, or "token" in the start message) -> act=live, user,
     voice, session id (sid) and seconds allowed (max_s);
  2. the voice must be the user's own READY voice or a preset (server/storage.py);
  3. ledger.open(): a new session, or a RESUME of the same sid after a network drop (seconds continue, nothing is
     charged twice; an expired token is accepted only for resuming a session that is still open);
  4. stream: Opus 48 kHz in -> relative noise gate -> RVC (pitch locked from the client's src_f0, round-5 fallback)
     -> loudness levelling + true-peak limiter (-17 LUFS, -1 dBTP) -> Opus out;
  5. stop: client "stop", seconds used up (OUT_OF_MINUTES), max length, replaced by a newer session of the same
     user, idle 120 s, or the network drops (then the session waits resume_grace_s for the client to come back).

Prototype settings kept (ZaraVoice Lab rounds 4-6): 0.25 s chunks, 2.5 s context, 50 ms crossfade, index rate 0.5,
gate = background + 10 dB (-66..-40 dB), drop a chunk when > 0.6 s behind, silence answered after the usual
conversion time, Opus 10 ms frames low-delay (24 kbit/s up by default, 40 kbit/s down).
"""
from __future__ import annotations

import asyncio
import json
import struct
import time
from typing import Callable, Optional

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect

from server.auth import AuthError, require, verify
from server.errors import ApiError
from server.log import log

PROTO = 3
IN_HDR = struct.Struct("<Id")
OUT_HDR = struct.Struct("<IdffBffdd")
PREFILL_SEQ = 0xFFFFFFFF
ALLOWED_OPTS = ("src_f0", "src_f0_guess", "index_rate", "pitch_shift", "auto_gate", "gate_db")
IDLE_S = 120.0
CHECK_EVERY_S = 5.0
USAGE_MSG_EVERY_S = 10.0


def _token(ws: WebSocket, start: dict) -> Optional[str]:
    a = ws.headers.get("authorization", "")
    if a.lower().startswith("bearer "):
        return a[7:].strip()
    return ws.query_params.get("token") or start.get("token")


def create_live(engine, store, ledger, settings, info: Optional[Callable] = None,
                session_factory: Optional[Callable] = None) -> FastAPI:
    """session_factory(engine, voice_key, voice_dir, chunk_seconds, **opts): default RVC; tests pass a fake."""
    app = FastAPI(title="ZaraVoice live", docs_url=None, redoc_url=None, openapi_url=None)
    state = {"active": 0, "total": 0}
    cap = max(1, int(settings.sessions_per_gpu))
    gpu_name = getattr(engine, "gpu_name", "cpu")

    def meta() -> dict:
        return {"gpu": gpu_name, "active_sessions": state["active"], "capacity": cap, **(info() if info else {})}

    @app.get("/v1/live/wake")
    def wake(request: Request):
        """Wakes this GPU container (call when the Voice tab opens). Needs a live token; changes nothing."""
        t = request.headers.get("authorization", "")[7:] or request.query_params.get("token")
        try:
            c = verify(t, settings.secrets, settings.audience, settings.token_max_ttl_s, settings.clock_skew_s)
            require(c, "live")
        except AuthError as ex:
            e = ApiError(ex.code, ex.message)
            from fastapi.responses import JSONResponse
            return JSONResponse(e.body(), status_code=e.http_status)
        return {"ok": True, **meta()}

    @app.websocket("/v1/live")
    async def live(ws: WebSocket):
        await ws.accept()
        conn = Conn(ws, engine, store, ledger, settings, state, cap, gpu_name, info, session_factory)
        await conn.run()

    return app


class Conn:
    def __init__(self, ws, engine, store, ledger, settings, state, cap, gpu_name, info, session_factory=None):
        self.ws, self.e, self.store, self.ledger, self.s = ws, engine, store, ledger, settings
        self.session_factory = session_factory
        self.state, self.cap, self.gpu_name, self.info = state, cap, gpu_name, info
        self.sid = None
        self.gen = None
        self.used = 0.0
        self.allowed = 0.0
        self.chunks = self.dropped = self.gated = 0
        self.stop_reason = None        # set when the server ends the session
        self.client_stopped = False
        self.counted = False
        self.last_audio = time.time()
        self.gpu_ms = []

    async def send_json(self, d: dict) -> bool:
        try:
            await self.ws.send_text(json.dumps(d))
            return True
        except Exception:
            return False

    async def fail(self, ex: ApiError):
        await self.send_json({"type": "error", "code": ex.code, "message": ex.message, "fatal": True,
                              **({"tip": ex.tip} if ex.tip else {}), **ex.extra})
        try:
            await self.ws.close(code=ex.ws_close, reason=ex.code)
        except Exception:
            pass

    async def run(self):
        try:
            start = json.loads(await asyncio.wait_for(self.ws.receive_text(), timeout=30))
            if not isinstance(start, dict) or start.get("type") != "start":
                raise ApiError("BAD_REQUEST", "first message must be {\"type\": \"start\", ...}")
        except (WebSocketDisconnect, asyncio.TimeoutError):
            return
        except ApiError as ex:
            return await self.fail(ex)
        except Exception:
            return await self.fail(ApiError("BAD_REQUEST", "first message must be JSON"))
        try:
            await self.open(start)
        except Exception as ex:
            if self.counted:
                self.state["active"] -= 1
                self.counted = False
            if isinstance(ex, AuthError):
                ex = ApiError(ex.code, ex.message)
            if isinstance(ex, WebSocketDisconnect):
                ex = None
            elif not isinstance(ex, ApiError):
                log("live_open_error", level="error", error=f"{type(ex).__name__}: {str(ex)[:200]}",
                    session=self.sid)
                ex = ApiError("INTERNAL")
            else:
                log("live_refused", code=ex.code, session=self.sid)
            if self.gen is not None and (ex is None or ex.code not in ("OUT_OF_MINUTES", "MAX_SESSION_LENGTH")):
                await asyncio.to_thread(self.ledger.pause, self.sid, self.gen, self.used)
                asyncio.create_task(self._end_if_not_resumed())
            if ex is not None:
                await self.fail(ex)
            return
        try:
            await self.stream()
        except asyncio.CancelledError:
            self.finish_ledger()
            raise
        except Exception as ex:
            log("live_stream_error", level="error", session=self.sid, error=f"{type(ex).__name__}: {str(ex)[:200]}")
        await self.finish()

    # ---------------- open ----------------
    async def open(self, start: dict):
        tok = _token(self.ws, start)
        s = self.s
        try:
            c = verify(tok, s.secrets, s.audience, s.token_max_ttl_s, s.clock_skew_s)
        except AuthError as ex:
            if ex.code != "TOKEN_EXPIRED":
                raise
            # An expired token may only RESUME a session that is still open (network drop), within the grace time.
            c = verify(tok, s.secrets, s.audience, s.token_max_ttl_s, s.clock_skew_s, allow_expired=True)
            st = await asyncio.to_thread(self.ledger.sessions.get, c.session_id or "")
            if not st or st["status"] == "ended" or time.time() - float(st.get("last_seen", 0)) > s.resume_grace_s:
                raise
        require(c, "live")
        self.sid, self.claims = c.session_id, c
        if int(start.get("proto", PROTO)) != PROTO:
            raise ApiError("BAD_REQUEST", f"this server speaks protocol {PROTO}")
        if str(start.get("codec", "opus")) != "opus":
            raise ApiError("BAD_REQUEST", "codec must be opus")
        if self.state["active"] >= self.cap:
            raise ApiError("BUSY")
        self.state["active"] += 1       # reserve the slot now (before the awaits below)
        self.counted = True
        key, vdir, vmeta = await asyncio.to_thread(self.store.live_voice, c.user_id, c.voice_id)
        st, resumed = await asyncio.to_thread(self.ledger.open, c, self.info().get("container", "") if self.info
                                              else "", self.gpu_name)
        self.gen = st["gen"]
        self.used = float(st["seconds_used"])
        self.allowed = float(st["seconds_allowed"])
        if self.used >= self.allowed - 0.01:
            reason = "out_of_minutes" if self.allowed < s.max_session_s else "max_length"
            await asyncio.to_thread(self.ledger.end, self.sid, self.gen, reason, self.used)
            raise ApiError("OUT_OF_MINUTES" if reason == "out_of_minutes" else "MAX_SESSION_LENGTH",
                           seconds_used=self.used, seconds_allowed=self.allowed)
        chunk = float(start.get("chunk_seconds") or 0.25)
        if not 0.1 <= chunk <= 0.5:
            raise ApiError("BAD_REQUEST", "chunk_seconds must be between 0.1 and 0.5 (0.25 recommended)")
        opts = {k: start[k] for k in ALLOWED_OPTS if start.get(k) is not None}
        if self.session_factory is None:
            from server.rvc_engine import Session as factory
        else:
            factory = self.session_factory
        self.sess = await asyncio.to_thread(factory, self.e, key, vdir, chunk, **opts)
        from server import codec
        from server.leveler import Leveler
        self.up_dec, self.rechunk = codec.Decoder(), codec.Rechunker(self.sess.sr, self.sess.block)
        self.down_rs = codec.Resampler(self.sess.sr, codec.SR)
        self.down_enc = codec.Encoder(int(min(64, max(16, float(start.get("down_kbps") or 40)))) * 1000)
        self.leveler = Leveler(self.sess.sr, float(start.get("level_target") or -17.0)) \
            if start.get("level", True) else None
        self.max_backlog = max(2, round(0.6 / self.sess.chunk_seconds))
        self.t0 = time.perf_counter()
        self.state["total"] += 1
        ok = await self.send_json({
            "type": "ready", "proto": PROTO, "codec": "opus", "sample_rate": codec.SR, "frame_ms": 10,
            "session_id": self.sid, "voice_id": c.voice_id, "resumed": resumed, "engine": "rvc",
            "engine_sample_rate": self.sess.sr, "chunk_seconds": self.sess.chunk_seconds,
            "chunk_samples": self.sess.block, "lookahead_ms": self.sess.lookahead_ms,
            "seconds_used": round(self.used, 2), "seconds_allowed": round(self.allowed, 2),
            "seconds_left": round(self.allowed - self.used, 2), "max_backlog": self.max_backlog,
            "gpu": self.gpu_name, "active_sessions": self.state["active"],
            "pitch": {"target_f0": self.sess.target_f0, "locked": self.sess.locked, "pitch_shift": self.sess.key},
            "level": ({"target_lufs": self.leveler.target, "ceiling_dbtp": -1.0,
                       "delay_ms": round(self.leveler.delay_ms, 1)} if self.leveler else None)})
        if not ok:
            raise WebSocketDisconnect()
        log("live_ready", session=self.sid, user=c.user_id, voice=c.voice_id, resumed=resumed, gen=self.gen,
            seconds_used=round(self.used, 1), allowed=self.allowed, active=self.state["active"],
            chunk_s=self.sess.chunk_seconds, src_f0=bool(opts.get("src_f0")))

    # ---------------- stream ----------------
    async def stream(self):
        q: asyncio.Queue = asyncio.Queue()
        ws = self.ws

        async def reader():
            try:
                while True:
                    m = await ws.receive()
                    if m["type"] == "websocket.disconnect":
                        break
                    b = m.get("bytes")
                    if b:
                        if len(b) < IN_HDR.size:
                            continue
                        seq, ct = IN_HDR.unpack_from(b)
                        t_in = time.perf_counter()
                        self.last_audio = time.time()
                        if seq == PREFILL_SEQ:
                            pcm = np.frombuffer(b, dtype="<i2", offset=IN_HDR.size).astype(np.float32) / 32768.0
                            q.put_nowait(("prefill", pcm[-int(3 * self.sess.sr):]))
                            continue
                        self.rechunk.push(self.up_dec.decode(b[IN_HDR.size:]))
                        q.put_nowait((seq, ct, self.rechunk.take(), t_in))
                    elif m.get("text"):
                        try:
                            msg = json.loads(m["text"])
                        except Exception:
                            continue
                        if msg.get("type") == "stop":
                            self.client_stopped = True
                            break
                        if msg.get("type") == "ping":
                            await self.send_json({"type": "pong", "t": msg.get("t"), "server_time": time.time()})
            except Exception:
                pass
            finally:
                q.put_nowait(None)

        async def worker():
            lv_info, lv_last, usage_last = {}, 0.0, 0.0
            while True:
                item = await q.get()
                if item is None or self.stop_reason:
                    return
                if item[0] == "prefill":
                    pf = getattr(self.sess, "prefill", None)
                    r = await asyncio.to_thread(pf, item[1]) if pf else {}
                    await self.send_json({"type": "prefilled", **r})
                    continue
                seq, ct, pcm, t_recv = item
                # metering: every chunk received counts its length; stop exactly at the allowance
                self.used += self.sess.chunk_seconds
                self.chunks += 1
                drop = q.qsize() >= self.max_backlog
                out, info = await asyncio.to_thread(self.sess.process, pcm, drop)
                if self.leveler is not None:
                    out, lv_info = self.leveler.process(out, speech=not info["gated"] and not info["dropped"])
                now = time.perf_counter()
                if self.leveler is not None and now - lv_last > 1.0:
                    lv_last = now
                    await self.send_json({"type": "level", **lv_info})
                if now - usage_last > USAGE_MSG_EVERY_S:
                    usage_last = now
                    await self.send_json({"type": "usage", "seconds_used": round(self.used, 1),
                                          "seconds_left": round(max(0.0, self.allowed - self.used), 1)})
                for ev in info.get("events") or []:
                    await self.send_json({**ev, "seq": seq})
                if info["gated"] and not drop and self.gpu_ms and q.qsize() == 0:
                    wait = float(np.mean(self.gpu_ms[-20:])) / 1000 - (time.perf_counter() - t_recv)
                    if wait > 0:
                        await asyncio.sleep(wait)
                flags = (1 if info["dropped"] else 0) | (2 if info["gated"] else 0)
                body = self.down_enc.encode(self.down_rs(out))
                t_out = time.perf_counter()
                payload = OUT_HDR.pack(seq, ct, info["gpu_ms"], (t_out - t_recv) * 1000, flags,
                                       float(info.get("rms_db", 0.0)), float(info.get("gate_db", -200.0)),
                                       t_recv - self.t0, t_out - self.t0) + body
                try:
                    await ws.send_bytes(payload)
                except Exception:
                    return
                self.dropped += int(info["dropped"])
                self.gated += int(info["gated"])
                if info["gpu_ms"]:
                    self.gpu_ms.append(info["gpu_ms"])
                    if len(self.gpu_ms) > 400:
                        del self.gpu_ms[:200]
                if self.used >= self.allowed - 1e-6:
                    lim = self.allowed >= self.s.max_session_s - 1e-6
                    self.stop_reason = "max_length" if lim else "out_of_minutes"
                    await self.fail(ApiError("MAX_SESSION_LENGTH" if lim else "OUT_OF_MINUTES",
                                             seconds_used=round(self.used, 2), seconds_allowed=self.allowed))
                    return

        async def ticker():
            last_report = time.time()
            while True:
                await asyncio.sleep(CHECK_EVERY_S)
                if self.stop_reason or self.client_stopped:
                    return
                now = time.time()
                why = None
                if now - last_report >= self.s.report_every_s:
                    last_report = now
                    why = await asyncio.to_thread(self.ledger.progress, self.sid, self.gen, self.used, self.chunks,
                                                  self.dropped)
                else:
                    why = await asyncio.to_thread(self.ledger.check, self.sid, self.gen)
                if why is None and now - self.last_audio > IDLE_S:
                    why = "IDLE_TIMEOUT"
                if why:
                    self.stop_reason = why.lower()
                    await self.fail(ApiError(why))
                    return

        tasks = [asyncio.create_task(reader()), asyncio.create_task(worker()), asyncio.create_task(ticker())]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if tasks[0] in done:              # client gone or "stop": let the worker finish what is queued
            try:
                await asyncio.wait_for(tasks[1], timeout=2.0)
            except Exception:
                pass
        for t in tasks:
            t.cancel()

    async def finish(self):
        """Runs when the connection ends for any reason. The ledger update is done synchronously (a few ms) so it
        also completes when the server cancels this task (client vanished, container stopping)."""
        ended = self.finish_ledger()
        if ended == "paused":
            try:
                asyncio.get_running_loop().create_task(self._end_if_not_resumed())   # housekeeping is the backup
            except RuntimeError:
                pass
        if self.client_stopped:
            await self.send_json({"type": "ended", "reason": "client_stop", "seconds_used": round(self.used, 2)})
        try:
            await self.ws.close()
        except Exception:
            pass

    def finish_ledger(self) -> str:
        if self.counted:
            self.state["active"] -= 1
            self.counted = False
        g = np.array(self.gpu_ms or [0.0])
        summary = {"gpu_ms_avg": round(float(g.mean()), 1), "gpu_ms_p95": round(float(np.percentile(g, 95)), 1),
                   "gated_chunks": self.gated}
        what = "none"
        try:
            if self.stop_reason in ("session_replaced", "session_ended"):
                what = "not_ours"                    # someone else owns / ended the ledger entry
            elif self.client_stopped or self.stop_reason:
                reason = self.stop_reason or "client_stop"
                self.ledger.end(self.sid, self.gen, reason, self.used, summary)
                what = "ended"
            else:                                    # network drop: keep the session open for a resume
                self.ledger.pause(self.sid, self.gen, self.used, self.chunks, self.dropped)
                what = "paused"
        except Exception as ex:
            log("ledger_update_failed", level="error", session=self.sid, error=type(ex).__name__)
        log("live_closed", session=self.sid, outcome=what, reason=self.stop_reason or ("client_stop" if
            self.client_stopped else "disconnected"), seconds_used=round(self.used, 1), chunks=self.chunks,
            dropped=self.dropped, gpu_ms_avg=summary["gpu_ms_avg"], gpu_ms_p95=summary["gpu_ms_p95"],
            active=self.state["active"])
        return what

    async def _end_if_not_resumed(self):
        await asyncio.sleep(self.s.resume_grace_s + 1)
        try:
            st = await asyncio.to_thread(self.ledger.sessions.get, self.sid)
            if st and st["status"] == "paused" and int(st["gen"]) == int(self.gen):
                await asyncio.to_thread(self.ledger.end, self.sid, self.gen, "disconnected")
        except Exception as ex:
            log("resume_check_failed", level="warning", error=type(ex).__name__)
