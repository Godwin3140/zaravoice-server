"""The HTTP API (CPU container; never wakes a GPU). Full documentation with examples: docs/API.md.

  GET    /v1/health                      monitoring, no token, no secrets
  GET    /v1/voices                      presets + this user's voices          token act=voice_read
  POST   /v1/voices                      upload/record a sample -> new voice    token act=voice_upload (vid = new id)
  GET    /v1/voices/{voice_id}           status / progress of one voice        token act=voice_read or voice_upload
  DELETE /v1/voices/{voice_id}           delete model AND sample               token act=voice_delete
  GET    /v1/usage?from=&to=&user_id=    finished + running sessions           token act=usage_read (website server)

Every token: Authorization: Bearer <token>   (or ?token=<token>).
"""
from __future__ import annotations

import os
import tempfile
import time
from typing import Callable, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from server import audio_io
from server.auth import AuthError, Claims, require, verify
from server.errors import ApiError
from server.log import log
from server.worker import progress_key

VERSION = "1.0.0"


def token_from(request: Request) -> Optional[str]:
    a = request.headers.get("authorization", "")
    if a.lower().startswith("bearer "):
        return a[7:].strip()
    return request.query_params.get("token")


def create_api(store, kvs: dict, settings, outbox, ledger, spawn_training: Callable,
               info: Optional[Callable] = None) -> FastAPI:
    app = FastAPI(title="ZaraVoice API", version=VERSION, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(ApiError)
    async def _api_error(_, ex: ApiError):
        return JSONResponse(ex.body(), status_code=ex.http_status)

    @app.exception_handler(AuthError)
    async def _auth_error(_, ex: AuthError):
        e = ApiError(ex.code, ex.message)
        return JSONResponse(e.body(), status_code=e.http_status)

    @app.exception_handler(Exception)
    async def _other(_, ex: Exception):
        log("api_error", level="error", error=type(ex).__name__)
        e = ApiError("INTERNAL")
        return JSONResponse(e.body(), status_code=500)

    def auth(request: Request) -> Claims:
        return verify(token_from(request), settings.secrets, settings.audience, settings.token_max_ttl_s,
                      settings.clock_skew_s)

    def with_progress(uid: str, meta: dict) -> dict:
        out = store.public(meta)
        if meta.get("status") in ("queued", "processing"):
            p = kvs["progress"].get(progress_key(uid, meta["voice_id"]))
            if p and p.get("status") in ("ready", "failed"):
                # the trainer has written the final meta.json from another container: this container's
                # view of the volume is stale until it reloads (otherwise model/restored/... are missing)
                store.reload()
                fresh = store.get_voice(uid, meta["voice_id"], reload=False)
                if fresh and fresh.get("status") not in ("queued", "processing"):
                    return store.public(fresh)
            if p:
                for k in ("status", "stage", "progress", "error", "step", "of_steps"):
                    if k in p:
                        out[k] = p[k]
        return out

    # ---------------- health ----------------
    @app.get("/v1/health")
    def health():
        st = {}
        try:
            st["live_sessions"] = len(ledger.active())
            st["outbox"] = outbox.stats() if outbox.enabled else {"disabled": True}
            st["voices_in_progress"] = sum(1 for _, p in kvs["progress"].items()
                                           if p.get("status") in ("queued", "processing"))
        except Exception as ex:
            st["error"] = type(ex).__name__
        return {"ok": True, "service": "zaravoice", "version": VERSION, "time": time.time(),
                "settings": settings.public(), "stats": st, **(info() if info else {})}

    # ---------------- voices ----------------
    @app.get("/v1/voices")
    def list_voices(request: Request):
        c = auth(request)
        require(c, "voice_read")
        voices = [with_progress(c.user_id, m) for m in store.list_voices(c.user_id)]
        presets = [store.public(m) for m in store.presets()]
        return {"user_id": c.user_id, "presets": presets, "voices": voices}

    @app.get("/v1/voices/{voice_id}")
    def get_voice(voice_id: str, request: Request):
        c = auth(request)
        require(c, "voice_read", "voice_upload", voice_id=voice_id)
        m = store.get_voice(c.user_id, voice_id)
        if m is None:
            p = kvs["progress"].get(progress_key(c.user_id, voice_id))
            if p and p.get("status") == "rejected":      # no voice was made; say why
                return {"voice_id": voice_id, "kind": "custom", **{k: p[k] for k in
                        ("status", "stage", "progress", "error", "quality", "quality_after_restore") if k in p}}
            if store.is_preset(voice_id):
                return next(store.public(m) for m in store.presets() if m["voice_id"] == voice_id)
            raise ApiError("VOICE_NOT_FOUND")
        return with_progress(c.user_id, m)

    @app.delete("/v1/voices/{voice_id}")
    def delete_voice(voice_id: str, request: Request):
        c = auth(request)
        require(c, "voice_delete", voice_id=voice_id)
        if store.is_preset(voice_id):
            raise ApiError("FORBIDDEN", "preset voices cannot be deleted")
        key = progress_key(c.user_id, voice_id)
        p = kvs["progress"].get(key) or {}
        if p.get("status") in ("queued", "processing"):
            kvs["progress"].put(key, {**p, "cancelled": True})     # the worker stops and cleans up
        found = store.delete_voice(c.user_id, voice_id)
        if not found and not p:
            raise ApiError("VOICE_NOT_FOUND")
        if not p.get("status") in ("queued", "processing"):
            kvs["progress"].pop(key)
        log("voice_deleted", user=c.user_id, voice=voice_id)
        return {"deleted": True, "voice_id": voice_id, "sample_deleted": True, "model_deleted": True}

    @app.post("/v1/voices", status_code=202)
    async def create_voice(request: Request):
        t_request = time.time()
        c = auth(request)
        require(c, "voice_upload")
        uid, vid = c.user_id, c.voice_id
        if store.is_preset(vid):
            raise ApiError("VOICE_EXISTS", "this id is used by a preset voice")
        old = store.get_voice(uid, vid)
        if old is not None:
            raise ApiError("VOICE_EXISTS", tip="Use a new voice id for each upload.")
        if store.count_voices(uid) >= settings.max_voices_per_user:
            raise ApiError("VOICE_LIMIT", f"at most {settings.max_voices_per_user} voices per user")
        day = time.strftime("%Y-%m-%d", time.gmtime())
        lim_key = f"train/{uid}/{day}"
        if int(kvs["limits"].get(lim_key, 0)) >= settings.max_trainings_per_day:
            raise ApiError("TRAINING_LIMIT")

        source = (request.query_params.get("source") or request.headers.get("x-zaravoice-source") or "upload")
        source = source if source in ("upload", "recording") else "upload"
        max_bytes = int(settings.max_upload_mb * 1024 * 1024)
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_bytes + 64 * 1024:
            raise ApiError("FILE_TOO_LARGE", f"the limit is {int(settings.max_upload_mb)} MB")
        ctype = request.headers.get("content-type", "")
        fd, tmp = tempfile.mkstemp(suffix=".upload")
        size = 0
        try:
            with os.fdopen(fd, "wb") as f:
                if ctype.startswith("multipart/form-data"):
                    form = await request.form(max_files=1, max_fields=10)
                    up = form.get("file")
                    if up is None or not hasattr(up, "read"):
                        raise ApiError("BAD_REQUEST", "multipart upload needs a 'file' field")
                    if form.get("source") in ("upload", "recording"):
                        source = form.get("source")
                    while True:
                        b = await up.read(1 << 20)
                        if not b:
                            break
                        size += len(b)
                        if size > max_bytes:
                            raise ApiError("FILE_TOO_LARGE", f"the limit is {int(settings.max_upload_mb)} MB")
                        f.write(b)
                else:
                    async for b in request.stream():
                        size += len(b)
                        if size > max_bytes:
                            raise ApiError("FILE_TOO_LARGE", f"the limit is {int(settings.max_upload_mb)} MB")
                        f.write(b)
            if size == 0:
                raise ApiError("BAD_REQUEST", "empty upload")
            t = time.time()
            try:
                x = audio_io.decode_file(tmp)
            except ValueError as ex:
                raise ApiError("UNREADABLE_FILE", str(ex))
            decode_s = round(time.time() - t, 2)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

        from server.quality import check
        sr = audio_io.SR
        t = time.time()
        q = check(x, sr)
        d = audio_io.decide(q)
        check_s = round(time.time() - t, 2)
        if d["action"] == "reject":
            log("upload_rejected", user=uid, voice=vid, reason=d["reason"], score=q.get("score"))
            raise ApiError("SAMPLE_REJECTED", d["message"], tip=d["tip"], reason=d["reason"],
                           quality=_q(q))
        train, info = audio_io.clean_sample(x, sr)
        now = time.time()
        meta = {"voice_id": vid, "kind": "custom", "status": "processing", "stage": "queued", "progress": 0,
                "created_at": now, "source": source, "quality": _q(q), "restored": False,
                "sample": {"original_s": info["original_s"], "speech_s": info["speech_s"], "used_s": info["used_s"],
                           "bytes_uploaded": size, "stored": "sample.flac"},
                "decision": d["action"], "error": None,
                "timings": {"decode_s": decode_s, "check_s": check_s}}
        store.save_sample(uid, vid, audio_io.to_flac(x, sr))     # kept for re-training until the voice is deleted
        store.save_meta(uid, vid, meta)                           # commits the volume
        kvs["progress"].put(progress_key(uid, vid), {"status": "processing", "stage": "queued", "progress": 0,
                                                     "updated_at": now})
        kvs["limits"].put(lim_key, int(kvs["limits"].get(lim_key, 0)) + 1)
        spawn_training(uid, vid, audio_io.to_flac(train, sr), d, t_request)
        log("voice_queued", user=uid, voice=vid, action=d["action"], score=q.get("score"), bytes=size,
            speech_s=info["speech_s"], decode_s=decode_s)
        return {"voice": store.public(meta), "poll": f"/v1/voices/{vid}", "expected_seconds": 45 if
                d["action"] == "train" else 60}

    # ---------------- usage (website reconciliation) ----------------
    @app.get("/v1/usage")
    def usage(request: Request):
        c = auth(request)
        require(c, "usage_read")
        q = request.query_params
        today = time.strftime("%Y-%m-%d", time.gmtime())
        d_from, d_to = q.get("from") or today, q.get("to") or today
        for d in (d_from, d_to):
            try:
                time.strptime(d, "%Y-%m-%d")
            except ValueError:
                raise ApiError("BAD_REQUEST", "from / to must be YYYY-MM-DD (UTC)")
        uid = q.get("user_id") or None
        done = store.usage(d_from, d_to, uid)
        running = [{k: st.get(k) for k in ("session_id", "user_id", "voice_id", "seconds_used", "seconds_allowed",
                                           "started_at", "status", "reconnects")}
                   for st in ledger.active() if uid is None or st["user_id"] == uid]
        total = round(sum(float(r.get("seconds_used") or 0) for r in done), 2)
        return {"from": d_from, "to": d_to, "user_id": uid, "sessions": done, "running": running,
                "total_seconds_finished": total}

    return app


def _q(q: dict) -> dict:
    """The quality result as shown to clients."""
    return {k: q.get(k) for k in ("score", "verdict", "label", "tip", "problems", "metrics")}
