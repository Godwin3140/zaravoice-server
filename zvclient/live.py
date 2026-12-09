"""Reference client for the live WebSocket (protocol 3). Used by `zv client live`, the end-to-end test and the
capacity test. The desktop app implements the same steps (docs/API.md, "Live sessions").

stream_file(): sends a WAV file in real time (0.25 s chunks of Opus, 10 ms frames), receives the converted voice,
measures per-chunk round trip / server time / GPU time, and returns the converted audio + numbers.
"""
from __future__ import annotations

import asyncio
import json
import struct
import time

import numpy as np

IN_HDR = struct.Struct("<Id")
OUT_HDR = struct.Struct("<IdffBffdd")
SR = 48000


def ws_url(live_url: str) -> str:
    return live_url.rstrip("/").replace("https://", "wss://").replace("http://", "ws://") + "/v1/live"


def load_48k(path: str, seconds: float = None) -> np.ndarray:
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    if seconds:
        reps = int(np.ceil(seconds * SR / len(x)))
        x = np.tile(x, reps)[: int(seconds * SR)]
    return x


class LiveError(Exception):
    def __init__(self, msg: dict):
        super().__init__(f"{msg.get('code')}: {msg.get('message')}")
        self.code = msg.get("code")
        self.msg = msg


async def stream_file(live_url: str, token: str, audio48: np.ndarray, chunk: float = 0.25, src_f0: float = None,
                      open_timeout: float = 300, stop_at_end: bool = True, cut_after_s: float = None,
                      realtime: bool = True, up_kbps: int = 24) -> dict:
    """Stream audio; returns {"ready", "events", "chunks": [...], "out": float32 48 kHz, "error", ...}.
    cut_after_s: drop the connection (no stop message) after this many seconds - to test resume."""
    import websockets
    from server import codec

    t_conn = time.time()
    ws = await websockets.connect(ws_url(live_url), max_size=None, open_timeout=open_timeout, ping_interval=20,
                                  ping_timeout=60, compression=None)
    connect_s = time.time() - t_conn
    start = {"type": "start", "proto": 3, "codec": "opus", "chunk_seconds": chunk, "token": token}
    if src_f0:
        start["src_f0"] = src_f0
    await ws.send(json.dumps(start))
    first = json.loads(await asyncio.wait_for(ws.recv(), timeout=open_timeout))
    ready_s = time.time() - t_conn
    if first.get("type") != "ready":
        await ws.close()
        raise LiveError(first)
    enc, dec = codec.Encoder(up_kbps * 1000), codec.Decoder()
    n = int(round(chunk * SR))
    k = len(audio48) // n
    sent_t, rows, outs, events = {}, [], {}, []
    res = {"ready": first, "connect_s": round(connect_s, 2), "ready_s": round(ready_s, 2), "error": None,
           "ended": None}

    async def sender():
        t0 = time.perf_counter()
        for i in range(k):
            if cut_after_s is not None and i * chunk >= cut_after_s:
                return "cut"
            if realtime:
                d = t0 + i * chunk - time.perf_counter()
                if d > 0:
                    await asyncio.sleep(d)
            sent_t[i] = time.perf_counter()
            try:
                await ws.send(IN_HDR.pack(i, time.time()) + enc.encode(audio48[i * n:(i + 1) * n]))
            except Exception:
                return "closed"
        await asyncio.sleep(1.0)
        return "done"

    async def receiver():
        while True:
            try:
                m = await ws.recv()
            except Exception:
                return
            if isinstance(m, (bytes, bytearray)):
                seq, ct, gpu_ms, srv_ms, flags, rms, gate, tin, tout = OUT_HDR.unpack_from(m)
                pcm = dec.decode(bytes(m[OUT_HDR.size:]))
                outs[seq] = pcm
                rt = (time.perf_counter() - sent_t.get(seq, time.perf_counter())) * 1000
                rows.append({"seq": seq, "rtt_ms": round(rt, 1), "server_ms": round(srv_ms, 1),
                             "gpu_ms": round(gpu_ms, 1), "dropped": bool(flags & 1), "gated": bool(flags & 2)})
            else:
                ev = json.loads(m)
                events.append(ev)
                if ev.get("type") == "error":
                    res["error"] = ev
                if ev.get("type") == "ended":
                    res["ended"] = ev
                    return

    rt = asyncio.create_task(receiver())
    how = await sender()
    if how == "cut":                     # simulate a network drop: no "stop", no closing handshake
        try:
            ws.transport.abort()
        except Exception:
            pass
        rt.cancel()
    else:
        if stop_at_end and how == "done":
            try:
                await ws.send(json.dumps({"type": "stop"}))
            except Exception:
                pass
        try:
            await asyncio.wait_for(rt, timeout=10)
        except Exception:
            rt.cancel()
        try:
            await ws.close()
        except Exception:
            pass
    out = np.concatenate([outs[i] for i in sorted(outs)]) if outs else np.zeros(0, np.float32)
    res.update(events=events, chunks=rows, out=out, sent=len(sent_t), received=len(rows), how=how)
    return res


def summarize(rows: list, chunk: float = 0.25) -> dict:
    if not rows:
        return {"received": 0}
    a = lambda k: np.array([r[k] for r in rows], float)
    rtt, srv, gpu = a("rtt_ms"), a("server_ms"), a("gpu_ms")
    g = gpu[gpu > 0] if (gpu > 0).any() else gpu
    return {"received": len(rows), "rtt_ms_median": round(float(np.median(rtt)), 1),
            "rtt_ms_p95": round(float(np.percentile(rtt, 95)), 1), "server_ms_median": round(float(np.median(srv)), 1),
            "server_ms_p95": round(float(np.percentile(srv, 95)), 1), "gpu_ms_median": round(float(np.median(g)), 1),
            "dropped": int(sum(r["dropped"] for r in rows)), "gated": int(sum(r["gated"] for r in rows))}
