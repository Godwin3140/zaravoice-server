"""Capacity test: N simultaneous live sessions on one container (run from a Modal CPU machine in the same region,
modal_app.loadtest, so the laptop's connection is not what is measured)."""
from __future__ import annotations

import asyncio
import time
import uuid

import numpy as np

from server.auth import make_token
from zvclient.live import load_48k, stream_file, summarize


async def one(url, secret, aud, voice, seconds, chunk, audio, i):
    sid = f"load-{uuid.uuid4().hex[:12]}"
    tok = make_token(secret, aud, f"loadtest-{i}", "live", voice, sid, max_seconds=seconds + 30)
    try:
        r = await stream_file(url, tok, audio, chunk=chunk, src_f0=200.0)
        s = summarize(r["chunks"], chunk)
        s.update(sent=r["sent"], error=(r["error"] or {}).get("code"), gpu=r["ready"].get("gpu"),
                 container=None, active_at_start=r["ready"].get("active_sessions"))
        return s
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {str(ex)[:120]}"}


async def run_steps(url, secret, aud, voice, streams, seconds, chunk, wav) -> list:
    audio = load_48k(wav, seconds)
    out = []
    for n in streams:
        t = time.time()
        rs = await asyncio.gather(*[one(url, secret, aud, voice, seconds, chunk, audio, i) for i in range(n)])
        ok = [r for r in rs if not r.get("error") and r.get("received")]
        exp = int(seconds / chunk)
        step = {"streams": n, "ok_sessions": len(ok), "errors": [r.get("error") for r in rs if r.get("error")],
                "gpu": next((r.get("gpu") for r in ok), None), "wall_s": round(time.time() - t, 1)}
        if ok:
            step.update({
                "received_pct": round(100 * np.mean([r["received"] / max(1, r["sent"]) for r in ok]), 1),
                "dropped_pct": round(100 * sum(r["dropped"] for r in ok) / max(1, sum(r["received"] for r in ok)), 2),
                "server_ms_median": round(float(np.median([r["server_ms_median"] for r in ok])), 1),
                "server_ms_p95_worst": max(r["server_ms_p95"] for r in ok),
                "rtt_ms_median": round(float(np.median([r["rtt_ms_median"] for r in ok])), 1),
                "rtt_ms_p95_worst": max(r["rtt_ms_p95"] for r in ok),
                "gpu_ms_median": round(float(np.median([r["gpu_ms_median"] for r in ok])), 1)})
            gpu_load = step["gpu_ms_median"] * n / (chunk * 1000)
            step["gpu_busy_pct"] = round(100 * gpu_load, 0)
            step["keeps_up"] = bool(len(ok) == n and step["dropped_pct"] < 1.0 and step["server_ms_p95_worst"] < 250)
        else:
            step["keeps_up"] = False
        print(step, flush=True)
        out.append(step)
        await asyncio.sleep(3)
    return out
