"""End-to-end test against STAGING with the real API and test tokens (`.\\zv e2e staging`).

Steps (each timed; results/e2e_staging_<time>.json):
  1  API health (CPU container wake-up)
  2  clean upload -> quality check -> quick RVC training -> ready (trainer asleep at the start = cold)
  3  noisy/echoey upload -> restoration -> check again -> training -> ready (or rejected with a reason)
  4  too-short upload -> rejected at once with reason + tip, no voice made
  5  live session with the new voice over Opus from this laptop: wake-up, delay, network round trip to Europe
  6  network drop after 10 s + reconnect with the same session id -> resumed, not charged twice
  7  session with 5 s left -> OUT_OF_MINUTES at 5 s
  8  another user tries the voice -> VOICE_NOT_FOUND; unsigned token -> BAD_TOKEN
  9  usage callbacks at the fake website: signature ok, no double counting, seconds match; /v1/usage agrees
  10 delete the voices -> model and sample gone
  11 cold wake-up of the live server from zero (snapshot restore)
"""
from __future__ import annotations

import asyncio
import io
import json
import time
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np


def _get(url, method="GET", timeout=60):
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def noisy_room(path: Path) -> bytes:
    """The clean test sample with room echo (RT60 0.5 s) and fan-like noise at 12 dB SNR (made here, no
    third-party noise recordings)."""
    import soundfile as sf
    from scipy.signal import butter, fftconvolve, sosfilt
    from server import audio_io
    sr = 48000
    x = audio_io.decode_file(str(path))
    rng = np.random.default_rng(7)
    t = np.arange(int(0.6 * sr)) / sr
    ir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / 0.5)
    ir[0] = 1.0
    y = fftconvolve(x, ir)[: len(x)]
    y = y / np.abs(y).max() * 0.5
    n = sosfilt(butter(2, 2000, "low", fs=sr, output="sos"), rng.standard_normal(len(y)))
    act = y[np.abs(y) > 0.02]
    y = y + n * (np.sqrt(np.mean(act ** 2)) / np.sqrt(np.mean(n ** 2))) * 10 ** (-12 / 20)
    b = io.BytesIO()
    sf.write(b, (y / np.abs(y).max() * 0.8).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def run(a, ROOT: Path, load, save, api_for):
    from zvclient.live import LiveError, load_48k, stream_file, summarize
    api, cfg = api_for("staging")
    fake = cfg.get("fakesite")
    if not fake:
        raise SystemExit("Deploy the fake website first:  .\\zv fakesite deploy")
    live_url = cfg["urls"]["live"]
    data = ROOT / "tests" / "data"
    R = {"started": datetime.now().isoformat(timespec="seconds"), "steps": {}, "ok": {}}
    run_id = uuid.uuid4().hex[:6]
    user, other = f"e2e-{run_id}", f"e2e-other-{run_id}"

    def step(name, **kv):
        R["steps"].setdefault(name, {}).update(kv)
        print(f"[{name}] " + ", ".join(f"{k}={v}" for k, v in kv.items() if not isinstance(v, (dict, list))),
              flush=True)

    def check(name, cond, detail=""):
        R["ok"][name] = bool(cond)
        print(f"   {'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)

    _get(fake + "/reset", "POST")

    # 1 health
    t = time.time()
    st, h = api.health()
    step("1_health", http=st, seconds=round(time.time() - t, 2), live_url=h.get("live_url"))
    check("health ok", st == 200 and h.get("ok"))
    check("health has no secrets", cfg["settings"]["ZV_SHARED_SECRET"] not in json.dumps(h))

    # 2 clean upload -> ready
    v_clean = "v_clean_" + run_id
    t0 = time.time()
    st, j = api.upload(user, v_clean, (data / "up3752_20s.wav").read_bytes(), source="recording")
    up_s = time.time() - t0
    stages = []
    v = api.wait_ready(user, v_clean, timeout=400, on_progress=lambda s, v: stages.append(
        (s, v.get("stage"), v.get("progress"))) or print(f"     {s:5.1f}s {v.get('stage')} {v.get('progress')}%"))
    step("2_clean_upload", http=st, upload_request_s=round(up_s, 1), upload_to_ready_s=round(time.time() - t0, 1),
         status=v.get("status"), quality=(j.get("voice") or {}).get("quality", {}).get("label"),
         server_timings=v.get("timings"), stages=stages)
    check("clean sample -> ready", v.get("status") == "ready")

    # 3 noisy upload -> restored -> ready (or rejected with a reason)
    if not a.skip_noisy:
        v_noisy = "v_noisy_" + run_id
        t0 = time.time()
        st, j = api.upload(user, v_noisy, noisy_room(data / "up3752_20s.wav"))
        stages = []
        v = api.wait_ready(user, v_noisy, timeout=400, on_progress=lambda s, v: stages.append(
            (s, v.get("stage"), v.get("progress"))) or print(f"     {s:5.1f}s {v.get('stage')} {v.get('progress')}%"))
        step("3_noisy_upload", http=st, upload_to_ready_s=round(time.time() - t0, 1), status=v.get("status"),
             quality_before=(j.get("voice") or {}).get("quality", {}).get("label"),
             score_before=(j.get("voice") or {}).get("quality", {}).get("score"),
             quality_after=(v.get("quality_after_restore") or {}).get("label"),
             score_after=(v.get("quality_after_restore") or {}).get("score"), restored=v.get("restored"),
             server_timings=v.get("timings"), error=v.get("error"), stages=stages)
        check("noisy sample restored -> ready (or clear rejection)",
              (v.get("status") == "ready" and v.get("restored")) or
              (v.get("status") == "rejected" and (v.get("error") or {}).get("tip")))

    # 4 too short
    import soundfile as sf
    from server import audio_io
    x = audio_io.decode_file(str(data / "up3752_20s.wav"))[: 5 * 48000]
    b = io.BytesIO()
    sf.write(b, x, 48000, format="WAV")
    t0 = time.time()
    st, j = api.upload(user, "v_short_" + run_id, b.getvalue())
    e = j.get("error", {})
    step("4_short_upload", http=st, seconds=round(time.time() - t0, 1), reason=e.get("reason"), tip=e.get("tip"))
    check("too short -> rejected with reason + tip", st == 422 and e.get("reason") == "TOO_SHORT" and e.get("tip"))
    st, _ = api.voice(user, "v_short_" + run_id)
    check("rejected sample left no voice", st == 404)

    # 5 live session, 40 s, from this laptop
    audio = load_48k(str(data / "speech_60s.wav"), 40)
    sid_main = "e2e-main-" + run_id
    tok = api.token(user, "live", v_clean, sid_main, 600)
    r = asyncio.run(stream_file(live_url, tok, audio, src_f0=218.0))
    s = summarize(r["chunks"])
    net = [c["rtt_ms"] - c["server_ms"] for c in r["chunks"]]
    s["network_rtt_ms_median"] = round(float(np.median(net)), 1) if net else None
    s["network_rtt_ms_p10_p90"] = [round(float(np.percentile(net, q)), 1) for q in (10, 90)] if net else None
    step("5_live", connect_s=r["connect_s"], ready_s=r["ready_s"], gpu=r["ready"].get("gpu"),
         resumed=r["ready"].get("resumed"), ended=r["ended"], **s)
    sf.write(ROOT / "results" / f"e2e_{run_id}_live_out.wav", r["out"], 48000)
    check("live: every chunk answered", s.get("received", 0) >= r["sent"] - 1, f"{s.get('received')}/{r['sent']}")
    check("live: ended by client stop, 40 s metered", r["ended"] and abs(r["ended"]["seconds_used"] - 40) < 0.6)

    # 6 drop + resume
    sid_res = "e2e-resume-" + run_id
    tok = api.token(user, "live", v_clean, sid_res, 600)
    a1 = asyncio.run(stream_file(live_url, tok, audio[: 20 * 48000], cut_after_s=10, src_f0=218.0))
    time.sleep(3)
    t0 = time.time()
    a2 = asyncio.run(stream_file(live_url, tok, audio[: 10 * 48000], src_f0=218.0))
    step("6_resume", first_sent=a1["sent"], resumed=a2["ready"].get("resumed"),
         used_at_resume=a2["ready"].get("seconds_used"), reconnect_ready_s=a2["ready_s"],
         ended=a2["ended"])
    check("resume: same session continued", a2["ready"].get("resumed") is True and
          abs(a2["ready"].get("seconds_used", 0) - 10) <= 0.6)
    check("resume: total 20 s, not charged twice", a2["ended"] and abs(a2["ended"]["seconds_used"] - 20) <= 0.6)

    # 7 out of minutes
    sid_oom = "e2e-oom-" + run_id
    tok = api.token(user, "live", v_clean, sid_oom, 5)
    o = asyncio.run(stream_file(live_url, tok, audio[: 15 * 48000], src_f0=218.0))
    step("7_out_of_minutes", error=(o["error"] or {}).get("code"), received=len(o["chunks"]))
    check("out of minutes stops the session at 5 s", (o["error"] or {}).get("code") == "OUT_OF_MINUTES" and
          len(o["chunks"]) <= 21)

    # 8 ownership + bad token
    codes = {}
    for name, t in (("other_user", api.token(other, "live", v_clean, "e2e-x-" + run_id, 60)),
                    ("unsigned", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ4In0.AAAA")):
        try:
            asyncio.run(stream_file(live_url, t, audio[: 48000]))
            codes[name] = "accepted!"
        except LiveError as ex:
            codes[name] = ex.code
    st_o, _ = api.voice(other, v_clean)
    step("8_security", **codes, other_user_status_http=st_o)
    check("another user cannot use the voice", codes["other_user"] == "VOICE_NOT_FOUND" and st_o == 404)
    check("unsigned token refused", codes["unsigned"] == "BAD_TOKEN")

    # 9 usage callbacks
    time.sleep(8)
    deadline = time.time() + 120
    while True:
        sess = _get(fake + "/sessions")
        want = {sid_main, sid_res, sid_oom}
        if all(sess.get(x, {}).get("ended") for x in want) or time.time() > deadline:
            break
        time.sleep(5)
    ev = _get(fake + "/events")
    billed = {k: v["seconds_billed"] for k, v in sess.items()}
    step("9_callbacks", billed=billed, events=len(ev["events"]), bad_signatures=ev["rejected"],
         duplicates=ev["duplicates"],
         types={k: [e["type"] for e in ev["events"] if e.get("session_id") == k] for k in want})
    check("callbacks: main session billed 40 s", abs(billed.get(sid_main, 0) - 40) <= 0.6)
    check("callbacks: resumed session billed 20 s once", abs(billed.get(sid_res, 0) - 20) <= 0.6)
    check("callbacks: out-of-minutes session billed 5 s", abs(billed.get(sid_oom, 0) - 5) <= 0.01)
    check("callbacks: all signed correctly", ev["rejected"] == 0)
    progress_main = [e for e in ev["events"] if e.get("session_id") == sid_main and e["type"] == "session.progress"]
    check("callbacks: progress reported during the 40 s session", len(progress_main) >= 1)
    day = time.strftime("%Y-%m-%d", time.gmtime())
    st, u = api.usage(day, day, user)
    mine = {x["session_id"]: x["seconds_used"] for x in u.get("sessions", [])}
    step("9b_usage_endpoint", sessions=mine)
    check("usage endpoint agrees with callbacks", all(abs(mine.get(k, -1) - billed.get(k, -2)) < 0.01 for k in want))

    # 10 delete
    for vid in [v_clean] + ([] if a.skip_noisy else [v_noisy]):
        st, j = api.delete(user, vid)
        st2, _ = api.voice(user, vid)
        check(f"delete {vid}: gone", st == 200 and st2 == 404)
    st, j = api.voices(user)
    check("user has no voices left", j.get("voices") == [])

    # 11 cold wake-up of the live server (scale to zero, then connect)
    import subprocess
    import sys
    subprocess.run([sys.executable, str(ROOT / "zv.py"), "stop-all", "staging"], capture_output=True)
    time.sleep(10)
    wake = []
    for i in range(2):
        tok = api.token(user, "live", "test_3752_hd", f"e2e-wake{i}-{run_id}", 30)
        r = asyncio.run(stream_file(live_url, tok, audio[: 3 * 48000]))
        wake.append({"ready_s": r["ready_s"], "first_reply_ms": r["chunks"][0]["rtt_ms"] if r["chunks"] else None,
                     "gpu": r["ready"].get("gpu")})
        subprocess.run([sys.executable, str(ROOT / "zv.py"), "stop-all", "staging"], capture_output=True)
        time.sleep(15)
    step("11_cold_wake", runs=wake)
    check("cold wake-up under 30 s", all(w["ready_s"] < 30 for w in wake))

    R["finished"] = datetime.now().isoformat(timespec="seconds")
    R["passed"] = sum(R["ok"].values())
    R["failed"] = [k for k, v in R["ok"].items() if not v]
    out = ROOT / "results" / f"e2e_staging_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(R, indent=1, default=str))
    print(f"\n{R['passed']}/{len(R['ok'])} checks passed. Failed: {R['failed'] or 'none'}.  Results: {out}")
