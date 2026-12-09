"""Recording quality check for voice samples (round 6): runs on the laptop in well under a second.

check(wav, sr) -> {"score": 0-100, "verdict": "great" | "ok" | "noisy" | "echo" | "short" | "clipped" | "quiet"
                   | "phone", "label": "Great quality ✓" ..., "tip": ..., "use": "rvc" | "seedvc", "metrics": {...}}

Measured (10 ms frames unless noted):
  speech_s      seconds of active speech (frames within 30 dB of the loudest, above the noise floor + 6 dB)
  loudness      speech level, ITU-R BS.1770 LUFS (server/leveler.py meter)
  snr_db        speech level (95th percentile frame) minus background (10th percentile frame)
  clipped_pct   samples at full scale (|x| >= 0.99, in runs of 3+)
  dips          echo: share of speech-time frames that drop 20 dB below the loudest sound of the last 0.3 s
                (the short silences between syllables). Echo fills them: clean speech 0.16-0.21, echo with
                RT60 0.3 s 0.08-0.16, 0.5 s 0.04-0.08, 0.8 s 0.03-0.06 (4 clean samples + synthetic rooms).
                Noise fills them too, so echo is only judged when the noise is low enough
  hb_snr_db     speech vs background in 4-7 kHz: a phone line cuts above 3.4 kHz (phone test upload 2 dB,
                full-band uploads 19-31 dB)
Thresholds are calibrated in tools/round6.py quality (REPORT.md, round 6).
"""
from __future__ import annotations

import numpy as np

MIN_SPEECH_S, GOOD_SPEECH_S = 8.0, 15.0
SNR_GOOD, SNR_MIN = 30.0, 25.0
DIPS_OK, DIPS_MIN = 0.12, 0.07
HB_PHONE_DB = 8.0
CLIP_MAX_PCT = 0.05
QUIET_LUFS = -45.0


def _frames_db(x, sr, ms=10):
    h = max(1, int(sr * ms / 1000))
    n = len(x) // h
    e = (x[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1)
    return 10 * np.log10(e + 1e-12)


def _dips(db):
    from scipy.ndimage import maximum_filter1d
    top = np.percentile(db, 99)
    mx = maximum_filter1d(db, 30)
    act = mx > top - 25
    return float(np.mean((db < mx - 20)[act])) if act.any() else 0.0


def _hb_snr(x, sr):
    """Speech-minus-noise power vs noise power in 4-7 kHz (dB)."""
    from scipy.signal import stft
    if sr < 16000:
        return 0.0
    f, _, z = stft(x, sr, nperseg=1024, noverlap=512)
    p = np.abs(z) ** 2
    e = 10 * np.log10(p.sum(0) + 1e-12)
    s_ = p[:, e > np.percentile(e, 99) - 25].mean(1)
    n_ = p[:, e < np.percentile(e, 15)].mean(1)
    b = (f > 4000) & (f < 7000)
    return float(10 * np.log10(s_[b].mean() / (n_[b].mean() + 1e-20) + 1e-12))


def _decay_ms(db, frame_ms=10):
    """Median time (ms) for the level to fall 20 dB after the clearest word endings."""
    out = []
    top = np.percentile(db, 99)
    i, n = 0, len(db)
    while i < n - 1:
        if db[i] > top - 15 and db[i + 1] < db[i]:           # a loud frame followed by a fall
            start = db[i]
            j = i + 1
            while j < n and db[j] > start - 20 and j - i < 60 and db[j] <= db[j - 1] + 1.5:
                j += 1
            if j < n and db[j] <= start - 20:                # fell 20 dB without a new word starting
                out.append((j - i) * frame_ms)
                i = j
                continue
        i += 1
    if len(out) < 3:
        return None
    return float(np.median(sorted(out)[: max(3, len(out) // 2)]))   # the cleaner half of the word endings


def _bandwidth(x, sr):
    from scipy.signal import welch
    f, p = welch(x, sr, nperseg=2048)
    c = np.cumsum(p) / (p.sum() + 1e-20)
    return float(f[np.searchsorted(c, 0.99)])


def check(x: np.ndarray, sr: int) -> dict:
    x = np.asarray(x, np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    db = _frames_db(x, sr)
    real = db[db > -100]
    if len(real) < 50:
        return {"score": 0, "verdict": "short", "label": "No sound recorded",
                "tip": "Nothing was recorded: check that the right microphone is selected and not muted.",
                "use": "none", "metrics": {}}
    floor = float(np.percentile(real, 10))
    peak = float(np.percentile(real, 99))
    active = (db > max(floor + 6, peak - 30))
    speech_s = float(active.sum() * 0.01)
    snr = float(np.percentile(real, 95) - floor)
    run = np.abs(x) >= 0.99
    clip = run & (np.roll(run, 1) & np.roll(run, -1))
    clipped_pct = float(100 * clip.mean())
    from server.leveler import integrated_lufs
    lufs = float(integrated_lufs(x, sr))
    dips = _dips(db)
    hb = _hb_snr(x, sr)

    m = {"speech_s": round(speech_s, 1), "loudness_lufs": round(lufs, 1), "snr_db": round(snr, 1),
         "noise_floor_db": round(floor, 1), "clipped_pct": round(clipped_pct, 3),
         "dips": round(dips, 3), "hb_snr_db": round(hb, 1), "sr": sr}

    # score: each part 0..1, weighted
    s_len = np.clip((speech_s - MIN_SPEECH_S * 0.5) / (GOOD_SPEECH_S - MIN_SPEECH_S * 0.5), 0, 1)
    s_snr = np.clip((snr - 10) / (SNR_GOOD + 5 - 10), 0, 1)
    s_echo = float(np.clip((dips - 0.02) / (0.15 - 0.02), 0, 1))
    s_clip = float(np.clip(1 - clipped_pct / (CLIP_MAX_PCT * 4), 0, 1))
    s_bw = float(np.clip((hb - 2) / (18 - 2), 0, 1))
    s_loud = float(np.clip((lufs - (QUIET_LUFS - 10)) / 15, 0, 1))
    score = int(round(100 * (0.20 * s_len + 0.30 * s_snr + 0.25 * s_echo + 0.10 * s_clip + 0.10 * s_bw
                             + 0.05 * s_loud)))
    m["parts"] = {"length": round(float(s_len), 2), "noise": round(float(s_snr), 2), "echo": round(s_echo, 2),
                  "clipping": round(s_clip, 2), "bandwidth": round(s_bw, 2), "loudness": round(s_loud, 2)}

    problems = []
    if speech_s < MIN_SPEECH_S:
        problems.append(("short", f"Too short – record at least {int(GOOD_SPEECH_S)} s of speech "
                         f"(this has {speech_s:.0f} s)."))
    if clipped_pct > CLIP_MAX_PCT:
        problems.append(("clipped", "Distorted (too loud) – lower the microphone volume or move back a little."))
    if dips < DIPS_MIN and snr >= SNR_MIN - 5:
        problems.append(("echo", "Too much echo – record in a smaller room with soft furnishings, closer to "
                         "the microphone."))
    if hb < HB_PHONE_DB and snr >= SNR_MIN - 3:
        problems.append(("phone", "Sounds like a phone-call recording (muffled) – record directly with the "
                         "laptop or a voice-note app instead."))
    if snr < SNR_MIN:
        problems.append(("noisy", "Too noisy – move somewhere quieter (away from fans, generators and the road)."))
    quiet_tip = "Very quiet – speak closer to the microphone or raise its volume." if lufs < QUIET_LUFS else ""
    if problems:
        verdict, tip = problems[0]
        if len(problems) > 1:
            tip += " Also: " + " ".join(t.split(" – ")[0] + "." for _, t in problems[1:])
        label = {"short": "Too short", "clipped": "Distorted", "noisy": "Too noisy", "echo": "Too much echo",
                 "phone": "Phone quality", "quiet": "Too quiet"}[verdict]
        use = "seedvc"
    else:
        ok = score >= 75 and snr >= SNR_GOOD and dips >= DIPS_OK
        verdict, label = ("great", "Great quality ✓") if ok else ("ok", "Good enough ✓")
        tip = "" if ok else "Usable. A quieter room would make the voice even cleaner."
        if quiet_tip:                            # a clean but quiet sample is fine (it is normalised); just say so
            verdict, label, tip = "ok", "Good enough ✓", quiet_tip
        use = "rvc"
    return {"score": score, "verdict": verdict, "label": label, "tip": tip, "use": use,
            "problems": [p for p, _ in problems], "metrics": m}
