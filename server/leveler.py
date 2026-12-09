"""Output loudness levelling for the converted voice (round 5b). Runs on the SERVER after every engine, so the
Lab, the virtual microphone and calls all get the same levelled voice. Also used by the client for its meter
and its output-volume limiter.

Why: RVC copies the loudness of the input. A quiet laptop microphone (speech around -50 dB) therefore gave a
converted voice around -50 LUFS: about 33 dB quieter than a normal call. Seed-VC instead outputs a fixed level
with peaks up to 0 dBFS, and RVC with a normal microphone also reaches 0 dBFS.

Leveler(sr).process(chunk, speech) -> (levelled chunk, info):
* Loudness = ITU-R BS.1770 K-weighted level (LUFS), measured in 100 ms blocks, ONLY on speech: chunks the
  engine's gate (which follows the caller's background noise, server/gate.py) passed as speech, and blocks
  no more than 20 dB below the running speech level. Silence and background noise never raise the gain.
* Target -17 LUFS speech level (WhatsApp/Zoom-like voices sit at about -16 to -18). The speech level is the
  average of the last 3 s of speech, so it follows the talker, not single words.
* Gain moves slowly (up 3 dB/s, down 6 dB/s, 1 dB dead band; 4x faster in the first 2 s of speech), changes
  are ramped across the chunk, and it is HELD in pauses: no pumping, no noise swelling up between sentences.
  The first 0.3 s of speech sets it at once (the whole chunk is known before it is played), so the first word
  is already near the right level. If the voice is more than 6 dB too loud the gain drops at once. Only
  blocks within 20 dB of the loudest recent speech block count (word onsets, tails and noise do not).
* Gain limits -20 ... +40 dB. A downward expander pulls frames far below the speech level (> 35 dB under the
  target, i.e. leftover hiss between words) further down; in pauses (gate closed) by 30 dB, so the levelling
  gain never lifts the background. Between words the noise stays as far under the voice as it was.
* True-peak limiter: 4x oversampled peak detection, 3 ms look-ahead (adds 3 ms delay), 60 ms release,
  ceiling -1 dBTP. Loud words are turned down for a moment instead of clipping.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy.signal import lfilter, resample_poly

TARGET_LUFS = -17.0
MAX_GAIN_DB, MIN_GAIN_DB = 40.0, -20.0
UP_DB_S, DOWN_DB_S, DEADBAND_DB = 3.0, 6.0, 1.0
EARLY_BLOCKS, EARLY_FACTOR = 20, 4.0    # first 2 s of speech: gain may move 4x faster
JUMP_DOWN_DB = 6.0                      # more than 6 dB too loud: turn down at once (turning down never pumps)
MIN_BLOCKS = 3                          # 0.3 s of speech before the first gain is set
SPEECH_WINDOW_S = 3.0
CEILING_DBTP = -1.0
EXPAND_BELOW_DB = 35.0          # frames this far under the target (after gain) are expanded down
EXPAND_MAX_DB = 20.0
PAUSE_DB = 30.0                 # in pauses, the background left by the engine's gate is pulled down this much


def k_weighting(sr: int):
    """BS.1770 K-weighting (high shelf +4 dB at 1.5 kHz, then 38 Hz high-pass) as two biquads for any rate."""
    def biquad(kind, G, Q, fc):
        A = 10 ** (G / 40.0)
        w0 = 2 * math.pi * fc / sr
        c, s = math.cos(w0), math.sin(w0)
        al = s / (2 * Q)
        if kind == "shelf":
            b = [A * ((A + 1) + (A - 1) * c + 2 * math.sqrt(A) * al), -2 * A * ((A - 1) + (A + 1) * c),
                 A * ((A + 1) + (A - 1) * c - 2 * math.sqrt(A) * al)]
            a = [(A + 1) - (A - 1) * c + 2 * math.sqrt(A) * al, 2 * ((A - 1) - (A + 1) * c),
                 (A + 1) - (A - 1) * c - 2 * math.sqrt(A) * al]
        else:
            b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
            a = [1 + al, -2 * c, 1 - al]
        return np.array(b) / a[0], np.array(a) / a[0]
    return [biquad("shelf", 4.0, 1 / math.sqrt(2), 1500.0), biquad("hp", 0.0, 0.5, 38.0)]


class KFilter:
    """Streaming K-weighting filter."""

    def __init__(self, sr: int):
        self.f = k_weighting(sr)
        self.zi = [np.zeros(2) for _ in self.f]

    def __call__(self, x):
        y = np.asarray(x, np.float64)
        for i, (b, a) in enumerate(self.f):
            y, self.zi[i] = lfilter(b, a, y, zi=self.zi[i])
        return y


def lufs(ms: float) -> float:
    return -0.691 + 10 * math.log10(ms + 1e-20)


class TruePeakLimiter:
    """Streaming look-ahead limiter. Output = input delayed by `lookahead_ms`, never above `ceiling_db` (true peak,
    4x oversampled). Gain is computed per 1 ms block, interpolated per sample (no clicks)."""

    def __init__(self, sr: int, ceiling_db: float = CEILING_DBTP, lookahead_ms: float = 3.0, release_ms: float = 60.0):
        self.sr = sr
        self.ceil = 10 ** (ceiling_db / 20)
        self.blk = max(8, int(round(sr / 1000)))
        self.L = max(1, int(round(lookahead_ms * sr / 1000 / self.blk)))
        self.D = self.L * self.blk
        self.pend = np.zeros(self.D, np.float32)
        self.ctx = np.zeros(16, np.float32)
        self.g = 1.0
        self.rel = 1 - math.exp(-1.0 / release_ms)
        self.min_gain = 1.0                  # lowest gain since the last read (for meters / logs)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        n = len(x)
        if not n:
            return x
        buf = np.concatenate([self.pend, x])
        m = len(buf)
        os_ = resample_poly(np.concatenate([self.ctx, buf]), 4, 1)[4 * len(self.ctx):]
        nb = -(-m // self.blk)
        pk = np.zeros(nb * self.blk)
        pk[:m] = np.abs(buf)
        pk4 = np.zeros(nb * self.blk * 4)
        k = min(len(os_), len(pk4))
        pk4[:k] = np.abs(os_[:k])
        bpk = np.maximum(pk.reshape(nb, self.blk).max(1), pk4.reshape(nb, self.blk * 4).max(1))
        req = np.minimum(1.0, self.ceil / np.maximum(bpk, 1e-9))
        env = req.copy()
        for k in range(1, self.L + 1):                       # look-ahead: be down BEFORE the peak arrives
            env[:-k] = np.minimum(env[:-k], req[k:])
        gb = np.empty(nb)
        g = self.g
        for b in range(nb):                                  # instant attack (already ahead), smooth release
            g = min(env[b], g + self.rel * (1.0 - g))
            gb[b] = g
        # per-sample gain: ramp from the previous block's gain to this block's gain
        prev = np.concatenate([[self.g], gb[:-1]])
        t = (np.arange(self.blk) + 1) / self.blk
        gs = (prev[:, None] + (gb - prev)[:, None] * t[None, :]).reshape(-1)[:m]
        y = (buf * gs).astype(np.float32)
        # only the first n samples are final; keep the rest (they still need their look-ahead)
        out = y[:n]
        self.g = float(gs[n - 1])    # carry the gain at the output boundary
        self.min_gain = min(self.min_gain, float(gs[:n].min()))
        self.pend = buf[n:]
        self.ctx = buf[max(0, n - 16):n]
        return np.clip(out, -self.ceil, self.ceil)

    def take_min_gain_db(self) -> float:
        g, self.min_gain = self.min_gain, 1.0
        return 20 * math.log10(max(g, 1e-6))


class Leveler:
    def __init__(self, sr: int, target_lufs: float = TARGET_LUFS, max_gain_db: float = MAX_GAIN_DB,
                 ceiling_db: float = CEILING_DBTP, expander: bool = True):
        self.sr = sr
        self.target = float(target_lufs)
        self.max_gain = float(max_gain_db)
        self.expander = bool(expander)
        self.kf = KFilter(sr)
        self.blk = int(round(sr * 0.1))
        self.carry = np.zeros(0)                 # K-weighted samples of a 100 ms block not yet complete
        self.prev_speech = False
        self.speech = deque(maxlen=int(SPEECH_WINDOW_S / 0.1))   # (LUFS, mean square) of recent speech blocks
        self.counted = 0                         # speech blocks measured so far
        self.gain_db = None                      # None until 0.3 s of speech has been measured
        self.exp_db = 0.0
        self.fr = max(16, int(round(sr * 0.01)))  # 10 ms expander frames
        self.lim = TruePeakLimiter(sr, ceiling_db)
        self.delay_ms = 1000 * self.lim.D / sr

    def _relevant(self):
        """Speech blocks of the window within 20 dB of the loudest one (drops word onsets/tails and noise)."""
        if not self.speech:
            return []
        top = max(L for L, _ in self.speech)
        return [m for L, m in self.speech if L > top - 20]

    def speech_lufs(self):
        r = self._relevant()
        return lufs(float(np.mean(r))) if len(r) >= MIN_BLOCKS else None

    def _measure(self, x, speech: bool):
        # The engine's output lags its input (look-ahead, crossfade): a chunk right after speech still counts.
        on = speech or self.prev_speech
        self.prev_speech = speech
        k = np.concatenate([self.carry, self.kf(x)])
        nb = len(k) // self.blk
        for i in range(nb):
            ms = float(np.mean(k[i * self.blk:(i + 1) * self.blk] ** 2))
            L = lufs(ms)
            if on and L > -75:
                self.speech.append((L, ms))
                self.counted += 1
        self.carry = k[nb * self.blk:]

    def process(self, x: np.ndarray, speech: bool):
        x = np.asarray(x, np.float32)
        n = len(x)
        was_speech = self.prev_speech
        self._measure(x, speech)
        L = self.speech_lufs()
        g0 = g1 = 0.0 if self.gain_db is None else self.gain_db   # held in pauses
        if speech and L is not None:
            want = float(np.clip(self.target - L, MIN_GAIN_DB, self.max_gain))
            if self.gain_db is None or want < g0 - JUMP_DOWN_DB:
                g0 = g1 = want                   # first 0.3 s of speech, or far too loud: set at once (no ramp)
            elif abs(want - g0) > DEADBAND_DB:
                dt = n / self.sr
                fast = EARLY_FACTOR if self.counted < EARLY_BLOCKS else 1.0   # settle quickly in the first 2 s
                step = (UP_DB_S if want > g0 else DOWN_DB_S) * dt * fast
                g1 = g0 + float(np.clip(want - g0, -step, step))
            self.gain_db = g1
        y = x * 10 ** ((g0 + (g1 - g0) * (np.arange(n) + 1) / n) / 20)   # ramped across the chunk
        if self.expander:
            y = self._expand(y, pause=not (speech or was_speech))
        y = self.lim(y)
        info = {"gain_db": round(g1, 1), "speech_lufs": None if L is None else round(L + g1, 1),
                "in_speech_lufs": None if L is None else round(L, 1), "limiter_db": round(self.lim.take_min_gain_db(), 1),
                "expander_db": round(self.exp_db, 1)}
        return y.astype(np.float32), info

    def _expand(self, y, pause: bool = False):
        """Frames more than EXPAND_BELOW_DB under the target are pulled down (ratio 1:2, max 20 dB). In a pause
        (the gate saw no speech in this or the previous chunk) they are pulled down by the full PAUSE_DB, so the
        levelling gain never lifts what is left of the background. Smoothed (opens in ~20 ms)."""
        n = len(y)
        nf = -(-n // self.fr)
        pad = np.zeros(nf * self.fr, np.float32)
        pad[:n] = y
        lv = 10 * np.log10(np.mean(pad.reshape(nf, self.fr) ** 2, 1) + 1e-12)
        thr = self.target - EXPAND_BELOW_DB
        want = -np.clip((thr - lv), 0, EXPAND_MAX_DB)          # 1:2 below the threshold
        if pause:
            want = np.where(lv < thr, -PAUSE_DB, want)
        gdb = np.empty(nf)
        e = self.exp_db
        for i in range(nf):
            a = 0.5 if want[i] > e else 0.15                 # open fast (~20 ms), close slowly (~60 ms)
            e = e + a * (want[i] - e)
            gdb[i] = e
        prev = np.concatenate([[self.exp_db], gdb[:-1]])
        t = (np.arange(self.fr) + 1) / self.fr
        gs = (prev[:, None] + (gdb - prev)[:, None] * t[None, :]).reshape(-1)[:n]
        self.exp_db = float(gdb[-1])
        return y * (10 ** (gs / 20)).astype(np.float32)


# ---------- measuring (reports, tests, client meter) ----------
def integrated_lufs(x: np.ndarray, sr: int) -> float:
    """BS.1770-4 integrated loudness (400 ms blocks, 75 % overlap, -70 LUFS absolute and -10 LU relative gates)."""
    k = KFilter(sr)(x)
    b, h = int(0.4 * sr), int(0.1 * sr)
    if len(k) < b:
        return float("-inf")
    ms = np.array([np.mean(k[i:i + b] ** 2) for i in range(0, len(k) - b + 1, h)])
    ms = ms[-0.691 + 10 * np.log10(ms + 1e-20) > -70]
    if not len(ms):
        return float("-inf")
    rel = lufs(float(ms.mean())) - 10
    ms = ms[-0.691 + 10 * np.log10(ms + 1e-20) > rel]
    return lufs(float(ms.mean()))


def short_term(x: np.ndarray, sr: int, win_s: float = 3.0, hop_s: float = 0.1) -> np.ndarray:
    k = KFilter(sr)(x)
    w, h = int(win_s * sr), int(hop_s * sr)
    c = np.concatenate([[0.0], np.cumsum(k ** 2)])
    idx = np.arange(0, max(1, len(k) - w + 1), h)
    ms = (c[np.minimum(idx + w, len(k))] - c[idx]) / w
    return -0.691 + 10 * np.log10(ms + 1e-20)


def true_peak_db(x: np.ndarray) -> float:
    return 20 * math.log10(float(np.abs(resample_poly(np.asarray(x, np.float64), 4, 1)).max()) + 1e-12)


class Meter:
    """Client-side output meter: momentary (400 ms) loudness and speech loudness (last 5 s of blocks above -60)."""

    def __init__(self, sr: int):
        self.kf = KFilter(sr)
        self.blk = int(0.1 * sr)
        self.carry = np.zeros(0)
        self.blocks = deque(maxlen=50)          # 5 s of 100 ms mean squares
        self.peak = 0.0

    def push(self, x):
        k = np.concatenate([self.carry, self.kf(x)])
        nb = len(k) // self.blk
        for i in range(nb):
            self.blocks.append(float(np.mean(k[i * self.blk:(i + 1) * self.blk] ** 2)))
        self.carry = k[nb * self.blk:]
        if len(x):
            self.peak = max(self.peak * 0.5, float(np.abs(x).max()))

    def read(self) -> dict:
        b = list(self.blocks)
        mom = lufs(float(np.mean(b[-4:]))) if b else -120.0
        sp = [m for m in b if lufs(m) > -60]
        return {"momentary_lufs": round(max(mom, -120.0), 1),
                "speech_lufs": round(lufs(float(np.mean(sp))), 1) if len(sp) >= 3 else None,
                "peak_db": round(20 * math.log10(self.peak + 1e-9), 1)}
