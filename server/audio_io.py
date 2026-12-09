"""Reading uploaded samples (any audio or video file) and preparing them for training. CPU only.

decode_file(path)      the first sound track of any common audio/video file (wav, mp3, m4a, aac, ogg, opus, flac,
                       webm, mp4, mov, mkv, 3gp...) as 48 kHz mono float32 (PyAV / FFmpeg libraries).
clean_sample(x, sr)    the lab's clean-up (ZaraVoice Lab client/ui.py): keep speech plus at most 0.25 s of each
                       pause, keep at most 30 s, normalise to -20 dB RMS. This is what is trained on.
"""
from __future__ import annotations

import io

import numpy as np

SR = 48000
MAX_TRAIN_S = 30.0          # seconds of cleaned speech used for a quick voice (round 4: 20-30 s is enough)
MAX_STORE_S = 600.0         # the kept sample is cut at 10 minutes


def decode_file(path: str, sr: int = SR, max_s: float = MAX_STORE_S) -> np.ndarray:
    import av

    parts, total = [], 0
    try:
        c = av.open(path)
    except Exception:
        raise ValueError("not a readable audio or video file")
    with c:
        st = next((s for s in c.streams if s.type == "audio"), None)
        if st is None:
            raise ValueError("this file has no sound track")
        rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
        try:
            for frame in c.decode(st):
                for f in rs.resample(frame):
                    a = f.to_ndarray().reshape(-1)
                    parts.append(a)
                    total += len(a)
                if total >= max_s * sr:
                    break
            for f in rs.resample(None):
                parts.append(f.to_ndarray().reshape(-1))
        except Exception:
            if not parts:
                raise ValueError("could not read any sound from this file")
    if not parts:
        raise ValueError("could not read any sound from this file")
    x = np.concatenate(parts).astype(np.float32)[: int(max_s * sr)]
    return np.nan_to_num(x)


def clean_sample(w: np.ndarray, sr: int, max_s: float = MAX_TRAIN_S) -> tuple:
    hop = sr // 100
    n = len(w) // hop
    if n == 0:
        raise ValueError("the file has no audio")
    rms = np.sqrt((w[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms)
    thr = max(db.max() - 40, -55)
    voiced = db > thr
    keep = np.zeros(n, bool)
    gap = 0
    for i in range(n):            # keep speech + at most 0.25 s of each pause
        gap = 0 if voiced[i] else gap + 1
        keep[i] = gap <= 25
    out = w[: n * hop].reshape(n, hop)[keep].reshape(-1)
    speech_s = voiced.sum() / 100
    out = out[: int(max_s * sr)]
    r = np.sqrt(np.mean(out ** 2)) + 1e-9
    out = out * (10 ** (-20 / 20) / r)
    pk = np.abs(out).max()
    if pk > 0.95:
        out = out / pk * 0.95
    return out.astype(np.float32), {"speech_s": round(float(speech_s), 1), "used_s": round(len(out) / sr, 1),
                                    "original_s": round(len(w) / sr, 1)}


def to_flac(x: np.ndarray, sr: int) -> bytes:
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, np.clip(np.asarray(x, np.float32), -1, 1), sr, format="FLAC", subtype="PCM_16")
    return b.getvalue()


def from_bytes(b: bytes) -> tuple:
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


# ---------------- what to do with a sample (pure: unit-tested) ----------------
REJECT = {
    "none": ("NO_SOUND", "Nothing was recorded.",
             "Check that the right microphone is selected and not muted, then record again."),
    "short": ("TOO_SHORT", "There is not enough speech in this sample.",
              "Record or upload at least 15 seconds of you speaking (20-30 s is best)."),
    "clipped": ("DISTORTED", "The recording is distorted (too loud).",
                "Lower the microphone volume or move back a little, then record again."),
    "noisy": ("TOO_NOISY", "There is still too much background noise, even after cleaning.",
              "Record somewhere quieter, away from fans, generators and the road."),
    "echo": ("TOO_MUCH_ECHO", "There is still too much echo, even after cleaning.",
             "Record in a smaller room with soft furnishings, close to the microphone."),
    "phone": ("PHONE_QUALITY", "The recording sounds like a phone call, even after cleaning.",
              "Record directly with the app or a voice-note app instead of a phone call."),
}
FIXABLE = ("noisy", "echo", "phone")


def decide(q: dict) -> dict:
    """Quality check result -> {"action": "train" | "restore" | "reject", ...}.
    Too short, distorted or silent samples cannot be repaired: reject at once with a reason and a tip.
    Noisy, echoey or phone-quality samples: restore first (WPE + Resemble Enhance), check again (decide_after)."""
    problems = list(q.get("problems") or [])
    if q.get("use") == "none":
        problems = ["none"] + problems
    for p in ("none", "short", "clipped"):
        if p in problems:
            code, msg, tip = REJECT[p]
            return {"action": "reject", "reason": code, "message": msg, "tip": tip}
    if any(p in FIXABLE for p in problems):
        return {"action": "restore", "because": [p for p in problems if p in FIXABLE]}
    return {"action": "train"}


def decide_after_restore(q: dict) -> dict:
    """After restoration the sample must pass outright; otherwise no voice is made."""
    d = decide(q)
    if d["action"] == "restore":
        code, msg, tip = REJECT[d["because"][0]]
        return {"action": "reject", "reason": code, "message": msg, "tip": tip}
    return d
