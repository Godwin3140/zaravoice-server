"""Quality verdicts and the reject / restore / train decision on real speech (LibriTTS-R speaker 3752, CC BY 4.0)
and on damaged versions made here (noise, echo, phone line, clipping, too short, silence)."""
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, fftconvolve, sosfilt

from server import audio_io
from server.quality import check

DATA = Path(__file__).parent / "data"
SR = 48000


@pytest.fixture(scope="module")
def clean():
    return audio_io.decode_file(str(DATA / "up3752_20s.wav"))


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def with_noise(x, snr_db, seed=0):
    rng = np.random.default_rng(seed)
    n = rng.standard_normal(len(x)).astype(np.float32)
    n = sosfilt(butter(2, 2000, "low", fs=SR, output="sos"), n).astype(np.float32)   # fan-like, low-pass
    act = x[np.abs(x) > 0.02]
    return x + n * (rms(act) / rms(n)) * 10 ** (-snr_db / 20)


def with_echo(x, rt60, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(int(rt60 * 1.2 * SR)) / SR
    ir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    y = fftconvolve(x, ir)[: len(x)].astype(np.float32)
    return y / np.abs(y).max() * 0.7


def phone(x, seed=2):
    """Telephone line: 8 kHz sampling (nothing above 4 kHz), 300-3400 Hz band, line hiss."""
    from scipy.signal import resample_poly
    y = sosfilt(butter(6, [300, 3400], "band", fs=SR, output="sos"), x).astype(np.float32)
    y = resample_poly(resample_poly(y, 1, 6), 6, 1)[: len(x)].astype(np.float32)
    rng = np.random.default_rng(seed)
    return y + 0.002 * rng.standard_normal(len(y)).astype(np.float32)


def test_clean_sample_is_trained(clean):
    q = check(clean, SR)
    assert q["verdict"] in ("great", "ok") and q["score"] >= 75
    assert audio_io.decide(q)["action"] == "train"


def test_quiet_but_clean_is_trained(clean):
    q = check(clean * 0.003, SR)
    assert audio_io.decide(q)["action"] == "train"


@pytest.mark.parametrize("make,problem", [
    (lambda x: with_noise(x, 8), "noisy"),
    (lambda x: with_echo(x, 0.8), "echo"),
    (phone, "phone"),
])
def test_fixable_samples_go_to_restoration(clean, make, problem):
    q = check(make(clean), SR)
    assert problem in q["problems"], q
    d = audio_io.decide(q)
    assert d["action"] == "restore" and problem in d["because"]
    # if the restored sample were still this poor, no voice is made
    r = audio_io.decide_after_restore(q)
    assert r["action"] == "reject" and r["reason"] in ("TOO_NOISY", "TOO_MUCH_ECHO", "PHONE_QUALITY") and r["tip"]


def test_too_short_is_rejected_at_once(clean):
    q = check(clean[: 5 * SR], SR)
    d = audio_io.decide(q)
    assert d["action"] == "reject" and d["reason"] == "TOO_SHORT" and "15 seconds" in d["tip"]


def test_distorted_is_rejected(clean):
    x = np.clip(clean / np.abs(clean).max() * 6, -1, 1)
    d = audio_io.decide(check(x, SR))
    assert d["action"] == "reject" and d["reason"] == "DISTORTED"


def test_silence_is_rejected():
    d = audio_io.decide(check(np.zeros(10 * SR, np.float32), SR))
    assert d["action"] == "reject" and d["reason"] == "NO_SOUND"


def test_short_and_noisy_is_rejected_not_restored(clean):
    d = audio_io.decide(check(with_noise(clean[: 5 * SR], 8), SR))
    assert d["action"] == "reject" and d["reason"] == "TOO_SHORT"


def test_clean_sample_keeps_speech_only(clean):
    x = np.concatenate([np.zeros(5 * SR, np.float32), clean, np.zeros(5 * SR, np.float32)])
    y, info = audio_io.clean_sample(x, SR)
    assert info["original_s"] > 29 and info["used_s"] < 22
    assert abs(20 * np.log10(rms(y)) + 20) < 1.5 or np.abs(y).max() <= 0.951


def test_decode_video_file(tmp_path, clean):
    """An mp4 'video' with an AAC sound track decodes to the same speech."""
    import av
    p = tmp_path / "clip.mp4"
    with av.open(str(p), "w") as c:
        st = c.add_stream("aac", rate=48000)
        st.layout = "mono"
        x = (clean[: 5 * SR] * 32767).astype(np.int16)
        fr = av.AudioFrame.from_ndarray(x[None], format="s16", layout="mono")
        fr.sample_rate = 48000
        for pk in st.encode(fr):
            c.mux(pk)
        for pk in st.encode(None):
            c.mux(pk)
    y = audio_io.decode_file(str(p))
    assert abs(len(y) / SR - 5) < 0.2


def test_unreadable_file(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"this is not audio" * 100)
    with pytest.raises(ValueError):
        audio_io.decode_file(str(p))
