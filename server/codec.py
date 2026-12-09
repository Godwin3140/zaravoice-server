"""Opus audio compression for the live WebSocket stream (round 5 network fix). Used by the server AND the client.

Round 4 sent raw 16-bit audio at the engine's rate: RVC (40 kHz) = 640 kbit/s up + 640 kbit/s down. On a weak
or congested connection (mobile router, evening) that is more than the line carries, the data piles up in
buffers and the delay grows without limit (measured: 1 s -> 36 s in one session). Opus (BSD licence, the codec
of WebRTC/Zoom/WhatsApp) needs ~24 kbit/s up and ~40 kbit/s down for the same speech: about 20x less.

* 48 kHz mono, 10 ms frames, "lowdelay" mode: adds ~2.5 ms of codec delay, plus < 10 ms waiting for a full frame.
* One message = several Opus packets, each prefixed with its length (uint16).
* `Encoder.encode(pcm48)` keeps the remainder (< 10 ms) for the next call; `Decoder.decode(payload)` returns
  48 kHz float32.
* `Rechunker` turns the 48 kHz stream into exact engine-rate chunks (streaming resampler, no clicks at chunk
  edges). Only the very first chunk comes up a few samples short (the resampler's own delay); it is padded.
  Samples are never thrown away: an earlier version "paid back" padding by skipping input later, and one
  wrongly sized message then made every following chunk half zeros.

Needs PyAV (`av`, BSD; ships libopus) - already a dependency of the server and installed in the client venv.
"""
from __future__ import annotations

import struct

import numpy as np

SR = 48000
FRAME = 480            # 10 ms at 48 kHz
_LEN = struct.Struct("<H")


class Encoder:
    def __init__(self, bitrate: int = 32000):
        import av
        self.av = av
        c = av.CodecContext.create("libopus", "w")
        c.sample_rate = SR
        c.layout = "mono"
        c.format = "s16"
        c.bit_rate = int(bitrate)
        c.options = {"application": "lowdelay", "frame_duration": "10", "vbr": "on"}
        c.open()
        self.c = c
        self.rest = np.zeros(0, np.float32)
        self.pts = 0

    def encode(self, pcm48: np.ndarray) -> bytes:
        x = np.concatenate([self.rest, np.asarray(pcm48, np.float32)])
        k = len(x) // FRAME
        self.rest = x[k * FRAME:]
        out = []
        s16 = (np.clip(x[:k * FRAME], -1, 1) * 32767).astype(np.int16)
        for i in range(k):
            f = self.av.AudioFrame.from_ndarray(s16[i * FRAME:(i + 1) * FRAME][None], format="s16", layout="mono")
            f.sample_rate = SR
            f.pts = self.pts
            self.pts += FRAME
            for p in self.c.encode(f):
                b = bytes(p)
                out.append(_LEN.pack(len(b)) + b)
        return b"".join(out)


class Decoder:
    def __init__(self):
        import av
        self.av = av
        c = av.CodecContext.create("opus", "r")
        c.sample_rate = SR
        c.layout = "mono"
        c.open()
        self.c = c

    def decode(self, payload: bytes) -> np.ndarray:
        out, i, n = [], 0, len(payload)
        while i + 2 <= n:
            (L,) = _LEN.unpack_from(payload, i)
            i += 2
            for fr in self.c.decode(self.av.Packet(payload[i:i + L])):
                a = fr.to_ndarray()
                a = a.reshape(-1) if a.ndim == 1 or a.shape[0] == 1 else a[0]
                out.append(a.astype(np.float32) / (32768.0 if a.dtype == np.int16 else 1.0))
            i += L
        return np.concatenate(out) if out else np.zeros(0, np.float32)


class Resampler:
    """Streaming resampler (keeps its state between calls, so chunk edges are seamless)."""

    def __init__(self, src: int, dst: int):
        self.src, self.dst = int(src), int(dst)
        if self.src != self.dst:
            import av
            self.av = av
            self.r = av.AudioResampler(format="flt", layout="mono", rate=self.dst)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.src == self.dst or not len(x):
            return np.asarray(x, np.float32)
        f = self.av.AudioFrame.from_ndarray(np.ascontiguousarray(x, np.float32)[None], format="flt", layout="mono")
        f.sample_rate = self.src
        out = [o.to_ndarray().reshape(-1) for o in self.r.resample(f)]
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


class Rechunker:
    """48 kHz pieces in -> exact `n`-sample chunks at rate `sr` out (one chunk per incoming piece)."""

    def __init__(self, sr: int, n: int):
        self.n = n
        self.rs = Resampler(SR, sr)
        self.buf = np.zeros(0, np.float32)
        self.padded = 0           # samples of silence added so far (should stay at a few dozen)

    def push(self, pcm48: np.ndarray):
        self.buf = np.concatenate([self.buf, self.rs(pcm48)])
        if len(self.buf) > 4 * self.n:          # more than 4 chunks waiting = something is wrong: keep the newest
            self.buf = self.buf[-2 * self.n:]

    def take(self) -> np.ndarray:
        n = self.n
        if len(self.buf) >= n:
            c, self.buf = self.buf[:n], self.buf[n:]
            return c
        short = n - len(self.buf)
        c = np.concatenate([self.buf, np.zeros(short, np.float32)])
        self.buf = np.zeros(0, np.float32)
        self.padded += short
        return c
