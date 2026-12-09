"""RVC v2 real-time voice conversion (production copy of ZaraVoice Lab server/rvc_engine.py, round 6;
only change: voices are loaded from a directory chosen by the caller, LRU-cached per container).

RVC v2 real-time voice conversion (MIT, https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI).

Port of RVC's own real-time loop (`realtime_gui.py` + `infer/rtrvc.py`) to the server, same structure as
the Seed-VC engine:
* ONE `Engine` holds the shared models (HuBERT/ContentVec content encoder, RMVPE pitch tracker) and a cache of
  trained voices (each voice = one small RVC model + its retrieval index).
* ONE `Session` per caller holds the rolling buffers, pitch cache and crossfade state.

RVC is NOT zero-shot: every voice must be trained first (see server/rvc_train.py). A voice lives in
RVC_MODELS_DIR/<voice>/ as model.pth, model.index (optional) and meta.json ({"f0_median": Hz, ...}).

Defaults follow RVC's real-time GUI: 0.25 s blocks, 2.5 s of past context, 0.05 s crossfade (SOLA), RMVPE pitch.
Pitch shift: "auto" (default) picks the semitone shift that moves the caller's own median pitch to the voice's
median pitch; or a fixed number of semitones.

Round 4 start-up fix. Round 3 started every session at 0 semitones and re-estimated the shift after every
chunk during the first ~10 s of speech, so the pitch audibly jumped in the first second (0 -> about -12 for a
woman speaking into a man's voice) and then stepped by a semitone now and then while the estimate settled.
Now:
* the caller's pitch can be given up front (`src_f0`, Hz: from a pitch check, a saved profile or a sample)
  and the shift is LOCKED from the very first chunk;
* without it, the server listens to the first `pitch_lock_s` of voiced speech, keeps the output silent
  meanwhile (no wrong-pitch audio), then locks the shift once and never changes it during the session;
* the past-context buffer can be pre-filled with real speech (`prefill()`), so the first block is converted
  with the same context as every later block;
* the pitch cache stores the caller's own pitch, and the shift is applied to all of it at once, so the context
  can never contain two different shifts.
`legacy_auto=True` reproduces the round-3 behaviour for A/B tests.

Round 5 (laptop test: often NOTHING was heard):
* Keeping the output silent until the pitch was learned, together with "speech" meaning 10 ms frames louder
  than -45 dB, made a quiet laptop microphone silent for the whole session (the pitch was never learned).
  Now the output is never muted for the pitch: without a known pitch it starts with the caller's last known
  pitch from another microphone (`src_f0_guess`), or with shift 0 for the first half second; the half-second
  estimate is corrected for the higher pitch at the start of sentences, re-checked after 1 s and 2 s of speech,
  and corrected at a pause.
* The gate and the "speech" level follow the caller's own background noise (server/gate.py).
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from server.gate import Gate, level_db

RVC_DIR = os.environ.get("RVC_DIR", "/opt/rvc")
VOICE_CACHE = int(os.environ.get("ZV_VOICE_CACHE", "24"))   # trained voices kept loaded per container (LRU)

START_BIAS_ST = 2.0   # semitones: a quick pitch estimate from the first words is too high by about this much

DEFAULTS = dict(
    pitch_shift="auto",    # semitones, or "auto"
    index_rate=0.5,        # 0 = no retrieval; higher = closer to the trained voice's sound, less clear words
    extra_time=2.5,        # seconds of past audio given to the model
    crossfade=0.05,        # SOLA crossfade (RVC GUI default)
    gate_db=-50.0,         # manual gate (used only with auto_gate=False)
    auto_gate=True,        # gate = noise floor + 10 dB, between -66 and -40 dB (server/gate.py)
    rms_mix_rate=0.0,      # 0 = output loudness follows the caller's loudness (RVC GUI default)
    out_gain_db=0.0,
    protect=None,          # unused in real time (kept for parity with offline RVC)
    src_f0=None,           # caller's median pitch in Hz, if known -> shift locked from the first chunk
    src_f0_guess=None,     # round 5: a likely pitch (e.g. this person on another microphone): used from the first
                           # chunk, checked after 0.5 s of voiced speech and corrected at the next pause if off
    pitch_lock_s=0.5,      # otherwise: seconds of voiced speech to listen to before locking the shift
    mute_until_pitch=False,  # round 4 kept the output silent until then; round 5 plays it (shift 0 meanwhile)
    legacy_auto=False,     # True = round-3 behaviour (start at 0, keep re-estimating) - for A/B tests only
)


def _rvc_imports():
    if RVC_DIR not in sys.path:
        sys.path.insert(0, RVC_DIR)
    from infer.hubert import extract_hubert_features, load_hubert_model
    from infer.module.models import SynthesizerTrnMs768NSFsid, SynthesizerTrnMs256NSFsid
    from infer.rmvpe import RMVPE
    return extract_hubert_features, load_hubert_model, SynthesizerTrnMs768NSFsid, SynthesizerTrnMs256NSFsid, RMVPE


class Engine:
    name = "rvc"

    def __init__(self, device: str = "cuda"):
        (self.extract_hubert_features, load_hubert_model, self.Syn768, self.Syn256, RMVPE) = _rvc_imports()
        self.device = torch.device(device)
        major = torch.cuda.get_device_capability(0)[0] if self.device.type == "cuda" else 0
        self.is_half = self.device.type == "cuda" and major >= 7
        self.lock = threading.Lock()
        self.hubert = load_hubert_model(self.device, self.is_half)
        self.rmvpe = RMVPE(os.path.join(RVC_DIR, "assets/rmvpe/rmvpe.pt"), is_half=self.is_half,
                           device=str(self.device))
        self.voices: dict = {}
        self.resamplers: dict = {}
        self.gpu_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu"
        self.sr = 40000   # default; each voice reports its own

    def resampler(self, a: int, b: int):
        if (a, b) not in self.resamplers:
            self.resamplers[(a, b)] = torchaudio.transforms.Resample(a, b).to(self.device)
        return self.resamplers[(a, b)]

    def voice(self, key: str, d: Path) -> dict:
        """Load (and cache, LRU) a trained RVC voice from directory d (model.pth, model.index, meta.json).
        `key` is unique per owner + voice (production: "<user>/<voice>" or "preset/<voice>"). Call with the lock held.
        The caller (server/live.py) has already checked that the voice belongs to the session's user."""
        d = Path(d)
        mt = (d / "model.pth").stat().st_mtime if (d / "model.pth").exists() else None
        if mt is None:
            raise FileNotFoundError(f"voice model missing: {key}")
        v = self.voices.pop(key, None)
        if v and v["mtime"] == mt:
            self.voices[key] = v            # move to the end (most recently used)
            return v
        cpt = torch.load(d / "model.pth", map_location="cpu", weights_only=False)
        cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
        version = cpt.get("version", "v1")
        Syn = self.Syn768 if version == "v2" else self.Syn256
        net_g = Syn(*cpt["config"], is_half=False)
        del net_g.enc_q
        net_g.load_state_dict(cpt["weight"], strict=False)
        net_g = net_g.float().eval().to(self.device)
        net_g.remove_weight_norm()
        if self.is_half:
            net_g = net_g.half()
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        index = big = None
        if (d / "model.index").exists():
            import faiss
            index = faiss.read_index(str(d / "model.index"))
            big = index.reconstruct_n(0, index.ntotal)
        v = dict(net_g=net_g, sr=int(cpt["config"][-1]), version=version, if_f0=cpt.get("f0", 1),
                 index=index, big=big, meta=meta, mtime=mt)
        self.voices[key] = v
        while len(self.voices) > VOICE_CACHE:   # sessions keep their own reference, so evicting is safe
            self.voices.pop(next(iter(self.voices)))
        return v

    def forget(self, key: str):
        """Drop a voice from the cache (it was deleted)."""
        with self.lock:
            self.voices.pop(key, None)

    def f0(self, x16: torch.Tensor) -> np.ndarray:
        f0 = self.rmvpe.infer_from_audio(x16, thred=0.03)
        return np.asarray(f0, dtype=np.float32)


class Session:
    def __init__(self, engine: Engine, voice_key: str, voice_dir: Path, chunk_seconds: float, **opts):
        o = {**DEFAULTS, **{k: v for k, v in opts.items() if v is not None and k in DEFAULTS}}
        self.e, self.o = engine, o
        with engine.lock:
            self.v = engine.voice(voice_key, voice_dir)
        self.sr = sr = self.v["sr"]
        dev = engine.device
        self.zc = zc = sr // 100
        frames = lambda sec: int(np.round(sec * sr / zc)) * zc
        self.block = max(zc, frames(chunk_seconds))
        self.block16 = 160 * self.block // zc
        cross = frames(o["crossfade"])
        self.sola_buf = min(cross, 4 * zc)
        self.sola_search = zc
        self.extra = frames(o["extra_time"])
        total = self.extra + cross + self.sola_search + self.block
        self.input_wav = torch.zeros(total, device=dev)
        self.input_16k = torch.zeros(160 * total // zc, device=dev)
        self.sola_buffer = torch.zeros(self.sola_buf, device=dev)
        self.skip_head = self.extra // zc
        self.return_length = (self.block + self.sola_buf + self.sola_search) // zc
        fade = torch.sin(0.5 * np.pi * torch.linspace(0.0, 1.0, self.sola_buf, device=dev)) ** 2
        self.fade_in, self.fade_out = fade, 1 - fade
        self.to16k = engine.resampler(sr, 16000)
        self.cache_f0 = torch.zeros(1024, device=dev, dtype=torch.float32)   # caller's pitch (Hz), unshifted
        self.f0_min, self.f0_max = 50, 1100
        self.f0_mel_min = 1127 * np.log(1 + self.f0_min / 700)
        self.f0_mel_max = 1127 * np.log(1 + self.f0_max / 700)
        self.target_f0 = float(self.v["meta"].get("f0_median", 0) or 0)
        self.auto = str(o["pitch_shift"]).lower() == "auto"
        self.legacy = bool(o["legacy_auto"])
        self.key = 0.0 if self.auto else float(o["pitch_shift"])
        self.src_f0: list = []          # voiced pitch frames heard so far (new frames only)
        self.src_f0_est = None
        self.locked = self.legacy or not self.auto or not self.target_f0
        self.lock_frames = max(10, int(float(o["pitch_lock_s"]) * 100))
        self.events: list = []          # messages for the client (pitch locked / estimate)
        self.new_frames = self.block16 // 160
        self.how, self.pending_key, self.next_check = None, None, 200   # first re-check after 2 s of speech
        given, guess = float(o["src_f0"] or 0), float(o.get("src_f0_guess") or 0)
        if self.auto and self.target_f0 and given > 0 and not self.legacy:
            self._lock(given, "given")
        elif self.auto and self.target_f0 and guess > 0 and not self.legacy:
            self._lock(guess, "guess")
        self.hang_blocks = max(1, math.ceil(0.5 / (self.block / sr)))
        self.gate = Gate(o["gate_db"], auto=bool(o["auto_gate"]) and not self.legacy, hang_blocks=self.hang_blocks)
        self.gain = 10 ** (float(o["out_gain_db"]) / 20)
        # delay beyond the chunk: the crossfade + search window held back for the next chunk
        self.lookahead_ms = round(1000 * (self.sola_buf + self.sola_search) / sr)

    @property
    def chunk_seconds(self) -> float:
        return self.block / self.sr

    def _key_for(self, src_hz: float) -> float:
        return float(np.clip(round(12 * math.log2(self.target_f0 / src_hz)), -24, 24))

    def _lock(self, src_hz: float, how: str):
        self.key = self._key_for(src_hz)
        self.locked, self.how = True, how
        self.events.append({"type": "pitch", "event": "locked", "how": how, "src_f0": round(src_hz, 1),
                            "target_f0": self.target_f0, "pitch_shift": self.key})

    def _update_key(self, raw_f0: np.ndarray, frame_db=None):
        if not self.auto or not self.target_f0:
            return
        if self.legacy:        # round 3: re-estimate after every chunk for the first ~10 s of voiced speech
            voiced = raw_f0[raw_f0 > 0]
            if len(self.src_f0) < 1000 and len(voiced):
                self.src_f0.extend(voiced.tolist())
                if len(self.src_f0) >= 50:
                    med = float(np.median(self.src_f0))
                    self.key = float(np.clip(round(12 * math.log2(self.target_f0 / med)), -24, 24))
            return
        if len(self.src_f0) >= 1000:
            return
        # Only this chunk's frames (no double counting), and only frames that are clearly SPEECH: loud enough
        # above the noise floor and in the range of a speaking voice. RMVPE reports false high "pitches" in room
        # noise; round 3 counted them, which is what pushed the shift far off in the first seconds.
        nf = self.new_frames
        new = raw_f0[-(nf + 1):-1]
        db = frame_db[-(nf + 1):-1] if frame_db is not None else np.full(len(new), 0.0)
        ok = (new >= 60) & (new <= 500) & (db > self.gate.speech_frame_db())
        self.src_f0.extend(new[ok].tolist())
        n = len(self.src_f0)
        if not self.locked and n >= self.lock_frames:
            # The first half second of speech sits ~3 semitones above a speaker's average (sentence start;
            # measured round 5 on 4 voices incl. the user's sample: +4.7, +3.4, +3.0, -0.4) -> correct by 2.
            self._lock(float(np.median(self.src_f0)) * 2 ** (-START_BIAS_ST / 12), "measured")
        elif self.how in ("measured", "guess") and n >= self.next_check:   # a short first estimate can be off:
            self.next_check += 200                                # re-check every 2 s of voiced speech and
            est = float(np.median(self.src_f0))                   # correct it at the next PAUSE only.
            if n < 500:                                           # Under 5 s of speech the estimate still runs
                est *= 2 ** (-START_BIAS_ST / 12)                 # high (sentence starts): same correction, and
            k = self._key_for(est)                                # Before 10 s only a clear change (2 semitones;
            need = 3 if self.how == "guess" else 2                # 3 against your own earlier pitch): every
            self.pending_key = k if abs(k - self.key) >= need else None   # correction is an audible step
        if n >= 1000:                                        # 10 s of voiced speech: report for the profile
            self.src_f0_est = float(np.median(self.src_f0))
            if self.how in ("measured", "guess"):            # and the final correction (1 semitone is enough)
                k = self._key_for(self.src_f0_est)
                self.pending_key = k if k != self.key else None
            self.events.append({"type": "pitch", "event": "estimate", "src_f0": round(self.src_f0_est, 1),
                                "pitch_shift": self.key})

    def _f0_step(self):
        """Pitch of the newest audio -> caller-pitch cache (and the shift, while it is still being learned)."""
        x = self.input_16k
        n_f0 = self.block16 + 800
        n_f0 = 5120 * ((n_f0 - 1) // 5120 + 1) - 160
        seg = x[-n_f0:]
        raw = self.e.f0(seg)
        if self.auto and not self.legacy and len(self.src_f0) < 1000:
            fr = F.pad(seg.float()[None, None], (160, 160))[0, 0].unfold(0, 320, 160)   # 10 ms frames, as RMVPE
            db = (10 * torch.log10((fr ** 2).mean(1) + 1e-10)).cpu().numpy()
            m = min(len(db), len(raw))
            self._update_key(raw[:m], db[:m])
        else:
            self._update_key(raw)
        f0 = raw.copy()
        uv = f0 == 0
        if np.any(~uv):
            f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
        if self.legacy:                                    # round 3 stored already-shifted pitch
            f0 *= pow(2, self.key / 12)
        shift = self.new_frames
        self.cache_f0[:-shift] = self.cache_f0[shift:].clone()
        self.cache_f0[4 - len(f0):] = torch.from_numpy(f0[3:-1]).to(self.e.device)

    def _push(self, pcm: np.ndarray):
        n, zc = self.block, self.zc
        x = torch.from_numpy(np.ascontiguousarray(pcm, dtype=np.float32)).to(self.e.device)
        self.input_wav[:-n] = self.input_wav[n:].clone()
        self.input_wav[-n:] = x
        self.input_16k[:-self.block16] = self.input_16k[self.block16:].clone()
        self.input_16k[-160 * (n // zc + 1):] = self.to16k(self.input_wav[-n - 2 * zc:])[160:]

    @torch.no_grad()
    def prefill(self, pcm: np.ndarray) -> dict:
        """Fill the past-context buffers (and the pitch cache / estimate) with real speech; no output."""
        n = self.block
        pcm = np.asarray(pcm, dtype=np.float32)[-(self.extra + self.block):]
        k = len(pcm) // n
        with self.e.lock:
            for i in range(k):
                self.gate._track(level_db(pcm[i * n:(i + 1) * n]))
                self._push(pcm[i * n:(i + 1) * n])
                self._f0_step()
        return {"blocks": k, "locked": self.locked, "pitch_shift": self.key}

    def _coarse(self, f0):
        f0 = f0.float().to(self.e.device).squeeze()
        f0_mel = 1127 * torch.log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - self.f0_mel_min) * 254 / (self.f0_mel_max - self.f0_mel_min) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        return torch.round(f0_mel).long(), f0

    @torch.no_grad()
    def _infer(self) -> torch.Tensor:
        """One block through RVC (adapted from infer/rtrvc.py RVC.infer, MIT)."""
        e, v = self.e, self.v
        x = self.input_16k
        feats = (x.half() if e.is_half else x.float()).view(1, -1)
        pad = torch.zeros(feats.shape, dtype=torch.bool, device=e.device)
        feats = e.extract_hubert_features(e.hubert, feats, v["version"], padding_mask=pad)
        feats = torch.cat((feats, feats[:, -1:, :]), 1)
        ir = float(self.o["index_rate"])
        if v["index"] is not None and ir > 0:
            sh = self.skip_head // 2
            npy = feats[0][sh:].float().cpu().numpy()
            score, ix = v["index"].search(npy, k=8)
            if (ix >= 0).all():
                w = np.square(1 / np.maximum(score, 1e-9))
                w /= w.sum(axis=1, keepdims=True)
                npy = np.sum(v["big"][ix] * np.expand_dims(w, axis=2), axis=1)
                t = torch.from_numpy(npy).to(e.device, feats.dtype)
                feats[0][sh:] = t * ir + (1 - ir) * feats[0][sh:]
        p_len = x.shape[0] // 160
        if v["if_f0"] == 1:
            self._f0_step()
            fac = 1.0 if self.legacy else pow(2, self.key / 12)
            cp, cpf = self._coarse(self.cache_f0[-p_len:] * fac)
            cp, cpf = cp[None], cpf[None]
        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)[:, :p_len, :]
        p_len_t = torch.LongTensor([p_len]).to(e.device)
        sid = torch.LongTensor([0]).to(e.device)
        if v["if_f0"] == 1:
            out = v["net_g"].infer(feats, p_len_t, cp, cpf, sid,   # pitch stays float32, as upstream
                                   self.skip_head, self.return_length, self.return_length)[0]
        else:
            out = v["net_g"].infer(feats, p_len_t, sid, self.skip_head, self.return_length, self.return_length)[0]
        return out.squeeze().float()

    @torch.no_grad()
    def process(self, pcm: np.ndarray, drop: bool = False):
        e, n, zc = self.e, self.block, self.zc
        if len(pcm) != n:
            pcm = np.pad(pcm, (0, max(0, n - len(pcm))))[:n]
        self._push(pcm)

        active = self.gate.update(pcm)
        rms_db, gate = self.gate.rms_db, self.gate.gate_db
        if self.pending_key is not None and rms_db <= gate:      # pause: safe moment to correct the shift
            self.events.append({"type": "pitch", "event": "corrected", "from": self.key, "pitch_shift": self.pending_key})
            self.key, self.pending_key = self.pending_key, None
        gpu_ms = 0.0
        L = self.block + self.sola_buf + self.sola_search
        if drop or not active:
            wav = torch.zeros(L, device=e.device)
            if active and not self.locked:      # dropped while learning the pitch: still learn from it
                with e.lock:
                    self._f0_step()
            elif not self.legacy:               # keep the pitch cache in step with the audio buffers
                k = self.new_frames
                self.cache_f0[:-k] = self.cache_f0[k:].clone()
                self.cache_f0[-k:] = 0
        else:
            with e.lock:
                t = time.perf_counter()
                wav = self._infer()
                if e.device.type == "cuda":
                    torch.cuda.synchronize()
                gpu_ms = (time.perf_counter() - t) * 1000
            if len(wav) < L:
                wav = F.pad(wav, (0, L - len(wav)))
            if self.o["rms_mix_rate"] < 1:   # loudness follows the caller (RVC GUI "loudness factor")
                inp = self.input_wav[self.extra:][: len(wav)]
                win = 4 * zc
                r1 = F.avg_pool1d((inp ** 2)[None, None], win, zc, ceil_mode=True).sqrt()
                r2 = F.avg_pool1d((wav ** 2)[None, None], win, zc, ceil_mode=True).sqrt().clamp(min=1e-3)
                r1 = F.interpolate(r1, size=len(wav), mode="linear", align_corners=True)[0, 0]
                r2 = F.interpolate(r2, size=len(wav), mode="linear", align_corners=True)[0, 0]
                wav = wav * torch.pow(r1 / r2, 1.0 - float(self.o["rms_mix_rate"]))
        if not self.locked and bool(self.o["mute_until_pitch"]):
            wav = torch.zeros(L, device=e.device)   # pitch shift not known yet: silence, not a wrong pitch
        conv_in = wav[None, None, : self.sola_buf + self.sola_search]
        nom = F.conv1d(conv_in, self.sola_buffer[None, None, :])
        den = torch.sqrt(F.conv1d(conv_in ** 2, torch.ones(1, 1, self.sola_buf, device=e.device)) + 1e-8)
        off = int(torch.argmax(nom[0, 0] / den[0, 0]).item())
        wav = wav[off:].clone()
        wav[: self.sola_buf] *= self.fade_in
        wav[: self.sola_buf] += self.sola_buffer * self.fade_out
        self.sola_buffer[:] = wav[n: n + self.sola_buf]
        out = (wav[:n] * self.gain).clamp(-1, 1).cpu().numpy()
        ev, self.events = self.events, []
        return out, {"gpu_ms": gpu_ms, "gated": not active, "dropped": drop, "rms_db": rms_db, "gate_db": gate,
                     "pitch_shift": self.key, "pitch_locked": self.locked, "events": ev}
