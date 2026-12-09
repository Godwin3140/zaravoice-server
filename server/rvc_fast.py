"""Fast RVC v2 voice training, in ONE process with the models kept loaded (round 4).

Round 3 trained quick voices with RVC's own scripts: five separate programs, each loading its models again,
and a training loop that spends most of each "epoch" on bookkeeping when the sample is short (1 step per
0.9 s). This module does the same work in-process:

  prepare()  decode -> high-pass -> slice -> 3.7 s pieces -> RMVPE pitch + HuBERT features (GPU, < 2 s)
  train()    the same losses, optimiser and settings as RVC's train/train.py (mel L1 x45 + KL + adversarial +
             feature matching, AdamW 1e-4, fp16), with all data on the GPU and no data loader. It exports a
             normal RVC voice (model.pth, same format as RVC's own) at chosen moments of training time, so one
             run gives the whole quality-vs-training-time curve.
  index()    the faiss retrieval index, as RVC's train_index.py builds it.

Starting points: RVC's generic pretrained_v2 model (default), or an existing voice ("warm start": its
generator weights replace the generic ones; the parts a finished voice does not contain come from the
generic model).
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RVC_DIR = os.environ.get("RVC_DIR", "/opt/rvc")
os.environ.setdefault("RVC_CUDA_GRAPH", "0")   # variable-length pieces: CUDA graphs would only re-capture
CFG = {40000: "configs/v1/40k.json", 48000: "configs/v2/48k.json"}   # what RVC's web UI uses for v2


def _imports():
    if RVC_DIR not in sys.path:
        sys.path.insert(0, RVC_DIR)
    from infer.hubert import extract_hubert_features, hubert_audio_requires_normalization, load_hubert_model
    from infer.module import commons
    from infer.module.models import MultiPeriodDiscriminatorV2, SynthesizerTrnMs768NSFsid
    from infer.rmvpe import RMVPE
    from train.dataset.slicer2 import Slicer
    from train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
    from train.mel_processing import mel_spectrogram_torch, spec_to_mel_torch, spectrogram_torch
    return dict(extract=extract_hubert_features, needs_norm=hubert_audio_requires_normalization,
                load_hubert=load_hubert_model, commons=commons, D=MultiPeriodDiscriminatorV2,
                G=SynthesizerTrnMs768NSFsid, RMVPE=RMVPE, Slicer=Slicer, d_loss=discriminator_loss,
                fm_loss=feature_loss, g_loss=generator_loss, kl_loss=kl_loss, mel=mel_spectrogram_torch,
                spec2mel=spec_to_mel_torch, spec=spectrogram_torch)


class _Cfg(dict):
    __getattr__ = dict.__getitem__


def load_cfg(sr: int) -> _Cfg:
    c = json.loads(Path(RVC_DIR, CFG[sr]).read_text())
    return _Cfg(train=_Cfg(c["train"]), data=_Cfg(c["data"]), model=_Cfg(c["model"]))


class FastTrainer:
    """Holds HuBERT, RMVPE and the pretrained weights; train many voices without reloading."""

    def __init__(self, device: str = "cuda"):
        t = time.time()
        self.m = _imports()
        self.dev = torch.device(device)
        self.half = self.dev.type == "cuda"
        self.hubert = self.m["load_hubert"](self.dev, self.half)
        self.norm = bool(self.m["needs_norm"]())
        self.rmvpe = self.m["RMVPE"](os.path.join(RVC_DIR, "assets/rmvpe/rmvpe.pt"), is_half=self.half,
                                     device=str(self.dev))
        self.pre: dict = {}
        self.pretrained(40000)          # 48 kHz is loaded on first use (keeps the wake-up short)
        self.load_s = round(time.time() - t, 1)

    def warmup(self):
        """Run the sample-preparation code once on 3 s of noise (first-call set-up costs ~3 s otherwise)."""
        import soundfile as sf
        t = time.time()
        rng = np.random.default_rng(0)
        x = (0.1 * np.sin(2 * np.pi * 120 * np.arange(3 * 40000) / 40000) + 0.01 * rng.standard_normal(3 * 40000))
        b = io.BytesIO()
        sf.write(b, x.astype(np.float32), 40000, format="WAV")
        try:
            self.prepare({"w.wav": b.getvalue()}, 40000)
        except Exception:
            pass
        return round(time.time() - t, 1)

    def pretrained(self, sr: int):
        if sr not in self.pre:
            g = Path(RVC_DIR, f"assets/pretrained_v2/f0G{sr // 1000}k.pth")
            d = Path(RVC_DIR, f"assets/pretrained_v2/f0D{sr // 1000}k.pth")
            if not (g.exists() and d.exists()):
                raise ValueError(f"no pretrained model for {sr} Hz")
            self.pre[sr] = (torch.load(g, map_location="cpu")["model"], torch.load(d, map_location="cpu")["model"])
        return self.pre[sr]

    # ---------------- data ----------------
    def prepare(self, wavs: dict, sr: int = 40000, per: float = 3.7) -> dict:
        """wavs: {filename: audio file bytes}. Returns the training data, on the GPU."""
        import librosa
        import soundfile as sf
        from scipy import signal

        t = {}
        t0 = time.time()
        cfg = load_cfg(sr)
        bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=sr)
        slicer = self.m["Slicer"](sr=sr, threshold=-42, min_length=1500, min_interval=400, hop_size=15,
                                  max_sil_kept=500)
        pieces = []
        for _, b in sorted(wavs.items()):
            w, wsr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
            w = w.mean(axis=1)
            if wsr != sr:
                w = librosa.resample(w, orig_sr=wsr, target_sr=sr, res_type="soxr_hq")
            w = signal.lfilter(bh, ah, w).astype(np.float32)
            for chunk in slicer.slice(w):
                i, step, tail = 0, int(sr * (per - 0.3)), int(sr * (per + 0.3))
                while True:
                    s = step * i
                    i += 1
                    if len(chunk[s:]) > tail:
                        pieces.append(chunk[s:s + int(per * sr)])
                    else:
                        pieces.append(chunk[s:])
                        break
        out = []
        for p in pieces:
            mx = np.abs(p).max()
            if not np.isfinite(mx) or mx <= 0 or mx > 2.5 or len(p) < sr * 0.5:
                continue
            out.append((p / mx * (0.9 * 0.75) + 0.25 * p).astype(np.float32))
        t["slice_s"] = time.time() - t0
        if not out:
            raise ValueError("no usable speech found in the sample")

        t0 = time.time()
        items = []
        feats_all = []
        hop = cfg.data.hop_length
        with torch.no_grad():
            for p in out:
                x16 = librosa.resample(p, orig_sr=sr, target_sr=16000, res_type="soxr_hq").astype(np.float32)
                f0 = np.asarray(self.rmvpe.infer_from_audio(torch.from_numpy(x16).to(self.dev), thred=0.03),
                                dtype=np.float32)
                voiced = f0 > 0
                if voiced.sum() < 5:
                    continue
                f0_raw = f0.copy()
                f0[~voiced] = np.interp(np.where(~voiced)[0], np.where(voiced)[0], f0[voiced])
                src = torch.from_numpy(x16).to(self.dev).view(1, -1)
                if self.norm:
                    src = F.layer_norm(src, src.shape)
                ph = self.m["extract"](self.hubert, src.half() if self.half else src, "v2",
                                       padding_mask=torch.zeros_like(src, dtype=torch.bool))
                ph = ph.squeeze(0).float()
                feats_all.append(ph.cpu().numpy())
                ph = ph.repeat_interleave(2, dim=0)     # 50 -> 100 frames per second, as RVC's data loader
                wav = torch.from_numpy(p).to(self.dev).unsqueeze(0)
                spec = self.m["spec"](wav, cfg.data.filter_length, sr, hop, cfg.data.win_length,
                                      center=False).squeeze(0)
                n = min(ph.shape[0], spec.shape[-1], len(f0), 900)
                items.append(dict(phone=ph[:n], pitchf=torch.from_numpy(f0[:n]).to(self.dev),
                                  pitch=torch.from_numpy(self._coarse(f0[:n])).to(self.dev),
                                  spec=spec[:, :n], wav=wav[:, : n * hop], f0_raw=f0_raw))
        t["pitch_features_s"] = time.time() - t0
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        voiced = np.concatenate([it["f0_raw"] for it in items])
        voiced = voiced[voiced > 0]
        return dict(items=items, sr=sr, cfg=cfg, feats=np.concatenate(feats_all), times=t,
                    seconds=sum(it["wav"].shape[-1] for it in items) / sr,
                    f0_median=round(float(np.median(voiced)), 1))

    @staticmethod
    def _coarse(f0: np.ndarray) -> np.ndarray:
        lo, hi = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)
        m = 1127 * np.log(1 + f0 / 700)
        m[m > 0] = (m[m > 0] - lo) * 254 / (hi - lo) + 1
        m[m <= 1] = 1
        m[m > 255] = 255
        return np.rint(m).astype(np.int64)

    @staticmethod
    def _collate(items: list):
        B = len(items)
        dev = items[0]["phone"].device
        T = max(it["phone"].shape[0] for it in items)
        S = max(it["spec"].shape[-1] for it in items)
        W = max(it["wav"].shape[-1] for it in items)
        phone = torch.zeros(B, T, items[0]["phone"].shape[1], device=dev)
        pitch = torch.zeros(B, T, dtype=torch.long, device=dev)
        pitchf = torch.zeros(B, T, device=dev)
        spec = torch.zeros(B, items[0]["spec"].shape[0], S, device=dev)
        wav = torch.zeros(B, 1, W, device=dev)
        pl, sl = torch.zeros(B, dtype=torch.long, device=dev), torch.zeros(B, dtype=torch.long, device=dev)
        for i, it in enumerate(items):
            n = it["phone"].shape[0]
            phone[i, :n], pitch[i, :n], pitchf[i, :n] = it["phone"], it["pitch"], it["pitchf"]
            spec[i, :, : it["spec"].shape[-1]] = it["spec"]
            wav[i, :, : it["wav"].shape[-1]] = it["wav"]
            pl[i], sl[i] = n, it["spec"].shape[-1]
        return phone, pl, pitch, pitchf, spec, sl, wav, torch.zeros(B, dtype=torch.long, device=dev)

    # ---------------- training ----------------
    def train(self, data: dict, marks_s=(30, 45, 60, 90, 120), batch_size: int = 8, lr: float = 1e-4,
              warm_start: str | None = None, on_checkpoint=None, progress=None, max_steps: int = 100000,
              seed: int = 1234, stop_steps: int | None = None) -> dict:
        """Train; at each mark (seconds of training time) call on_checkpoint(mark_s, steps, ckpt).
        stop_steps (production): finish as soon as this many steps are done, even before the last mark, so a
        slower GPU type trains the same number of steps (quality) and a faster one finishes sooner."""
        m, sr, cfg = self.m, data["sr"], data["cfg"]
        g_state, d_state = self.pretrained(sr)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        t0 = time.time()
        hop, seg = cfg.data.hop_length, cfg.train.segment_size
        net_g = m["G"](cfg.data.filter_length // 2 + 1, seg // hop, **cfg.model, is_half=self.half,
                       sr=sr).to(self.dev)
        net_d = m["D"](cfg.model.use_spectral_norm).to(self.dev)
        net_g.load_state_dict(g_state)
        net_d.load_state_dict(d_state)
        if warm_start:
            w = torch.load(warm_start, map_location="cpu", weights_only=False)["weight"]
            own = net_g.state_dict()
            net_g.load_state_dict({k: (w[k].float() if k in w and w[k].shape == v.shape else v)
                                   for k, v in own.items()})
        opt_g = torch.optim.AdamW(net_g.parameters(), lr, betas=cfg.train.betas, eps=cfg.train.eps)
        opt_d = torch.optim.AdamW(net_d.parameters(), lr, betas=cfg.train.betas, eps=cfg.train.eps)
        scaler = torch.amp.GradScaler("cuda", enabled=self.half)
        net_g.train()
        net_d.train()
        items = data["items"]
        commons = m["commons"]
        marks = sorted(marks_s)
        saved, step, losses = [], 0, []
        setup_s = time.time() - t0
        t_train = time.time()
        while marks and step < max_steps:
            idx = rng.choice(len(items), size=batch_size, replace=len(items) < batch_size)
            phone, pl, pitch, pitchf, spec, sl, wave, sid = self._collate([items[i] for i in idx])
            with torch.autocast("cuda", enabled=self.half):
                y_hat, ids, _, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(phone, pl, pitch, pitchf,
                                                                                 spec, sl, sid)
                mel = m["spec2mel"](spec, cfg.data.filter_length, cfg.data.n_mel_channels, sr,
                                    cfg.data.mel_fmin, cfg.data.mel_fmax)
                y_mel = commons.slice_segments(mel, ids, seg // hop)
                with torch.autocast("cuda", enabled=False):
                    y_hat_mel = m["mel"](y_hat.float().squeeze(1), cfg.data.filter_length, cfg.data.n_mel_channels,
                                         sr, hop, cfg.data.win_length, cfg.data.mel_fmin, cfg.data.mel_fmax)
                if self.half:
                    y_hat_mel = y_hat_mel.half()
                wave = commons.slice_segments(wave, ids * hop, seg)
                y_d_r, y_d_g, _, _ = net_d(wave, y_hat.detach())
                with torch.autocast("cuda", enabled=False):
                    loss_d, _, _ = m["d_loss"](y_d_r, y_d_g)
            opt_d.zero_grad()
            scaler.scale(loss_d).backward()
            scaler.unscale_(opt_d)
            scaler.step(opt_d)
            with torch.autocast("cuda", enabled=self.half):
                y_d_r, y_d_g, fm_r, fm_g = net_d(wave, y_hat)
                with torch.autocast("cuda", enabled=False):
                    loss_mel = F.l1_loss(y_mel, y_hat_mel) * cfg.train.c_mel
                    loss_kl = m["kl_loss"](z_p, logs_q, m_p, logs_p, z_mask) * cfg.train.c_kl
                    loss_fm = m["fm_loss"](fm_r, fm_g)
                    loss_gen, _ = m["g_loss"](y_d_g)
                    loss_all = loss_gen + loss_fm + loss_mel + loss_kl
            opt_g.zero_grad()
            scaler.scale(loss_all).backward()
            scaler.unscale_(opt_g)
            scaler.step(opt_g)
            scaler.update()
            step += 1
            if step % 10 == 0:
                losses.append((step, round(float(loss_mel), 2)))
            el = time.time() - t_train
            if progress and step % 5 == 0:
                progress(el, step)
            while marks and (el >= marks[0] or (stop_steps and step >= stop_steps)):
                mk = marks.pop(0)
                ck = self.export(net_g, cfg, sr, f"{step} steps / {mk}s")
                saved.append({"mark_s": mk, "steps": step, "train_s": round(el, 1)})
                if on_checkpoint:
                    on_checkpoint(mk, step, ck)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        return {"setup_s": round(setup_s, 2), "steps": step, "train_s": round(time.time() - t_train, 1),
                "steps_per_s": round(step / max(1e-6, time.time() - t_train), 2), "checkpoints": saved,
                "mel_loss": losses[::max(1, len(losses) // 12)] + losses[-1:]}

    @staticmethod
    def export(net_g, cfg, sr: int, info: str) -> dict:
        """Same format as RVC's process_ckpt.savee (what the real-time engine loads)."""
        sd = {k: v.detach().half().cpu() for k, v in net_g.state_dict().items() if "enc_q" not in k}
        mc = cfg.model
        return {"weight": sd, "config": [cfg.data.filter_length // 2 + 1, 32, mc.inter_channels, mc.hidden_channels,
                                         mc.filter_channels, mc.n_heads, mc.n_layers, mc.kernel_size, mc.p_dropout,
                                         mc.resblock, mc.resblock_kernel_sizes, mc.resblock_dilation_sizes,
                                         mc.upsample_rates, mc.upsample_initial_channel, mc.upsample_kernel_sizes,
                                         mc.spk_embed_dim, mc.gin_channels, sr],
                "info": info, "sr": f"{sr // 1000}k", "f0": 1, "version": "v2"}

    @staticmethod
    def index(feats: np.ndarray, path: str):
        """faiss IVF index exactly as RVC's train_index.py (single speaker)."""
        import faiss
        big = feats.astype(np.float32)
        n_ivf = max(1, min(int(16 * math.sqrt(big.shape[0])), big.shape[0] // 39))
        idx = faiss.index_factory(768, f"IVF{n_ivf},Flat")
        faiss.extract_index_ivf(idx).nprobe = 1
        idx.train(big)
        for i in range(0, big.shape[0], 8192):
            idx.add(big[i:i + 8192])
        faiss.write_index(idx, path)


def save_voice(out_dir: str, name: str, ckpt: dict, meta: dict, feats: np.ndarray | None = None) -> dict:
    """Write one voice in the layout the real-time engine reads: <out_dir>/<name>/model.pth, model.index, meta."""
    t = time.time()
    d = Path(out_dir, name)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "model.pth.tmp"
    torch.save(ckpt, tmp)
    if feats is not None:
        FastTrainer.index(feats, str(d / "model.index"))
    elif (d / "model.index").exists():
        (d / "model.index").unlink()
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    os.replace(tmp, d / "model.pth")
    return {"save_s": round(time.time() - t, 2)}
