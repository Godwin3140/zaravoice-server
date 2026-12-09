"""Restoration of noisy / echoey / phone-quality samples before quick RVC training (round 6's chosen method):
WPE de-reverberation (nara_wpe, MIT) then Resemble Enhance (denoise + enhance; code and weights MIT).

Round 6 result (quick RVC voice naturalness 1-5): room upload 1.43 -> 3.41, phone 2.20 -> 3.45, street 1.67 ->
3.69; about 3.2 s of A10 time per 20 s sample. Only used when the quality check says the sample is poor: on a
clean sample it changes little and lowers voice similarity a bit.

Runs inside the trainer container (same GPU job, same memory snapshot), so it adds seconds, not a machine start.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

RE_DIR = Path(os.environ.get("RESEMBLE_ENHANCE_DIR", "/models/resemble-enhance/enhancer_stage2"))


def wpe(x: np.ndarray) -> np.ndarray:
    from nara_wpe.utils import istft, stft
    from nara_wpe.wpe import wpe as _wpe
    y = stft(x[None], size=512, shift=128)
    z = _wpe(y.transpose(2, 0, 1), taps=10, delay=3, iterations=3).transpose(1, 2, 0)
    return istft(z, size=512, shift=128)[0][: len(x)].astype(np.float32)


def enhance(x: np.ndarray, sr: int, device: str = "cuda"):
    import torch
    from resemble_enhance.enhancer.inference import enhance as _enh
    y, osr = _enh(torch.from_numpy(np.ascontiguousarray(x, np.float32)), sr, device, nfe=64, solver="midpoint",
                  lambd=0.9, tau=0.5, run_dir=RE_DIR)
    return y.cpu().numpy().astype(np.float32), int(osr)


def restore(x: np.ndarray, sr: int) -> tuple:
    """-> (restored audio, its sample rate (44.1 kHz)). Peak-limited to -0.2 dBFS."""
    y, osr = enhance(wpe(np.asarray(x, np.float32)), sr)
    pk = float(np.abs(y).max()) if len(y) else 0.0
    if pk > 0.98:
        y = y * (0.98 / pk)
    return y, osr


def warmup(sr: int = 48000):
    """Load the models and run them once on 2 s of tone + noise (part of the trainer's memory snapshot)."""
    rng = np.random.default_rng(0)
    t = np.arange(2 * sr) / sr
    x = (0.1 * np.sin(2 * np.pi * 140 * t) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)
    restore(x, sr)
