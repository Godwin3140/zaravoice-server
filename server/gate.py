"""Speech / silence decision for the live engines, relative to the caller's own background noise (round 5).

Round 4 used a fixed -50 dB gate (Seed-VC) or max(-50, min(noise + 12, -40)) (RVC), and RVC only counted
10 ms frames louder than -45 dB as speech when it learned the caller's pitch. A quiet laptop microphone
(measured here: background noise -76 dB, Windows noise suppression on) can deliver normal speech below those
levels, so the gate treated the whole session as silence and RVC never learned the pitch -> nothing was heard.

Now everything is relative to the measured noise floor:
* noise floor = the quietest recent chunk (digital silence below -100 dB, e.g. a device that has just opened,
  is ignored), creeping up slowly if the noise gets louder;
* auto gate = noise floor + 10 dB, kept between -66 dB and -40 dB;
* a manual gate (auto=False) is used as given.
"""
from __future__ import annotations

import math

import numpy as np

AUTO_MARGIN_DB = 10.0
AUTO_MIN_DB, AUTO_MAX_DB = -66.0, -40.0
FLOOR_START_DB = -70.0


def level_db(pcm: np.ndarray) -> float:
    return 20 * math.log10(float(np.sqrt(np.mean(np.asarray(pcm, np.float64) ** 2))) + 1e-9)


class Gate:
    def __init__(self, gate_db: float = -50.0, auto: bool = True, hang_blocks: int = 2):
        self.manual = float(gate_db)
        self.auto = bool(auto)
        self.hang_blocks = max(1, int(hang_blocks))
        self.hang_left = 0
        self.floor_db = None
        self.gate_db = self.manual
        self.rms_db = -120.0

    def threshold(self) -> float:
        if not self.auto:
            return self.manual
        f = FLOOR_START_DB if self.floor_db is None else self.floor_db
        return float(min(max(f + AUTO_MARGIN_DB, AUTO_MIN_DB), AUTO_MAX_DB))

    def _track(self, db: float):
        if db < -100:                        # digital silence: says nothing about the room
            return
        if self.floor_db is None:
            self.floor_db = min(db, FLOOR_START_DB)
        elif db < self.floor_db:
            self.floor_db = db
        elif db < self.floor_db + 6:
            self.floor_db += 0.05 * (db - self.floor_db)
        else:
            self.floor_db += 0.002 * (db - self.floor_db)   # very slow drift up (noise got louder)

    def update(self, pcm: np.ndarray) -> bool:
        """Returns True if this chunk should be converted (speech, or within the hang time after speech)."""
        db = level_db(pcm)
        self.rms_db = db
        self._track(db)
        self.gate_db = self.threshold()
        if db > self.gate_db:
            self.hang_left = self.hang_blocks
        elif self.hang_left > 0:
            self.hang_left -= 1
        return self.hang_left > 0

    def speech_frame_db(self) -> float:
        """10 ms frames louder than this count as speech when measuring the caller's pitch."""
        f = FLOOR_START_DB if self.floor_db is None else self.floor_db
        return float(min(max(f + 15.0, -62.0), -32.0))
