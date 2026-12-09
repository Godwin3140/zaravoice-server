"""The voice-making worker: (restoration) -> quick RVC training -> voice ready. Runs in the trainer container
class (modal_app.py `Trainer`), on its own GPUs, so making voices never slows live calls.

Stages and progress (also in GET /v1/voices/{id}):
  queued 0 -> preparing 5 -> restoring 10..25 (only poor samples) -> checking 28 -> training 30..90 -> saving 92
  -> ready 100           or   rejected (still too poor after restoration: no voice is made, the sample is deleted)
                         or   failed   (server error; the sample is kept so the voice can be re-made)
Quick training = round 4's fast trainer: ~100 steps (about 30 s on an A10), stopped by step count, so a slower GPU
type gives the same quality and a faster one finishes sooner (cap: ZV_TRAIN_MAX_S).
"""
from __future__ import annotations

import os
import shutil
import time

import numpy as np

from server import audio_io
from server.log import log


def progress_key(uid: str, vid: str) -> str:
    return f"{uid}/{vid}"


class Cancelled(Exception):
    pass


class VoiceWorker:
    def __init__(self, store, progress_kv, settings, with_restore: bool = True):
        t = time.time()
        from server.rvc_fast import FastTrainer
        self.store, self.kv, self.s = store, progress_kv, settings
        self.tr = FastTrainer()
        self.tr.warmup()
        self.restore_ok = False
        if with_restore:
            try:
                from server import restore
                restore.warmup()
                self.restore_ok = True
            except Exception as ex:      # the worker still makes voices from good samples
                import traceback
                log("restore_unavailable", level="error", error=f"{type(ex).__name__}: {str(ex)[:200]}",
                    where=traceback.format_exc()[-1500:])
        self.load_s = round(time.time() - t, 1)
        import torch
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    # ---- progress ----
    def _p(self, uid, vid, stage, progress, status="processing", **kv):
        key = progress_key(uid, vid)
        cur = self.kv.get(key) or {}
        if cur.get("cancelled"):
            raise Cancelled()
        self.kv.put(key, {**cur, "status": status, "stage": stage, "progress": int(progress),
                          "updated_at": time.time(), **kv})

    def process(self, uid: str, vid: str, train_flac: bytes, decision: dict, t_request: float = None) -> dict:
        t0 = time.time()
        T = {"queue_s": round(t0 - t_request, 1) if t_request else None}
        self.store.reload()
        meta = self.store.get_voice(uid, vid, reload=False) or {}
        try:
            self._p(uid, vid, "preparing", 5)
            x, sr = audio_io.from_bytes(train_flac)
            restored = False
            if decision.get("action") == "restore":
                if not self.restore_ok:
                    raise RuntimeError("restoration is not available on this worker")
                self._p(uid, vid, "restoring", 10)
                t = time.time()
                from server import restore
                from server.quality import check
                x, sr = restore.restore(x, sr)
                T["restore_s"] = round(time.time() - t, 1)
                restored = True
                self._p(uid, vid, "checking", 28)
                q2 = check(x, sr)
                meta["quality_after_restore"] = q2
                d2 = audio_io.decide_after_restore(q2)
                if d2["action"] == "reject":
                    return self._reject(uid, vid, meta, d2, q2, T, t_request)
            meta["restored"] = restored
            self._p(uid, vid, "training", 30)
            res = self._train(uid, vid, x, sr, T)
            self._p(uid, vid, "saving", 92)
            meta.update(status="ready", stage="ready", progress=100, ready_at=time.time(), error=None,
                        f0_median=res["f0_median"], model=res["model"])
            T["total_s"] = round(time.time() - t0, 1)
            if t_request:
                T["upload_to_ready_s"] = round(time.time() - t_request, 1)
            meta["timings"] = {**(meta.get("timings") or {}), **T}
            if (self.kv.get(progress_key(uid, vid)) or {}).get("cancelled"):
                raise Cancelled()
            self.store.save_meta(uid, vid, meta)          # writes meta.json and commits the volume
            self.kv.put(progress_key(uid, vid), {"status": "ready", "stage": "ready", "progress": 100,
                                                 "updated_at": time.time()})
            log("voice_ready", user=uid, voice=vid, restored=restored, gpu=self.gpu, **T,
                steps=res["model"]["steps"])
            return {"status": "ready", "timings": T, "model": res["model"], "restored": restored}
        except Cancelled:
            d = self.store.voice_dir(uid, vid)
            shutil.rmtree(d, ignore_errors=True)
            self.store.commit()
            log("voice_cancelled", user=uid, voice=vid)
            return {"status": "deleted"}
        except Exception as ex:
            msg = f"{type(ex).__name__}: {str(ex)[:300]}"
            log("voice_failed", level="error", user=uid, voice=vid, error=msg)
            meta.update(status="failed", stage="failed", error={"code": "TRAINING_FAILED",
                        "message": "The voice could not be made because of a server problem.",
                        "tip": "Try again later; the sample is kept."})
            try:
                if self.store.voice_dir(uid, vid).exists():
                    self.store.save_meta(uid, vid, meta)
                self.kv.put(progress_key(uid, vid), {"status": "failed", "stage": "failed", "progress": 0,
                                                     "error": meta["error"], "updated_at": time.time()})
            except Exception:
                pass
            return {"status": "failed", "error": msg}

    def _reject(self, uid, vid, meta, d, q, T, t_request):
        err = {"code": "SAMPLE_REJECTED", "reason": d["reason"], "message": d["message"], "tip": d["tip"]}
        shutil.rmtree(self.store.voice_dir(uid, vid), ignore_errors=True)     # no voice is made, sample deleted
        self.store.commit()
        self.kv.put(progress_key(uid, vid), {"status": "rejected", "stage": "rejected", "progress": 100,
                                             "error": err, "quality": meta.get("quality"),
                                             "quality_after_restore": q, "updated_at": time.time()})
        log("voice_rejected", user=uid, voice=vid, reason=d["reason"], score_after=q.get("score"), **T)
        return {"status": "rejected", "error": err, "timings": T}

    def _train(self, uid, vid, x, sr, T) -> dict:
        import io

        import soundfile as sf
        from server.rvc_fast import FastTrainer

        b = io.BytesIO()
        sf.write(b, x, sr, format="WAV", subtype="FLOAT")
        t = time.time()
        prep = self.tr.prepare({"sample.wav": b.getvalue()}, 40000)
        T["prepare_s"] = round(time.time() - t, 1)
        d = self.store.voice_dir(uid, vid)
        d.mkdir(parents=True, exist_ok=True)
        t = time.time()
        FastTrainer.index(prep["feats"], str(d / "model.index.tmp"))
        T["index_s"] = round(time.time() - t, 1)
        steps_goal = int(self.s.train_steps)
        cap = float(self.s.train_max_s)
        out = {}

        def on_ck(mark, steps, ck):
            out["ck"], out["steps"] = ck, steps

        def prog(el, st):
            self._p(uid, vid, "training", 30 + min(60, 60 * st / max(1, steps_goal)), step=st, of_steps=steps_goal)

        t = time.time()
        r = self.tr.train(prep, marks_s=[cap], batch_size=8, lr=1e-4, on_checkpoint=on_ck, progress=prog,
                          stop_steps=steps_goal)
        T["train_s"] = round(time.time() - t, 1)
        import torch
        tmp = d / "model.pth.tmp"
        torch.save(out["ck"], tmp)
        os.replace(d / "model.index.tmp", d / "model.index")
        os.replace(tmp, d / "model.pth")
        return {"f0_median": prep["f0_median"],
                "model": {"engine": "rvc", "version": "v2", "sr": 40000, "f0_median": prep["f0_median"],
                          "steps": out["steps"], "train_audio_s": round(prep["seconds"], 1), "gpu": self.gpu,
                          "trainer": "fast-quick"}}

    # ---- preset voices (operator only, `zv preset train`) ----
    def train_preset(self, vid: str, wavs: dict, seconds: float, meta: dict) -> dict:
        from server.rvc_fast import FastTrainer
        import torch
        t = time.time()
        prep = self.tr.prepare(wavs, 40000)
        d = self.store.preset_dir(vid)
        d.mkdir(parents=True, exist_ok=True)
        FastTrainer.index(prep["feats"], str(d / "model.index"))
        out = {}
        r = self.tr.train(prep, marks_s=[seconds], batch_size=8, lr=1e-4,
                          on_checkpoint=lambda m, s, ck: out.update(ck=ck, steps=s))
        torch.save(out["ck"], d / "model.pth")
        m = {**meta, "f0_median": prep["f0_median"], "model": {"engine": "rvc", "version": "v2", "sr": 40000,
             "steps": out["steps"], "train_audio_s": round(prep["seconds"], 1), "gpu": self.gpu,
             "trainer": "fast-preset", "train_s": r["train_s"]}, "created_at": time.time()}
        self.store.write_json(d / "meta.json", m)
        self.store.commit()
        return {"voice_id": vid, "seconds": round(time.time() - t, 1), **m["model"]}
