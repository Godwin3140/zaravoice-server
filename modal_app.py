"""ZaraVoice production voice server on Modal. ONE file, TWO apps: the environment comes from ZV_ENV.

  ZV_ENV=staging  ->  app "zaravoice-staging", volume "zaravoice-staging-data", secret "zaravoice-staging-secrets"
  ZV_ENV=prod     ->  app "zaravoice-prod",    volume "zaravoice-prod-data",    secret "zaravoice-prod-secrets"
Deploy with the tool, not by hand:  .\\zv deploy staging   /   .\\zv deploy prod
Deploy settings (GPU types, region, container caps, keep-warm): config/<env>.json. Secrets: `zv secrets`.

What runs (each scales to zero and has its own cap, so a bug cannot start an unlimited number of machines):
  api             CPU   HTTPS API: voices, uploads, usage, health (never wakes a GPU)        server/api.py
  Live            GPU   WebSocket live sessions, several per GPU, memory+GPU snapshot          server/live.py
  Trainer         GPU   restoration + quick RVC training, own GPUs (never slows live calls)    server/worker.py
  housekeeping    CPU   every 5 min: retry usage callbacks, close abandoned sessions, keep-warm schedule
  loadtest        CPU   operator tool: N simultaneous live sessions from inside the region (capacity test)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if Path("/opt/app").exists():
    sys.path.insert(0, "/opt/app")
from server.config import deploy_config  # noqa: E402

ENV = os.environ.get("ZV_ENV", "")
if ENV not in ("staging", "prod"):
    raise SystemExit("Set ZV_ENV to staging or prod (use `zv deploy staging|prod`).")
CFG = deploy_config(ENV)
APP_NAME = f"zaravoice-{ENV}"
SPG = int(CFG["sessions_per_gpu"])
REGION = CFG.get("region") or None
ROUTING = CFG.get("routing_region") or None

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(f"zaravoice-{ENV}-data", create_if_missing=True)
secret = modal.Secret.from_name(f"zaravoice-{ENV}-secrets")
ENV_VARS = {"ZV_ENV": ENV, "ZV_SESSIONS_PER_GPU": str(SPG), "PYTHONPATH": "/opt/app",
            "ZV_CONFIG_OVERRIDE": os.environ.get("ZV_CONFIG_OVERRIDE", "")}
_IGNORE = ["__pycache__", "*.pyc", "*.tmp"]

def _not_in_build(p) -> bool:
    """Docker build context = docker/ + server/__init__.py + config/ only. The server code is added on top at
    start-up (add_local_dir below), so a code change never rebuilds the 10 GB image."""
    p = Path(p)
    if p.is_absolute():
        try:
            p = p.relative_to(ROOT)
        except ValueError:
            return False
    parts = p.parts
    if not parts:
        return False
    if parts[0] == "docker" or parts[0] == "config":
        return False
    if parts[0] == "server":
        return len(parts) > 1 and parts[1] != "__init__.py"
    return True


gpu_image = (modal.Image.from_dockerfile(ROOT / "docker" / "Dockerfile", context_dir=ROOT, ignore=_not_in_build)
             .env(ENV_VARS))
train_image = (gpu_image
               .pip_install_from_requirements(str(ROOT / "docker" / "requirements-restore.txt"))
               .run_commands("pip install --no-cache-dir --no-deps resemble-enhance==0.0.1",
                             "HF_HUB_OFFLINE=0 python /opt/app/download_models.py restore")
               # Resemble Enhance imports DeepSpeed only for training its own models: an inference-only
               # stand-in (docker/stubs/deepspeed) replaces it, so DeepSpeed is not in the image at all.
               .add_local_dir(ROOT / "docker" / "stubs", "/opt/stubs", copy=True)
               .env({"PYTHONPATH": "/opt/app:/opt/stubs"}))
api_image = (modal.Image.debian_slim(python_version="3.11")
             .apt_install("libsndfile1")
             .pip_install("numpy==1.26.4", "scipy==1.13.1", "soundfile==0.12.1", "av==13.1.0", "fastapi==0.115.6",
                          "python-multipart==0.0.17", "websockets==13.1")
             .env(ENV_VARS))


def _code(img):
    return (img.add_local_dir(ROOT / "server", "/opt/app/server", ignore=_IGNORE)
            .add_local_dir(ROOT / "config", "/opt/app/config", ignore=_IGNORE))


gpu_image, train_image, api_image = _code(gpu_image), _code(train_image), _code(api_image)
bench_image = (api_image.add_local_dir(ROOT / "zvclient", "/opt/app/zvclient", ignore=_IGNORE)
               .add_local_file(ROOT / "tests" / "data" / "speech_60s.wav", "/opt/app/bench/speech_60s.wav"))


# ---------------- shared pieces (built inside containers) ----------------
def _services():
    """Settings, stores, outbox and ledger of this environment (inside a container)."""
    from server.config import settings
    from server.kv import modal_kvs
    from server.metering import Ledger, Outbox
    from server.storage import Store

    s = settings()
    kvs = modal_kvs(ENV)
    store = Store(Path("/data"), reload=vol.reload, commit=vol.commit)
    outbox = Outbox(kvs["outbox"], s.usage_url, s.secrets[0] if s.secrets else None, ENV)
    ledger = Ledger(kvs["sessions"], kvs["users"], outbox, s, save_record=store.save_usage)
    return s, kvs, store, outbox, ledger


def _info() -> dict:
    return {"container": os.environ.get("MODAL_TASK_ID", "")[-12:], "region": os.environ.get("MODAL_REGION"),
            "cloud": os.environ.get("MODAL_CLOUD_PROVIDER"), "app": APP_NAME}


SNAP = dict(enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})


# ---------------- live (GPU) ----------------
@app.cls(image=gpu_image, gpu=CFG["live_gpus"], region=REGION, routing_region=ROUTING, volumes={"/data": vol},
         secrets=[secret], cpu=2.0, memory=8192, min_containers=0, max_containers=int(CFG["live_max_containers"]),
         scaledown_window=int(CFG["live_idle_s"]), timeout=int(CFG["live_timeout_s"]), **SNAP)
@modal.concurrent(max_inputs=SPG + 1, target_inputs=SPG)   # one extra slot answers "BUSY" instead of queueing
class Live:
    @modal.enter(snap=True)
    def load(self):
        """Loaded once, saved in the snapshot: RVC models on the GPU, warmed up with a preset voice."""
        t = time.time()
        from server.rvc_engine import Engine
        self.engine = Engine()
        self.boot = {"engine_load_s": round(time.time() - t, 1)}
        t = time.time()
        try:
            import numpy as np
            from server.rvc_engine import Session
            pre = sorted(p for p in Path("/data/presets").iterdir() if (p / "model.pth").exists())
            for ch in (0.25, 0.15):
                s = Session(self.engine, f"p/{pre[0].name}", pre[0], ch, auto_gate=False, gate_db=-1000)
                for _ in range(3):
                    s.process((np.random.randn(s.block) * 0.05).astype(np.float32))
            self.engine.voices.clear()
        except Exception as ex:
            print(f"warm-up skipped: {type(ex).__name__}: {ex}", flush=True)
        self.boot["warmup_s"] = round(time.time() - t, 1)
        self.boot["snapshot_made_at"] = time.time()

    @modal.enter(snap=False)
    def start(self):
        """Every container start (also after a snapshot restore): fresh settings and secrets, fresh volume view."""
        from server.live import create_live
        try:
            vol.reload()
        except Exception:
            pass
        s, kvs, store, outbox, ledger = _services()
        self.outbox = outbox
        self.boot["restored_after_s"] = round(time.time() - self.boot["snapshot_made_at"], 1)
        self.web_app = create_live(self.engine, store, ledger, s, info=lambda: {**_info(), "boot": self.boot})

    @modal.exit()
    def bye(self):
        try:
            self.outbox.flush()
        except Exception:
            pass

    @modal.asgi_app(label=f"{APP_NAME}-live")
    def web(self):
        return self.web_app


# ---------------- trainer (GPU) ----------------
@app.cls(image=train_image, gpu=CFG["train_gpus"], region=REGION, volumes={"/data": vol}, secrets=[secret],
         cpu=4.0, memory=16384, min_containers=0, max_containers=int(CFG["train_max_containers"]),
         scaledown_window=int(CFG["train_idle_s"]), timeout=1800, **SNAP)
class Trainer:
    @modal.enter(snap=True)
    def load(self):
        from server.config import settings
        from server.kv import ModalKV
        from server.storage import Store
        from server.worker import VoiceWorker
        store = Store(Path("/data"), reload=vol.reload, commit=vol.commit)
        self.worker = VoiceWorker(store, ModalKV(f"zaravoice-{ENV}-progress"), settings())

    @modal.enter(snap=False)
    def start(self):
        from server.config import settings
        self.worker.s = settings()

    @modal.method()
    def make_voice(self, uid: str, vid: str, train_flac: bytes, decision: dict, t_request: float = None) -> dict:
        return self.worker.process(uid, vid, train_flac, decision, t_request)

    @modal.method()
    def train_preset(self, vid: str, wavs: dict, seconds: float, meta: dict) -> dict:
        return self.worker.train_preset(vid, wavs, seconds, meta)

    @modal.method()
    def ping(self) -> dict:
        return {"gpu": self.worker.gpu, "restore": self.worker.restore_ok, "load_s": self.worker.load_s}


# ---------------- API (CPU) ----------------
_LIVE_URL = {}


def _live_url():
    if "u" not in _LIVE_URL:
        try:
            _LIVE_URL["u"] = Live().web.get_web_url()
        except Exception:
            return None
    return _LIVE_URL["u"]


@app.function(image=api_image, region=REGION, routing_region=ROUTING, volumes={"/data": vol}, secrets=[secret],
              cpu=1.0, memory=2048, min_containers=0, max_containers=int(CFG["api_max_containers"]),
              scaledown_window=300, timeout=600)
@modal.concurrent(max_inputs=16)
@modal.asgi_app(label=f"{APP_NAME}-api")
def api():
    from server.api import create_api
    s, kvs, store, outbox, ledger = _services()

    def spawn(uid, vid, flac, decision, t_request):
        Trainer().make_voice.spawn(uid, vid, flac, decision, t_request)

    return create_api(store, kvs, s, outbox, ledger, spawn,
                      info=lambda: {**_info(), "live_url": _live_url(), "deploy": _public_cfg()})


def _public_cfg() -> dict:
    return {k: CFG[k] for k in ("region", "live_gpus", "train_gpus", "sessions_per_gpu", "live_max_containers",
                                "train_max_containers", "warm")}


# ---------------- housekeeping (CPU, every 5 minutes) ----------------
@app.function(image=api_image, region=REGION, volumes={"/data": vol}, secrets=[secret], cpu=0.25, memory=512,
              timeout=240, schedule=modal.Period(minutes=5), max_containers=1)
def housekeeping() -> dict:
    s, kvs, store, outbox, ledger = _services()
    out = {"sweep": ledger.sweep(), "outbox": outbox.flush()}
    out["warm"] = apply_warm_schedule(kvs)
    from server.log import log
    log("housekeeping", **{k: v for k, v in out.items()})
    return out


def warm_wanted(now: float = None) -> int:
    w = CFG.get("warm") or {}
    if not w.get("enabled"):
        return 0
    t = time.gmtime(now or time.time())
    h0, h1 = w.get("hours_utc", [0, 24])
    return int(w.get("min_containers", 1)) if (t.tm_wday in w.get("weekdays", range(7)) and h0 <= t.tm_hour < h1) else 0


def apply_warm_schedule(kvs) -> dict:
    want = warm_wanted()
    last = kvs["limits"].get("warm_applied")
    deploy_id = os.environ.get("MODAL_IMAGE_ID", "")
    if last and last.get("n") == want and last.get("deploy") == deploy_id and want == 0:
        return {"min_containers": want, "changed": False}
    try:
        Live().update_autoscaler(min_containers=want)
        kvs["limits"].put("warm_applied", {"n": want, "at": time.time(), "deploy": deploy_id})
        return {"min_containers": want, "changed": last is None or last.get("n") != want}
    except Exception as ex:
        return {"error": type(ex).__name__}


# ---------------- operator tools ----------------
@app.function(image=bench_image, region=REGION, secrets=[secret], cpu=4.0, memory=4096, timeout=1800,
              max_containers=1)
def loadtest(live_url: str, voice_id: str, streams: list, seconds: float = 45.0, chunk: float = 0.25) -> list:
    """Capacity test from inside the region: for each N in `streams`, N simultaneous sessions stream real speech
    in real time to ONE live container; reports keep-up, delay and GPU time. Uses test users loadtest-<i>."""
    import asyncio
    from server.config import settings
    from zvclient.loadtest import run_steps
    s = settings()
    return asyncio.run(run_steps(live_url, s.secrets[0], s.audience, voice_id, streams, seconds, chunk,
                                 "/opt/app/bench/speech_60s.wav"))


@app.function(image=api_image, volumes={"/data": vol}, timeout=600)
def remove_preset(vid: str) -> bool:
    import shutil
    d = Path("/data/presets") / vid
    if not d.exists():
        return False
    shutil.rmtree(d)
    vol.commit()
    return True
