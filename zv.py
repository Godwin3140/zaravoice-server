"""ZaraVoice server operator tool. Run through zv.bat:   .\\zv <command> ...      (`.\\zv <command> -h` for options)

Setting up and deploying
  secrets init <env> [--usage-url URL]      make the shared secret + settings, store them in Modal (once per env)
  secrets set <env> KEY=VALUE ...            change runtime settings (e.g. ZV_USAGE_URL=..., ZV_MAX_SESSION_S=...)
  secrets show <env>                         show the settings (the secret itself only with --reveal)
  secrets rotate <env> / finish-rotation <env>    change the shared secret without downtime (docs/OPERATIONS.md)
  deploy staging | deploy prod --yes         build + deploy, then prepare the fast wake-up snapshots
  prime <env>                                make the wake-up snapshots again (e.g. after adding presets)
Watching and stopping
  status [env]                               what is deployed and running (= costing money), health of each env
  stop-all [env] [--disable]                 stop every running container now (--disable: take the app offline)
  cost [env] [--for "this month"]            Modal's own bill for staging / prod
  logs <env>                                 follow the structured logs
Voices
  preset list|add|remove|train <env> ...     preset voices (shared, read-only for customers)
Testing with the real API (test tokens signed with the env's secret)
  token <env> --user U --action A [...]      print a token
  client <env> health|list|upload|status|wait|delete|live|usage ...
  loadtest <env> --voice V --streams 1 2 3 4 5 6     sessions per GPU (capacity)
  fakesite deploy                            the fake website (receives usage callbacks) for staging tests
  e2e staging                                full end-to-end test (upload -> ready -> live -> usage callbacks)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets as pysecrets
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
LOCAL = ROOT / ".zv"                 # local copies of settings + URLs (git-ignored; holds the shared secrets)
RESULTS = ROOT / "results"
PY = sys.executable
ENVS = ("staging", "prod")
RUNTIME_KEYS = ("ZV_SHARED_SECRET", "ZV_SHARED_SECRET_PREVIOUS", "ZV_USAGE_URL", "ZV_TOKEN_MAX_TTL_S",
                "ZV_CLOCK_SKEW_S", "ZV_MAX_SESSION_S", "ZV_RESUME_GRACE_S", "ZV_REPORT_EVERY_S", "ZV_MAX_UPLOAD_MB",
                "ZV_MAX_VOICES_PER_USER", "ZV_MAX_TRAININGS_PER_DAY", "ZV_TRAIN_STEPS", "ZV_TRAIN_MAX_S")


# ---------------- helpers ----------------
def modal(*args, check=True, capture=False, env=None):
    r = subprocess.run([PY, "-m", "modal", *args], cwd=ROOT, text=True, capture_output=capture,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})})
    if check and r.returncode != 0:
        if capture:
            print((r.stdout or "")[-3000:], (r.stderr or "")[-3000:])
        safe = [a if "=" not in a else a.split("=")[0] + "=***" for a in args]
        raise SystemExit(f"Modal command failed: modal {' '.join(safe)}")
    return r


def load(env: str) -> dict:
    p = LOCAL / f"{env}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save(env: str, cfg: dict):
    LOCAL.mkdir(exist_ok=True)
    (LOCAL / ".gitignore").write_text("*\n")
    (LOCAL / f"{env}.json").write_text(json.dumps(cfg, indent=1))


def need(env: str, what="urls") -> dict:
    cfg = load(env)
    if what == "urls" and not cfg.get("urls"):
        raise SystemExit(f"{env} is not deployed yet: run  .\\zv deploy {env}")
    if not cfg.get("settings", {}).get("ZV_SHARED_SECRET"):
        raise SystemExit(f"No settings for {env}: run  .\\zv secrets init {env}")
    return cfg


def audience(env: str) -> str:
    return f"zaravoice-{env}"


def push_secret(env: str, st: dict):
    kv = [f"{k}={v}" for k, v in st.items() if k in RUNTIME_KEYS and str(v) != ""]
    modal("secret", "create", "--force", f"zaravoice-{env}-secrets", *kv, capture=True)


def api_for(env: str):
    from zvclient.api import Api
    cfg = need(env)
    return Api(cfg["urls"]["api"], cfg["settings"]["ZV_SHARED_SECRET"], audience(env)), cfg


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


# ---------------- secrets ----------------
def cmd_secrets(a):
    env = a.env
    cfg = load(env)
    st = cfg.get("settings", {})
    if a.what == "init":
        if st.get("ZV_SHARED_SECRET") and not a.force:
            print(f"{env} already has settings (use --force to start again). Re-sending them to Modal.")
        else:
            st = {"ZV_SHARED_SECRET": pysecrets.token_urlsafe(48)}
        if a.usage_url is not None:
            st["ZV_USAGE_URL"] = a.usage_url
        cfg["settings"] = st
        save(env, cfg)
        push_secret(env, st)
        print(f"Modal secret 'zaravoice-{env}-secrets' saved. Shared secret for the ZaraFace website ({env}):")
        print(f"   {st['ZV_SHARED_SECRET']}")
        print("Keep it secret: put it in the website's server settings, never in the desktop app.")
    elif a.what == "set":
        for item in a.pairs:
            k, _, v = item.partition("=")
            if k not in RUNTIME_KEYS or k.startswith("ZV_SHARED_SECRET"):
                raise SystemExit(f"{k}: not a setting this tool sets (allowed: {', '.join(RUNTIME_KEYS[2:])})")
            if v == "":
                st.pop(k, None)
            else:
                st[k] = v
        cfg["settings"] = st
        save(env, cfg)
        push_secret(env, st)
        print(f"Saved. New containers use it; to apply at once:  .\\zv stop-all {env}")
    elif a.what == "show":
        for k, v in st.items():
            print(f"  {k} = {v if (a.reveal or 'SECRET' not in k) else v[:4] + '…(hidden)'}")
    elif a.what == "rotate":
        st["ZV_SHARED_SECRET_PREVIOUS"] = st["ZV_SHARED_SECRET"]
        st["ZV_SHARED_SECRET"] = pysecrets.token_urlsafe(48)
        cfg["settings"] = st
        save(env, cfg)
        push_secret(env, st)
        print("New shared secret (the server now accepts BOTH the new and the previous one):")
        print(f"   {st['ZV_SHARED_SECRET']}")
        print(f"1) Restart containers so they load it:  .\\zv stop-all {env}")
        print("2) Put the new secret in the website. 3) After 15 minutes:  .\\zv secrets finish-rotation " + env)
    elif a.what == "finish-rotation":
        st.pop("ZV_SHARED_SECRET_PREVIOUS", None)
        cfg["settings"] = st
        save(env, cfg)
        push_secret(env, st)
        print(f"Previous secret removed. Apply now:  .\\zv stop-all {env}")


# ---------------- deploy ----------------
def cmd_deploy(a):
    env = a.env
    if env == "prod" and not a.yes:
        raise SystemExit("Deploying PRODUCTION: add --yes to confirm (deploy and test staging first).")
    cfg = need(env, what="settings")
    push_secret(env, cfg["settings"])
    print(f"Deploying zaravoice-{env} (first build ~15-25 min, later ~1-2 min)...")
    t = time.time()
    if a.override:
        print(f"  with TEST override {a.override} (redeploy without --override afterwards)")
    modal("deploy", "modal_app.py", env={"ZV_ENV": env, "ZV_CONFIG_OVERRIDE": a.override or ""})
    import modal as m
    app = f"zaravoice-{env}"
    urls = {"api": m.Function.from_name(app, "api").get_web_url(),
            "live": m.Cls.from_name(app, "Live")().web.get_web_url()}
    cfg.update(urls=urls, deployed_at=now_iso(), deploy_s=round(time.time() - t), override=a.override or None)
    save(env, cfg)
    print(f"  API:  {urls['api']}\n  Live: {urls['live']}")
    if not a.no_prime:
        prime(env)
    print("Deployed. Nothing keeps running: GPUs start on demand and stop after their idle time.")


def prime(env: str):
    """A deploy throws the memory snapshots away; make them now so customers get the ~10 s wake-up."""
    import urllib.request
    from server.auth import make_token
    cfg = need(env)
    print("Preparing fast wake-up snapshots (live + trainer, ~2-3 min, about $0.05-0.10)...")
    out = {}
    tok = make_token(cfg["settings"]["ZV_SHARED_SECRET"], audience(env), "zv-operator", "live", "none",
                     "prime-" + uuid.uuid4().hex[:8], 0)

    def wake():
        t = time.time()
        with urllib.request.urlopen(cfg["urls"]["live"] + f"/v1/live/wake?token={tok}", timeout=600) as r:
            j = json.loads(r.read())
        out["live"] = {"s": round(time.time() - t, 1), "gpu": j.get("gpu"), "boot": j.get("boot")}

    def trainer():
        import modal as m
        t = time.time()
        r = m.Cls.from_name(f"zaravoice-{env}", "Trainer")().ping.remote()
        out["trainer"] = {"s": round(time.time() - t, 1), **r}

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as ex:
        fs = [ex.submit(wake), ex.submit(trainer)]
        for f in fs:
            try:
                f.result()
            except Exception as e:
                print(f"  (snapshot step failed: {type(e).__name__}: {str(e)[:200]})")
    for k, v in out.items():
        print(f"  {k}: ready in {v['s']} s on {v.get('gpu')}")
    if "trainer" in out and not out["trainer"].get("restore"):
        print("  WARNING: restoration (Resemble Enhance) did not load in the trainer; noisy samples will fail.")
    return out


# ---------------- status / stop / cost / logs ----------------
def _apps(env=None):
    r = modal("app", "list", "--json", capture=True)
    out = []
    for x in json.loads(r.stdout or "[]"):
        v = {k.lower().replace(" ", "_"): val for k, val in x.items()}
        name = v.get("description") or v.get("name") or ""
        if name.startswith("zaravoice-") and not name.startswith("zaravoice-lab") and (env is None or
                                                                                         name == f"zaravoice-{env}"):
            out.append({"name": name, "id": v.get("app_id") or v.get("id"), "state": v.get("state"),
                        "tasks": v.get("tasks")})
    return out


def _containers(env=None):
    r = modal("container", "list", "--json", capture=True)
    rows = json.loads(r.stdout or "[]")
    pat = f"zaravoice-{env}" if env else "zaravoice-"
    return [x for x in rows if any(pat in str(v) and "zaravoice-lab" not in str(v) for v in x.values())]


def cmd_status(a):
    envs = [a.env] if a.env else list(ENVS)
    for x in _apps():
        print(f"App {x['name']}: {x['state']} (running containers: {x['tasks']})")
    cont = _containers()
    print(f"Running containers (these cost money): {len(cont)}")
    for c in cont:
        print("   ", {k: v for k, v in c.items() if k.lower() in ("container id", "app name", "start time",
                                                                   "function name", "app id")})
    import urllib.request
    for env in envs:
        cfg = load(env)
        if not cfg.get("urls"):
            print(f"{env}: not deployed from this laptop")
            continue
        try:
            with urllib.request.urlopen(cfg["urls"]["api"] + "/v1/health", timeout=60) as r:
                h = json.loads(r.read())
            print(f"{env}: API ok; live sessions {h['stats'].get('live_sessions')}, voices being made "
                  f"{h['stats'].get('voices_in_progress')}, callbacks {h['stats'].get('outbox')}")
        except Exception as ex:
            print(f"{env}: health check failed ({type(ex).__name__})")


def cmd_stop_all(a):
    envs = [a.env] if a.env else list(ENVS)
    for env in envs:
        if a.disable:
            for x in _apps(env):
                print(f"Taking {x['name']} OFFLINE (redeploy to bring it back)...")
                modal("app", "stop", "-y", x["name"], check=False)
        for c in _containers(env):
            v = {k.lower().replace(" ", "_"): val for k, val in c.items()}
            cid = v.get("container_id") or v.get("task_id") or v.get("id")
            if cid:
                print(f"  stopping container {cid}")
                modal("container", "stop", "-y", cid, check=False, capture=True)
    time.sleep(3)
    left = [c for env in envs for c in _containers(env)]
    print("Nothing is running." if not left else f"Still stopping: {len(left)} container(s); check again soon.")


def cmd_cost(a):
    r = modal("billing", "report", "--for", a.period, "--json", capture=True, check=False)
    try:
        rows = json.loads(r.stdout)
    except Exception:
        raise SystemExit("Could not read Modal's billing report: " + (r.stdout + r.stderr)[-400:])
    tot = {}
    for x in rows:
        name = x.get("description", "")
        if name.startswith("zaravoice-") and (a.env is None or name in (f"zaravoice-{a.env}", "zaravoice-fakesite")):
            tot[name] = tot.get(name, 0.0) + float(x.get("cost", 0))
    allz = sum(float(x.get("cost", 0)) for x in rows)
    print(f"Modal cost, {a.period} (Modal's own billing report; the last hour may not be in it yet):")
    for k, v in sorted(tot.items()):
        print(f"   {k:<22} ${v:.2f}")
    print(f"   {'all of the workspace':<22} ${allz:.2f}")
    return tot


def cmd_logs(a):
    subprocess.run([PY, "-m", "modal", "app", "logs", f"zaravoice-{a.env}"], cwd=ROOT)


# ---------------- presets ----------------
def cmd_preset(a):
    import modal as m
    app = f"zaravoice-{a.env}"
    if a.what == "list":
        api, cfg = api_for(a.env)
        st, j = api.voices("zv-operator")
        for p in j.get("presets", []):
            print(f"  {p['voice_id']:<24} {'TEST ' if p.get('test') else ''}{p.get('label', '')}")
        return
    if a.what == "remove":
        print(m.Function.from_name(app, "remove_preset").remote(a.id))
        return
    meta = json.loads(Path(a.meta).read_text()) if a.meta else {}
    meta.setdefault("label", a.label or a.id)
    if a.test:
        meta["test"] = True
    for k in ("licence", "attribution", "description"):
        if getattr(a, k, None):
            meta[k] = getattr(a, k)
    if a.what == "add":
        import tempfile
        d = Path(a.dir)
        src = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        meta.setdefault("f0_median", src.get("f0_median"))
        meta["kind"] = "preset"
        meta.setdefault("model", {"engine": "rvc", "version": src.get("version", "v2"), "sr": src.get("sr")})
        vol = f"zaravoice-{a.env}-data"
        for f in ("model.pth", "model.index"):
            if (d / f).exists():
                print(f"  uploading {f} ({(d / f).stat().st_size / 1e6:.0f} MB)...")
                modal("volume", "put", "--force", vol, str(d / f), f"/presets/{a.id}/{f}", capture=True)
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "meta.json"
            mp.write_text(json.dumps(meta, indent=1))
            modal("volume", "put", "--force", vol, str(mp), f"/presets/{a.id}/meta.json", capture=True)
        print(f"Preset '{a.id}' installed in {a.env}. Run  .\\zv prime {a.env}  so the wake-up snapshot uses it.")
    elif a.what == "train":
        wavs = {Path(f).name: Path(f).read_bytes() for f in a.files}
        meta["kind"] = "preset"
        print(f"Training preset '{a.id}' from {len(wavs)} file(s) for {a.seconds} s on the trainer GPU...")
        print(m.Cls.from_name(app, "Trainer")().train_preset.remote(a.id, wavs, float(a.seconds), meta))


# ---------------- tokens / test client ----------------
def cmd_token(a):
    from server.auth import make_token
    cfg = need(a.env, what="settings")
    print(make_token(cfg["settings"]["ZV_SHARED_SECRET"], audience(a.env), a.user, a.action, a.voice, a.sid,
                     a.max_s, a.ttl))


def _p(x):
    print(json.dumps(x, indent=1)[:4000])


def cmd_client(a):
    api, cfg = api_for(a.env)
    user = a.user
    if a.what == "health":
        _p(api.health()[1])
    elif a.what == "list":
        _p(api.voices(user)[1])
    elif a.what == "upload":
        vid = a.voice or "v_" + uuid.uuid4().hex[:10]
        t = time.time()
        st, j = api.upload(user, vid, Path(a.file).read_bytes(), source=a.source)
        print(f"HTTP {st} in {time.time() - t:.1f} s")
        _p(j)
        if st == 202 and a.wait:
            v = api.wait_ready(user, vid, on_progress=lambda s, v: print(f"  {s:5.1f} s  {v.get('status')} "
                                                                       f"{v.get('stage')} {v.get('progress')}%"))
            print(f"Finished {time.time() - t:.1f} s after the upload started.")
            _p(v)
    elif a.what in ("status", "wait"):
        if a.what == "wait":
            _p(api.wait_ready(user, a.voice, on_progress=lambda s, v: print(f"  {s:5.1f} s {v.get('stage')}")))
        else:
            _p(api.voice(user, a.voice)[1])
    elif a.what == "delete":
        _p(api.delete(user, a.voice))
    elif a.what == "usage":
        _p(api.usage(a.day_from, a.day_to, a.for_user)[1])
    elif a.what == "live":
        from zvclient.live import load_48k, stream_file, summarize
        sid = a.sid or "s_" + uuid.uuid4().hex[:16]
        tok = api.token(user, "live", a.voice, sid, a.max_s)
        audio = load_48k(a.file, a.seconds)
        print(f"Streaming {len(audio) / 48000:.0f} s of {a.file} as voice {a.voice} (session {sid})...")
        r = asyncio.run(stream_file(cfg["urls"]["live"], tok, audio, src_f0=a.src_f0))
        s = summarize(r["chunks"])
        print(f"connect {r['connect_s']} s, ready {r['ready_s']} s, GPU {r['ready'].get('gpu')}")
        _p({**s, "error": r["error"], "ended": r["ended"]})
        if a.out and len(r["out"]):
            import soundfile as sf
            sf.write(a.out, r["out"], 48000)
            print(f"Converted voice saved: {a.out}")


def cmd_loadtest(a):
    import modal as m
    cfg = need(a.env)
    fn = m.Function.from_name(f"zaravoice-{a.env}", "loadtest")
    print(f"Capacity test on {a.env}: {a.streams} simultaneous sessions x {a.seconds} s (from a Modal machine "
          f"in the same region)...")
    res = fn.remote(cfg["urls"]["live"], a.voice, a.streams, a.seconds, a.chunk)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"loadtest_{a.env}_{a.tag or 'run'}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"env": a.env, "voice": a.voice, "seconds": a.seconds, "chunk": a.chunk,
                               "steps": res}, indent=1))
    best = max([s["streams"] for s in res if s.get("keeps_up")] or [0])
    print(f"Most sessions that kept up on one {res[0].get('gpu') if res else '?'}: {best}   ({out.name})")


def cmd_prime(a):
    prime(a.env)


def cmd_fakesite(a):
    modal("deploy", "modal_fakesite.py")
    import modal as m
    url = m.Function.from_name("zaravoice-fakesite", "web").get_web_url()
    cfg = load("staging")
    cfg["fakesite"] = url
    save("staging", cfg)
    print(f"Fake website: {url}\nUsage callback URL: {url}/zaravoice/usage")


def cmd_e2e(a):
    from tools.e2e import run
    run(a, ROOT, load, save, api_for)


# ---------------- main ----------------
def main():
    p = argparse.ArgumentParser(prog="zv", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("secrets")
    s.add_argument("what", choices=["init", "set", "show", "rotate", "finish-rotation"])
    s.add_argument("env", choices=ENVS)
    s.add_argument("pairs", nargs="*")
    s.add_argument("--usage-url", default=None)
    s.add_argument("--force", action="store_true")
    s.add_argument("--reveal", action="store_true")
    d = sub.add_parser("deploy")
    d.add_argument("env", choices=ENVS)
    d.add_argument("--yes", action="store_true")
    d.add_argument("--no-prime", action="store_true")
    d.add_argument("--override", default="", help='test only: JSON merged into config/<env>.json')
    st = sub.add_parser("status")
    st.add_argument("env", nargs="?", choices=ENVS)
    so = sub.add_parser("stop-all")
    so.add_argument("env", nargs="?", choices=ENVS)
    so.add_argument("--disable", action="store_true", help="also take the app offline (needs a redeploy)")
    c = sub.add_parser("cost")
    c.add_argument("env", nargs="?", choices=ENVS)
    c.add_argument("--for", dest="period", default="this month")
    lg = sub.add_parser("logs")
    lg.add_argument("env", choices=ENVS)
    pr = sub.add_parser("preset")
    pr.add_argument("what", choices=["list", "add", "remove", "train"])
    pr.add_argument("env", choices=ENVS)
    pr.add_argument("--id")
    pr.add_argument("--dir", help="add: folder with model.pth, model.index (and meta.json)")
    pr.add_argument("--files", nargs="*", help="train: licensed recordings (wav/flac)")
    pr.add_argument("--seconds", type=float, default=300, help="train: GPU training time (300 s ~ 950 steps)")
    pr.add_argument("--label")
    pr.add_argument("--licence")
    pr.add_argument("--attribution")
    pr.add_argument("--description")
    pr.add_argument("--meta", help="JSON file with the preset's description")
    pr.add_argument("--test", action="store_true", help="mark as a TEST preset")
    t = sub.add_parser("token")
    t.add_argument("env", choices=ENVS)
    t.add_argument("--user", required=True)
    t.add_argument("--action", required=True)
    t.add_argument("--voice")
    t.add_argument("--sid")
    t.add_argument("--max-s", type=float)
    t.add_argument("--ttl", type=float, default=600)
    cl = sub.add_parser("client")
    cl.add_argument("env", choices=ENVS)
    cl.add_argument("what", choices=["health", "list", "upload", "status", "wait", "delete", "live", "usage"])
    cl.add_argument("--user", default="test-user-1")
    cl.add_argument("--voice")
    cl.add_argument("--file")
    cl.add_argument("--source", default="upload", choices=["upload", "recording"])
    cl.add_argument("--wait", action="store_true")
    cl.add_argument("--sid")
    cl.add_argument("--max-s", type=float, default=600)
    cl.add_argument("--seconds", type=float, default=None)
    cl.add_argument("--src-f0", type=float, default=None)
    cl.add_argument("--out")
    cl.add_argument("--from", dest="day_from")
    cl.add_argument("--to", dest="day_to")
    cl.add_argument("--for-user")
    lt = sub.add_parser("loadtest")
    lt.add_argument("env", choices=ENVS)
    lt.add_argument("--voice", required=True)
    lt.add_argument("--streams", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    lt.add_argument("--seconds", type=float, default=45)
    lt.add_argument("--chunk", type=float, default=0.25)
    lt.add_argument("--tag", default="")
    pm = sub.add_parser("prime")
    pm.add_argument("env", choices=ENVS)
    fs = sub.add_parser("fakesite")
    fs.add_argument("what", choices=["deploy"])
    e = sub.add_parser("e2e")
    e.add_argument("env", choices=["staging"])
    e.add_argument("--skip-noisy", action="store_true")
    a = p.parse_args()
    {"secrets": cmd_secrets, "deploy": cmd_deploy, "status": cmd_status, "stop-all": cmd_stop_all, "cost": cmd_cost,
     "logs": cmd_logs, "preset": cmd_preset, "token": cmd_token, "client": cmd_client, "loadtest": cmd_loadtest,
     "fakesite": cmd_fakesite, "e2e": cmd_e2e, "prime": cmd_prime}[a.cmd](a)


if __name__ == "__main__":
    main()
