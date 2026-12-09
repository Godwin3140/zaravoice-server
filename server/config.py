"""Settings. Two kinds:

* DEPLOY settings (GPU types, region, container caps, keep-warm schedule): read from config/<env>.json when
  modal_app.py is deployed, because Modal needs them in its decorators. Change the file and redeploy.
* RUNTIME settings and secrets (shared secret, website callback URL, limits): environment variables, set in the
  Modal secret "zaravoice-<env>-secrets" (`zv secrets ...`). A container reads them when it starts, so a change
  takes effect for new containers (`zv stop-all <env>` makes every container pick it up at once).

Nothing here is ever logged or returned by an endpoint except through `public()`, which leaves the secrets out.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIRS = (ROOT / "config", Path("/opt/app/config"))
ENVS = ("staging", "prod")


def deploy_config(env: str) -> dict:
    """config/<env>.json (deploy-time settings)."""
    if env not in ENVS:
        raise ValueError(f"unknown environment {env!r} (use staging or prod)")
    for d in CONFIG_DIRS:
        p = d / f"{env}.json"
        if p.exists():
            cfg = json.loads(p.read_text())
            # operator tests only (e.g. the capacity test pins one GPU type): `zv deploy --override '{...}'`
            cfg.update(json.loads(os.environ.get("ZV_CONFIG_OVERRIDE") or "{}"))
            return cfg
    raise FileNotFoundError(f"config/{env}.json not found")


def _f(name: str, default: float) -> float:
    v = os.environ.get(name, "")
    return float(v) if v.strip() else float(default)


def _secrets() -> list:
    """Current shared secret first, then (during a rotation) the previous one."""
    out = []
    for n in ("ZV_SHARED_SECRET", "ZV_SHARED_SECRET_PREVIOUS"):
        v = os.environ.get(n, "").strip()
        if v:
            out.append(v)
    return out


@dataclass
class Settings:
    env: str = field(default_factory=lambda: os.environ.get("ZV_ENV", "staging"))
    secrets: list = field(default_factory=_secrets)
    usage_url: str = field(default_factory=lambda: os.environ.get("ZV_USAGE_URL", "").strip())
    token_max_ttl_s: float = field(default_factory=lambda: _f("ZV_TOKEN_MAX_TTL_S", 900))
    clock_skew_s: float = field(default_factory=lambda: _f("ZV_CLOCK_SKEW_S", 60))
    max_session_s: float = field(default_factory=lambda: _f("ZV_MAX_SESSION_S", 4 * 3600))
    resume_grace_s: float = field(default_factory=lambda: _f("ZV_RESUME_GRACE_S", 60))
    report_every_s: float = field(default_factory=lambda: _f("ZV_REPORT_EVERY_S", 30))
    max_upload_mb: float = field(default_factory=lambda: _f("ZV_MAX_UPLOAD_MB", 200))
    max_voices_per_user: int = field(default_factory=lambda: int(_f("ZV_MAX_VOICES_PER_USER", 10)))
    max_trainings_per_day: int = field(default_factory=lambda: int(_f("ZV_MAX_TRAININGS_PER_DAY", 10)))
    sessions_per_gpu: int = field(default_factory=lambda: int(_f("ZV_SESSIONS_PER_GPU", 4)))
    train_steps: int = field(default_factory=lambda: int(_f("ZV_TRAIN_STEPS", 100)))
    train_max_s: float = field(default_factory=lambda: _f("ZV_TRAIN_MAX_S", 60))

    @property
    def audience(self) -> str:
        return f"zaravoice-{self.env}"

    def public(self) -> dict:
        """Safe to show on the health endpoint: no secrets, no URLs with credentials."""
        return {"env": self.env, "usage_callbacks": bool(self.usage_url), "token_max_ttl_s": self.token_max_ttl_s,
                "max_session_s": self.max_session_s, "resume_grace_s": self.resume_grace_s,
                "report_every_s": self.report_every_s, "max_upload_mb": self.max_upload_mb,
                "max_voices_per_user": self.max_voices_per_user, "sessions_per_gpu": self.sessions_per_gpu,
                "secret_configured": bool(self.secrets), "secret_rotation_in_progress": len(self.secrets) > 1}


def settings() -> Settings:
    return Settings()
