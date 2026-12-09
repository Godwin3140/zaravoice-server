import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SECRET = "test-secret-0123456789abcdef"
AUD = "zaravoice-staging"


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("ZV_ENV", "staging")
    monkeypatch.setenv("ZV_SHARED_SECRET", SECRET)
    monkeypatch.delenv("ZV_SHARED_SECRET_PREVIOUS", raising=False)
    monkeypatch.setenv("ZV_USAGE_URL", "https://website.example/zaravoice/usage")
    monkeypatch.setenv("ZV_RESUME_GRACE_S", "60")
    monkeypatch.setenv("ZV_SESSIONS_PER_GPU", "2")
    from server.config import settings as s
    return s()


class FakeWebsite:
    """Records callbacks; can be told to fail."""

    def __init__(self):
        self.calls, self.fail, self.raise_ = [], 0, False

    def __call__(self, url, body, headers):
        import json
        from server.auth import SIG_HEADER, verify_body
        assert verify_body(body, headers[SIG_HEADER], [SECRET])
        if self.raise_:
            raise OSError("unreachable")
        if self.fail > 0:
            self.fail -= 1
            return 503
        self.calls.append(json.loads(body))
        return 200

    def billed(self):
        """What a correct website bills: unique event ids, highest cumulative seconds per session."""
        seen, out = set(), {}
        for e in self.calls:
            if e["event_id"] in seen:
                continue
            seen.add(e["event_id"])
            out[e["session_id"]] = max(out.get(e["session_id"], 0), e["seconds_used"])
        return out


@pytest.fixture
def website():
    return FakeWebsite()


@pytest.fixture
def stack(settings, website, tmp_path):
    from server.kv import memory_kvs
    from server.metering import Ledger, Outbox
    from server.storage import Store
    kvs = memory_kvs()
    store = Store(tmp_path / "data")
    outbox = Outbox(kvs["outbox"], settings.usage_url, SECRET, "staging", post=website)
    ledger = Ledger(kvs["sessions"], kvs["users"], outbox, settings, save_record=store.save_usage)
    return {"settings": settings, "kvs": kvs, "store": store, "outbox": outbox, "ledger": ledger,
            "website": website, "root": tmp_path / "data"}


def tok(user, action, voice=None, sid=None, max_s=None, ttl=600, now=None, secret=SECRET, aud=AUD):
    from server.auth import make_token
    return make_token(secret, aud, user, action, voice, sid, max_s, ttl, now)


def make_voice(root: Path, user: str, vid: str, status="ready"):
    import json
    d = root / "users" / user / "voices" / vid
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.pth").write_bytes(b"model")
    (d / "model.index").write_bytes(b"index")
    (d / "sample.flac").write_bytes(b"flac")
    (d / "meta.json").write_text(json.dumps({"voice_id": vid, "kind": "custom", "status": status, "created_at": 1}))
    return d


def make_preset(root: Path, vid: str):
    import json
    d = root / "presets" / vid
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.pth").write_bytes(b"model")
    (d / "meta.json").write_text(json.dumps({"label": "TEST preset", "test": True, "f0_median": 110}))
    return d
