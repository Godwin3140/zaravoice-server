"""The HTTP API end to end in-process (no GPU): upload -> queued -> (fake trainer) -> ready, ownership, deletion,
usage listing, errors."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import make_preset, make_voice, tok

DATA = Path(__file__).parent / "data"


@pytest.fixture
def api(stack):
    from server.api import create_api
    spawned = []

    def spawn(uid, vid, flac, decision, t_request):
        spawned.append((uid, vid, len(flac), decision["action"]))

    app = create_api(stack["store"], stack["kvs"], stack["settings"], stack["outbox"], stack["ledger"], spawn)
    c = TestClient(app)
    c.spawned = spawned
    c.stack = stack
    return c


def H(t):
    return {"Authorization": f"Bearer {t}"}


def test_health_has_no_secrets(api):
    r = api.get("/v1/health")
    assert r.status_code == 200
    txt = r.text
    assert "test-secret" not in txt and "website.example" not in txt
    assert r.json()["settings"]["secret_configured"] is True


def test_requires_signed_token(api):
    assert api.get("/v1/voices").status_code == 401
    r = api.get("/v1/voices", headers=H("garbage"))
    assert r.status_code == 401 and r.json()["error"]["code"] == "BAD_TOKEN"
    r = api.get("/v1/voices", headers=H(tok("alice", "voice_read", secret="wrong")))
    assert r.status_code == 401
    r = api.get("/v1/voices", headers=H(tok("alice", "live", "v1", "sess-12345678", 60)))
    assert r.status_code == 403 and r.json()["error"]["code"] == "FORBIDDEN"
    import time
    r = api.get("/v1/voices", headers=H(tok("alice", "voice_read", ttl=60, now=time.time() - 300)))
    assert r.json()["error"]["code"] == "TOKEN_EXPIRED"


def test_upload_good_sample(api):
    body = (DATA / "up3752_20s.wav").read_bytes()
    r = api.post("/v1/voices?source=recording", content=body, headers=H(tok("alice", "voice_upload", "v_new1")))
    assert r.status_code == 202, r.text
    j = r.json()
    assert j["voice"]["status"] == "processing" and j["voice"]["quality"]["verdict"] in ("great", "ok")
    assert api.spawned == [("alice", "v_new1", api.spawned[0][2], "train")]
    root = api.stack["root"] / "users" / "alice" / "voices" / "v_new1"
    assert (root / "sample.flac").exists() and json.loads((root / "meta.json").read_text())["source"] == "recording"
    # status with the upload token (same voice) and with a read token
    r = api.get("/v1/voices/v_new1", headers=H(tok("alice", "voice_upload", "v_new1")))
    assert r.json()["stage"] == "queued"
    # same id twice -> refused
    r = api.post("/v1/voices", content=body, headers=H(tok("alice", "voice_upload", "v_new1")))
    assert r.status_code == 409 and r.json()["error"]["code"] == "VOICE_EXISTS"


def test_upload_multipart(api):
    body = (DATA / "up3752_20s.wav").read_bytes()
    r = api.post("/v1/voices", files={"file": ("me.wav", body, "audio/wav")}, data={"source": "upload"},
                 headers=H(tok("alice", "voice_upload", "v_mp")))
    assert r.status_code == 202, r.text


def test_upload_rejected_with_reason_and_tip(api):
    import io

    import numpy as np
    import soundfile as sf
    from server import audio_io
    x = audio_io.decode_file(str(DATA / "up3752_20s.wav"))[: 48000 * 5]
    b = io.BytesIO()
    sf.write(b, x, 48000, format="WAV")
    r = api.post("/v1/voices", content=b.getvalue(), headers=H(tok("alice", "voice_upload", "v_short")))
    assert r.status_code == 422
    e = r.json()["error"]
    assert e["code"] == "SAMPLE_REJECTED" and e["reason"] == "TOO_SHORT" and e["tip"] and e["quality"]["score"] >= 0
    assert not (api.stack["root"] / "users" / "alice" / "voices" / "v_short").exists()    # no voice made
    assert api.spawned == []
    r = api.post("/v1/voices", content=b"not audio" * 50, headers=H(tok("alice", "voice_upload", "v_bad")))
    assert r.status_code == 422 and r.json()["error"]["code"] == "UNREADABLE_FILE"


def test_upload_too_large(api):
    api.stack["settings"].max_upload_mb = 0.01
    r = api.post("/v1/voices", content=b"0" * 20000, headers=H(tok("alice", "voice_upload", "v_big")))
    assert r.status_code == 413 and r.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_voice_limit(api):
    api.stack["settings"].max_voices_per_user = 1
    make_voice(api.stack["root"], "alice", "v_old")
    r = api.post("/v1/voices", content=b"x", headers=H(tok("alice", "voice_upload", "v_2")))
    assert r.status_code == 409 and r.json()["error"]["code"] == "VOICE_LIMIT"


def test_list_and_ownership(api):
    root = api.stack["root"]
    make_voice(root, "alice", "v1")
    make_voice(root, "bob", "v_bob")
    make_preset(root, "test_preset")
    j = api.get("/v1/voices", headers=H(tok("alice", "voice_read"))).json()
    assert [v["voice_id"] for v in j["voices"]] == ["v1"]
    assert [p["voice_id"] for p in j["presets"]] == ["test_preset"] and j["presets"][0]["test"] is True
    # alice cannot see, delete or upload over bob's voice
    assert api.get("/v1/voices/v_bob", headers=H(tok("alice", "voice_read"))).status_code == 404
    assert api.delete("/v1/voices/v_bob", headers=H(tok("alice", "voice_delete", "v_bob"))).status_code == 404
    assert (root / "users" / "bob" / "voices" / "v_bob" / "model.pth").exists()
    # a token for one voice cannot be used for another
    r = api.delete("/v1/voices/v1", headers=H(tok("alice", "voice_delete", "v_other")))
    assert r.status_code == 403
    # presets cannot be deleted or overwritten
    assert api.delete("/v1/voices/test_preset", headers=H(tok("alice", "voice_delete", "test_preset"))).status_code == 403
    r = api.post("/v1/voices", content=b"x", headers=H(tok("alice", "voice_upload", "test_preset")))
    assert r.status_code == 409


def test_delete_removes_sample_and_model(api):
    d = make_voice(api.stack["root"], "alice", "v1")
    r = api.delete("/v1/voices/v1", headers=H(tok("alice", "voice_delete", "v1")))
    assert r.status_code == 200 and r.json()["sample_deleted"] and r.json()["model_deleted"]
    assert not d.exists()
    assert api.get("/v1/voices/v1", headers=H(tok("alice", "voice_read"))).status_code == 404


def test_delete_during_training_cancels(api):
    body = (DATA / "up3752_20s.wav").read_bytes()
    api.post("/v1/voices", content=body, headers=H(tok("alice", "voice_upload", "v_t")))
    api.delete("/v1/voices/v_t", headers=H(tok("alice", "voice_delete", "v_t")))
    assert api.stack["kvs"]["progress"].get("alice/v_t")["cancelled"] is True


def test_progress_is_merged(api):
    make_voice(api.stack["root"], "alice", "v_p", status="processing")
    api.stack["kvs"]["progress"].put("alice/v_p", {"status": "processing", "stage": "training", "progress": 55})
    j = api.get("/v1/voices/v_p", headers=H(tok("alice", "voice_read"))).json()
    assert (j["stage"], j["progress"]) == ("training", 55)


def test_finished_voice_is_read_fresh_from_the_volume(api):
    """The trainer writes the final meta.json from another container: this container's copy is stale until it
    reloads the volume. Status 'ready' must come with the trainer's fields (restored, model ...)."""
    d = make_voice(api.stack["root"], "alice", "v_f", status="processing")
    final = {"voice_id": "v_f", "kind": "custom", "status": "ready", "stage": "ready", "progress": 100,
             "restored": True, "quality_after_restore": {"score": 80}, "model": {"steps": 100}, "created_at": 1}
    store = api.stack["store"]
    store._reload = lambda: (d / "meta.json").write_text(json.dumps(final))     # the volume catches up on reload
    api.stack["kvs"]["progress"].put("alice/v_f", {"status": "ready", "stage": "ready", "progress": 100})
    j = api.get("/v1/voices/v_f", headers=H(tok("alice", "voice_read"))).json()
    assert j["status"] == "ready" and j["restored"] is True and j["model"]["steps"] == 100
    assert j["quality_after_restore"]["score"] == 80


def test_rejected_after_restore_is_reported(api):
    api.stack["kvs"]["progress"].put("alice/v_r", {"status": "rejected", "stage": "rejected", "progress": 100,
                                                   "error": {"code": "SAMPLE_REJECTED", "reason": "TOO_NOISY",
                                                             "tip": "quieter"}})
    j = api.get("/v1/voices/v_r", headers=H(tok("alice", "voice_read"))).json()
    assert j["status"] == "rejected" and j["error"]["reason"] == "TOO_NOISY"


def test_usage_endpoint(api):
    from server.auth import verify
    from conftest import AUD, SECRET
    L = api.stack["ledger"]
    L.open(verify(tok("alice", "live", "v1", "sess-usage001", 600), [SECRET], AUD))
    L.end("sess-usage001", 1, "client_stop", 42.0)
    L.open(verify(tok("bob", "live", "v2", "sess-usage002", 600), [SECRET], AUD))
    assert api.get("/v1/usage", headers=H(tok("alice", "voice_read"))).status_code == 403
    j = api.get("/v1/usage", headers=H(tok("zaraface-website", "usage_read"))).json()
    assert [s["session_id"] for s in j["sessions"]] == ["sess-usage001"] and j["total_seconds_finished"] == 42.0
    assert [s["session_id"] for s in j["running"]] == ["sess-usage002"]
    j = api.get("/v1/usage?user_id=bob", headers=H(tok("zaraface-website", "usage_read"))).json()
    assert j["sessions"] == [] and len(j["running"]) == 1
    assert api.get("/v1/usage?from=bad", headers=H(tok("w", "usage_read"))).status_code == 400
