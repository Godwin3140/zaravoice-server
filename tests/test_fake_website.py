"""The fake website (test receiver for usage callbacks) accepts signed events, refuses bad signatures, bills the
highest cumulative seconds once per session and ignores duplicates."""
import json

from fastapi.testclient import TestClient

from server.auth import SIG_HEADER, sign_body
from tools.fake_website import create


def post(c, ev, secret="s3cret"):
    body = json.dumps(ev).encode()
    return c.post("/zaravoice/usage", content=body, headers={SIG_HEADER: sign_body(body, secret)})


def test_fake_website_bills_like_the_real_one():
    c = TestClient(create(lambda: "s3cret"))
    base = {"session_id": "s1", "user_id": "u", "voice_id": "v"}
    assert post(c, {**base, "event_id": "s1:00000", "type": "session.start", "seconds_used": 0.0}).status_code == 200
    assert post(c, {**base, "event_id": "s1:00001", "type": "session.progress", "seconds_used": 30.0}).status_code == 200
    assert post(c, {**base, "event_id": "s1:00001", "type": "session.progress", "seconds_used": 30.0}).json()["duplicate"]
    assert post(c, {**base, "event_id": "s1:00002", "type": "session.end", "seconds_used": 41.0,
                    "reason": "client_stop"}).status_code == 200
    assert post(c, {**base, "event_id": "s1:00003", "type": "x", "seconds_used": 1.0}, secret="wrong").status_code == 401
    s = c.get("/sessions").json()["s1"]
    assert s["seconds_billed"] == 41.0 and s["ended"] and s["events"] == 3
