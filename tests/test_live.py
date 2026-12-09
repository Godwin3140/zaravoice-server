"""The live WebSocket in-process with a pass-through engine (no GPU): token checks, metering, out of minutes,
resume after a drop, one session per user, busy, voice ownership."""
import json
import struct

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from conftest import make_preset, make_voice, tok

IN_HDR = struct.Struct("<Id")


class FakeSession:
    def __init__(self, engine, key, vdir, chunk, **opts):
        self.sr = 40000
        self.block = int(round(chunk * self.sr))
        self.chunk_seconds = self.block / self.sr
        self.lookahead_ms = 30
        self.target_f0, self.locked, self.key = 110.0, bool(opts.get("src_f0")), -5.0
        self.opts = opts

    def process(self, pcm, drop=False):
        return pcm, {"gpu_ms": 5.0, "gated": False, "dropped": drop, "rms_db": -30, "gate_db": -60, "events": []}


@pytest.fixture
def live(stack):
    from server.live import create_live
    root = stack["root"]
    make_voice(root, "alice", "v1")
    make_voice(root, "alice", "v_wait", status="processing")
    make_voice(root, "bob", "v_bob")
    make_preset(root, "test_preset")
    app = create_live(object(), stack["store"], stack["ledger"], stack["settings"], session_factory=FakeSession)
    c = TestClient(app)
    c.stack = stack
    return c


def start_msg(t, **kw):
    return json.dumps({"type": "start", "proto": 3, "codec": "opus", "chunk_seconds": 0.25, "token": t, **kw})


def send_chunks(ws, n, seq0=0):
    from server import codec
    enc = codec.Encoder(24000)
    x = (0.1 * np.sin(2 * np.pi * 150 * np.arange(12000) / 48000)).astype(np.float32)
    got = 0
    for i in range(n):
        ws.send_bytes(IN_HDR.pack(seq0 + i, 0.0) + enc.encode(x))
    msgs = []
    while got < n:
        m = ws.receive()
        if m.get("bytes"):
            got += 1
        elif m.get("text"):
            msgs.append(json.loads(m["text"]))
            if msgs[-1].get("type") == "error":
                break
    return got, msgs


def wait_status(live, sid, status, timeout=3.0):
    """The server finishes a closed connection a moment after the client has gone."""
    import time
    t = time.time()
    while time.time() - t < timeout:
        st = live.stack["ledger"].sessions.get(sid)
        if st and st["status"] == status:
            return st
        time.sleep(0.02)
    return live.stack["ledger"].sessions.get(sid)


def ready(ws):
    while True:
        m = json.loads(ws.receive_text())
        if m["type"] in ("ready", "error"):
            return m


def test_session_meters_and_stops_cleanly(live):
    t = tok("alice", "live", "v1", "sess-live0001", 600)
    with live.websocket_connect("/v1/live") as ws:
        ws.send_text(start_msg(t, src_f0=210))
        r = ready(ws)
        assert r["type"] == "ready" and r["seconds_allowed"] == 600 and not r["resumed"] and r["sample_rate"] == 48000
        got, _ = send_chunks(ws, 8)
        assert got == 8
        ws.send_text(json.dumps({"type": "stop"}))
        end = None
        for _ in range(10):
            m = json.loads(ws.receive_text())
            if m["type"] == "ended":
                end = m
                break
    assert end and end["seconds_used"] == pytest.approx(2.0)
    web = live.stack["website"]
    assert [e["type"] for e in web.calls] == ["session.start", "session.end"]
    assert web.calls[-1]["reason"] == "client_stop" and web.billed() == {"sess-live0001": 2.0}


def test_out_of_minutes(live):
    t = tok("alice", "live", "v1", "sess-live0002", 1.0)     # one second left
    with live.websocket_connect("/v1/live") as ws:
        ws.send_text(start_msg(t))
        assert ready(ws)["type"] == "ready"
        got, msgs = send_chunks(ws, 8)
        assert any(m.get("code") == "OUT_OF_MINUTES" for m in msgs)
    web = live.stack["website"]
    assert web.calls[-1]["type"] == "session.end" and web.calls[-1]["reason"] == "out_of_minutes"
    assert web.billed()["sess-live0002"] == 1.0
    # nothing left: refused at once
    with live.websocket_connect("/v1/live") as ws:
        ws.send_text(start_msg(tok("alice", "live", "v1", "sess-live0003", 0)))
        assert ready(ws)["code"] == "OUT_OF_MINUTES"


@pytest.mark.parametrize("token,code", [
    ("garbage", "BAD_TOKEN"),
    (tok("alice", "voice_read"), "FORBIDDEN"),
    (tok("alice", "live", "v_bob", "sess-live0004", 60), "VOICE_NOT_FOUND"),     # bob's voice
    (tok("alice", "live", "v_wait", "sess-live0005", 60), "VOICE_NOT_READY"),
    (tok("alice", "live", "v1", "sess-live0006", 60, secret="unsigned-by-website"), "BAD_TOKEN"),
])
def test_refusals(live, token, code):
    with live.websocket_connect("/v1/live") as ws:
        ws.send_text(start_msg(token))
        m = ready(ws)
        assert m["type"] == "error" and m["code"] == code and m["fatal"]


def test_preset_voice_for_anyone(live):
    with live.websocket_connect("/v1/live") as ws:
        ws.send_text(start_msg(tok("carol", "live", "test_preset", "sess-live0007", 60)))
        assert ready(ws)["type"] == "ready"


def test_resume_after_network_drop_is_not_charged_twice(live):
    t = tok("alice", "live", "v1", "sess-live0008", 600)
    with live.websocket_connect("/v1/live") as ws:          # first connection: 6 chunks, then the line drops
        ws.send_text(start_msg(t))
        ready(ws)
        send_chunks(ws, 6)
    st = wait_status(live, "sess-live0008", "paused")
    assert st["status"] == "paused" and st["seconds_used"] == pytest.approx(1.5)
    with live.websocket_connect("/v1/live") as ws:          # reconnect with the same session id
        ws.send_text(start_msg(t))
        r = ready(ws)
        assert r["resumed"] and r["seconds_used"] == pytest.approx(1.5)
        send_chunks(ws, 4)
        ws.send_text(json.dumps({"type": "stop"}))
        for _ in range(10):
            if json.loads(ws.receive_text())["type"] == "ended":
                break
    web = live.stack["website"]
    assert [e["type"] for e in web.calls].count("session.start") == 1
    assert web.billed() == {"sess-live0008": pytest.approx(2.5)}
    assert web.calls[-1]["summary"]["reconnects"] == 1


def test_expired_token_can_only_resume(live):
    import time
    old = tok("alice", "live", "v1", "sess-live0009", 600, ttl=60, now=time.time() - 200)
    with live.websocket_connect("/v1/live") as ws:          # never opened: expired token refused
        ws.send_text(start_msg(old))
        assert ready(ws)["code"] == "TOKEN_EXPIRED"
    fresh = tok("alice", "live", "v1", "sess-live0010", 600)
    with live.websocket_connect("/v1/live") as ws:
        ws.send_text(start_msg(fresh))
        ready(ws)
        send_chunks(ws, 2)
    wait_status(live, "sess-live0010", "paused")
    expired_same = tok("alice", "live", "v1", "sess-live0010", 600, ttl=60, now=time.time() - 200)
    with live.websocket_connect("/v1/live") as ws:          # open session, within grace: resume allowed
        ws.send_text(start_msg(expired_same))
        assert ready(ws)["resumed"] is True


def test_busy_when_gpu_full(live):
    # sessions_per_gpu = 2 in the test settings
    a = live.websocket_connect("/v1/live").__enter__()
    a.send_text(start_msg(tok("u_a", "live", "test_preset", "sess-busy0001", 60)))
    assert ready(a)["type"] == "ready"
    b = live.websocket_connect("/v1/live").__enter__()
    b.send_text(start_msg(tok("u_b", "live", "test_preset", "sess-busy0002", 60)))
    assert ready(b)["type"] == "ready"
    with live.websocket_connect("/v1/live") as c:
        c.send_text(start_msg(tok("u_c", "live", "test_preset", "sess-busy0003", 60)))
        assert ready(c)["code"] == "BUSY"
    a.close()
    b.close()


def test_new_session_replaces_old_one_for_same_user(live):
    a = live.websocket_connect("/v1/live").__enter__()
    a.send_text(start_msg(tok("alice", "live", "v1", "sess-repl0001", 600)))
    ready(a)
    send_chunks(a, 2)
    with live.websocket_connect("/v1/live") as b:
        b.send_text(start_msg(tok("alice", "live", "v1", "sess-repl0002", 600)))
        assert ready(b)["type"] == "ready"
    assert live.stack["ledger"].check("sess-repl0001", 1) == "SESSION_REPLACED"
    ends = [e for e in live.stack["website"].calls if e["type"] == "session.end"]
    assert ends[0]["session_id"] == "sess-repl0001" and ends[0]["reason"] == "replaced"
    a.close()


def test_bad_start(live):
    with live.websocket_connect("/v1/live") as ws:
        ws.send_text(json.dumps({"type": "hello"}))
        assert ready(ws)["code"] == "BAD_REQUEST"
    with live.websocket_connect("/v1/live") as ws:
        ws.send_text(start_msg(tok("alice", "live", "v1", "sess-bad00001", 60), codec="pcm16"))
        assert ready(ws)["code"] == "BAD_REQUEST"
