import time

from conftest import tok
from server.auth import verify
from server.errors import ApiError
import pytest


def claims(user="u1", voice="v1", sid="sess-aaaaaaaa", max_s=600):
    from conftest import AUD, SECRET
    return verify(tok(user, "live", voice, sid, max_s), [SECRET], AUD)


def test_session_lifecycle_and_callbacks(stack):
    L, web = stack["ledger"], stack["website"]
    st, resumed = L.open(claims())
    assert not resumed and st["gen"] == 1
    assert L.progress("sess-aaaaaaaa", 1, 30.0) is None
    assert L.progress("sess-aaaaaaaa", 1, 60.0) is None
    rec = L.end("sess-aaaaaaaa", 1, "client_stop", 75.25)
    assert rec["seconds_used"] == 75.25
    types = [e["type"] for e in web.calls]
    assert types == ["session.start", "session.progress", "session.progress", "session.end"]
    assert [e["seq"] for e in web.calls] == [0, 1, 2, 3]
    assert web.calls[-1]["final"] and web.calls[-1]["summary"]["seconds_used"] == 75.25
    assert web.billed() == {"sess-aaaaaaaa": 75.25}
    # a usage record is stored for reconciliation
    day = time.strftime("%Y-%m-%d", time.gmtime())
    assert [r["session_id"] for r in stack["store"].usage(day, day)] == ["sess-aaaaaaaa"]
    # ending twice does nothing (no second end event)
    assert L.end("sess-aaaaaaaa", 1, "client_stop", 80) is None
    assert len(web.calls) == 4


def test_ended_session_cannot_restart(stack):
    L = stack["ledger"]
    L.open(claims())
    L.end("sess-aaaaaaaa", 1, "client_stop", 10)
    with pytest.raises(ApiError) as e:
        L.open(claims())
    assert e.value.code == "SESSION_ENDED"


def test_resume_keeps_seconds_and_does_not_charge_twice(stack):
    L, web = stack["ledger"], stack["website"]
    L.open(claims())
    L.progress("sess-aaaaaaaa", 1, 30.0)
    L.pause("sess-aaaaaaaa", 1, 41.0)                 # network drop after 41 s
    st, resumed = L.open(claims())                     # reconnect (maybe another container)
    assert resumed and st["gen"] == 2 and st["seconds_used"] == 41.0
    assert L.check("sess-aaaaaaaa", 1) == "SESSION_REPLACED"     # the old half-open connection must stop
    assert L.progress("sess-aaaaaaaa", 1, 99.0) == "SESSION_REPLACED"   # and its counts are ignored
    L.progress("sess-aaaaaaaa", 2, 71.0)
    L.end("sess-aaaaaaaa", 2, "client_stop", 80.0)
    assert [e["type"] for e in web.calls].count("session.start") == 1
    assert web.billed() == {"sess-aaaaaaaa": 80.0}
    assert web.calls[-1]["summary"]["reconnects"] == 1


def test_allowance_is_fixed_at_start(stack):
    L = stack["ledger"]
    st, _ = L.open(claims(max_s=120))
    assert st["seconds_allowed"] == 120
    L.pause("sess-aaaaaaaa", 1, 50)
    st, _ = L.open(claims(max_s=9999))                 # a reconnect token cannot raise the allowance
    assert st["seconds_allowed"] == 120


def test_max_session_length_caps_allowance(stack, monkeypatch):
    stack["settings"].max_session_s = 100
    st, _ = stack["ledger"].open(claims(max_s=600))
    assert st["seconds_allowed"] == 100


def test_session_id_bound_to_user_and_voice(stack):
    L = stack["ledger"]
    L.open(claims())
    with pytest.raises(ApiError) as e:
        L.open(claims(user="intruder"))
    assert e.value.code == "FORBIDDEN"
    with pytest.raises(ApiError):
        L.open(claims(voice="v2"))


def test_one_session_per_user_newest_wins(stack):
    L, web = stack["ledger"], stack["website"]
    L.open(claims(sid="sess-first111"))
    L.progress("sess-first111", 1, 20)
    L.open(claims(sid="sess-second22"))
    assert L.check("sess-first111", 1) == "SESSION_REPLACED"
    ends = [e for e in web.calls if e["type"] == "session.end"]
    assert ends and ends[0]["session_id"] == "sess-first111" and ends[0]["reason"] == "replaced"


def test_sweep_ends_abandoned_sessions(stack):
    L, web = stack["ledger"], stack["website"]
    L.open(claims(sid="sess-dropped1", user="a"))
    L.pause("sess-dropped1", 1, 12.5)
    L.open(claims(sid="sess-lost2222", user="b"))
    L.open(claims(sid="sess-fine3333", user="c"))
    now = time.time() + 61
    st = L.sessions.get("sess-fine3333")
    st["last_seen"] = now
    L.sessions.put("sess-fine3333", st)
    out = L.sweep(now=now)
    assert out["ended"] == 1                                   # dropped: grace passed
    out = L.sweep(now=time.time() + 400)                      # lost: no progress for > 3 report intervals
    assert out["ended"] >= 1
    reasons = {e["session_id"]: e.get("reason") for e in web.calls if e["type"] == "session.end"}
    assert reasons["sess-dropped1"] == "disconnected" and reasons["sess-lost2222"] == "lost"
    assert web.billed()["sess-dropped1"] == 12.5


def test_retries_until_delivered_and_idempotent(stack):
    L, web, ob = stack["ledger"], stack["website"], stack["outbox"]
    web.fail = 2                                               # website down for the first two tries
    L.open(claims())
    assert web.calls == []
    assert ob.stats()["pending"] == 1
    t = time.time()
    assert ob.flush(now=t)["waiting"] == 1                     # backing off: not retried immediately
    ob.flush(now=t + 6)                                        # 2nd try fails
    ob.flush(now=t + 20)                                       # 3rd try succeeds
    assert [e["type"] for e in web.calls] == ["session.start"]
    assert web.calls[0]["attempt"] == 3
    assert ob.stats()["pending"] == 0
    # the same event can never be queued or delivered twice
    ev = dict(web.calls[0])
    assert ob.add(ev) is False
    ob.flush(now=t + 2000)
    assert len(web.calls) == 1


def test_unreachable_website_then_dead_letter(stack):
    from server import metering
    web, ob = stack["website"], stack["outbox"]
    web.raise_ = True
    stack["ledger"].open(claims())
    t = time.time()
    for i in range(metering.MAX_ATTEMPTS + 2):
        ob.flush(now=t + i * 1000)
    assert ob.stats()["dead"] == 1
    web.raise_ = False
    ob.flush(now=t + 10 ** 7)
    assert web.calls == []                                     # dead events are not retried forever


def test_duplicate_delivery_is_harmless(stack):
    """If the website got an event but its 200 was lost, the retry is a duplicate: same event_id, same total."""
    L, web, ob = stack["ledger"], stack["website"], stack["outbox"]
    L.open(claims())
    L.progress("sess-aaaaaaaa", 1, 30)
    web.calls.append(dict(web.calls[-1]))                      # the website saw it twice
    assert web.billed() == {"sess-aaaaaaaa": 30}


def test_disabled_without_url(stack):
    from server.metering import Outbox
    from server.kv import MemoryKV
    ob = Outbox(MemoryKV(), "", "x", "staging")
    assert not ob.enabled and ob.add({"event_id": "a:1"}) is False
