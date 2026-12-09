import time

import pytest

from conftest import AUD, SECRET, tok
from server.auth import AuthError, require, sign, sign_body, verify, verify_body


def v(t, **kw):
    return verify(t, [SECRET], AUD, **kw)


def test_valid_live_token():
    c = v(tok("user_1", "live", "voice_a", "sess-12345678", 600))
    assert (c.user_id, c.action, c.voice_id, c.session_id, c.max_seconds) == ("user_1", "live", "voice_a",
                                                                              "sess-12345678", 600)


@pytest.mark.parametrize("bad", [None, "", "abc", "a.b", "a.b.c", "x" * 5000])
def test_malformed(bad):
    with pytest.raises(AuthError) as e:
        v(bad)
    assert e.value.code == "BAD_TOKEN"


def test_unsigned_or_wrong_secret():
    with pytest.raises(AuthError) as e:
        v(tok("u", "voice_read", secret="another-secret"))
    assert e.value.code == "BAD_TOKEN"
    good = tok("u", "voice_read")
    h, p, s = good.split(".")
    with pytest.raises(AuthError):                     # signature stripped
        v(f"{h}.{p}.")
    import base64, json
    payload = json.loads(base64.urlsafe_b64decode(p + "=="))
    payload["sub"] = "someone_else"                    # claims changed after signing
    p2 = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    with pytest.raises(AuthError):
        v(f"{h}.{p2}.{s}")


def test_alg_none_rejected():
    import base64, json
    h = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).rstrip(b"=").decode()
    p = tok("u", "voice_read").split(".")[1]
    with pytest.raises(AuthError):
        v(f"{h}.{p}.")


def test_expired_and_skew():
    now = time.time()
    t = tok("u", "voice_read", ttl=300, now=now - 400)          # expired 100 s ago
    with pytest.raises(AuthError) as e:
        v(t)
    assert e.value.code == "TOKEN_EXPIRED"
    assert v(t, allow_expired=True).user_id == "u"            # only the live resume path uses this
    assert v(tok("u", "voice_read", ttl=300, now=now - 330)).user_id == "u"   # within 60 s clock tolerance
    with pytest.raises(AuthError):
        v(tok("u", "voice_read", now=now + 600))              # issued in the future


def test_lifetime_cap():
    with pytest.raises(AuthError):
        v(tok("u", "voice_read", ttl=3600))


def test_wrong_audience():
    with pytest.raises(AuthError):
        v(tok("u", "voice_read", aud="zaravoice-prod"))


def test_required_claims():
    with pytest.raises(AuthError):
        v(tok("u", "live", "voice_a", None, 600))           # no session id
    with pytest.raises(AuthError):
        v(tok("u", "live", "voice_a", "sess-12345678"))     # no max_s
    with pytest.raises(AuthError):
        v(tok("u", "voice_upload"))                         # no voice id
    with pytest.raises(AuthError):
        v(tok("../etc", "voice_read"))                      # unsafe user id
    with pytest.raises(AuthError):
        v(tok("u", "voice_read", voice="a/b"))
    with pytest.raises(AuthError):
        v(tok("u", "admin"))


def test_require_action_and_voice():
    c = v(tok("u", "voice_delete", "voice_a"))
    require(c, "voice_delete", voice_id="voice_a")
    with pytest.raises(AuthError) as e:
        require(c, "voice_delete", voice_id="voice_b")
    assert e.value.code == "FORBIDDEN"
    with pytest.raises(AuthError):
        require(c, "live")


def test_rotation_accepts_previous_secret():
    t_old = tok("u", "voice_read", secret="old-secret")
    assert verify(t_old, ["new-secret", "old-secret"], AUD).user_id == "u"
    with pytest.raises(AuthError):
        verify(t_old, ["new-secret"], AUD)


def test_no_secret_configured():
    with pytest.raises(AuthError):
        verify(tok("u", "voice_read"), [], AUD)


def test_body_signature():
    b = b'{"x":1}'
    h = sign_body(b, SECRET)
    assert verify_body(b, h, [SECRET])
    assert not verify_body(b + b" ", h, [SECRET])
    assert not verify_body(b, h, ["other"])
    assert not verify_body(b, sign_body(b, SECRET, ts=time.time() - 600), [SECRET])   # replay too old
    assert not verify_body(b, None, [SECRET])


def test_pyjwt_compatible():
    """The website's JWT library must produce tokens we accept (and the other way round)."""
    jwt = pytest.importorskip("jwt")
    now = int(time.time())
    t = jwt.encode({"iss": "zaraface", "aud": AUD, "sub": "u", "act": "voice_read", "iat": now, "exp": now + 300},
                   SECRET, algorithm="HS256")
    assert v(t).user_id == "u"
    ours = tok("u", "voice_read")
    assert jwt.decode(ours, SECRET, algorithms=["HS256"], audience=AUD)["sub"] == "u"
