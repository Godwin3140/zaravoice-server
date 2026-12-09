"""A fake ZaraFace website that receives the usage callbacks, for testing before the real website exists.

It does what the real website must do (docs/API.md "Usage callbacks"):
  1. verify the X-ZaraVoice-Signature header (HMAC-SHA256 with the shared secret, at most 5 minutes old);
  2. ignore an event_id it has already processed (answer 200 anyway);
  3. keep, per session, the HIGHEST seconds_used seen (cumulative), so retries and duplicates never count twice.
It can also pretend to be down (fail the next N callbacks with 503) to test the retries.

Run locally:   .venv\\Scripts\\python tools\\fake_website.py --secret <shared secret> --port 8090
On Modal (reachable by the staging server; used by `zv e2e`):  modal_fakesite.py
  GET  /events               everything received (accepted, duplicates, bad signatures)
  GET  /sessions             seconds per session as the website would bill them
  POST /fail?n=3             answer 503 to the next 3 callbacks
  POST /reset                forget everything
"""


import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.auth import SIG_HEADER, verify_body  # noqa: E402


def create(secret_getter, store: dict = None):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    st = store if store is not None else {}
    st.setdefault("events", [])
    st.setdefault("seen", [])
    st.setdefault("sessions", {})
    st.setdefault("fail", 0)
    st.setdefault("rejected", 0)
    st.setdefault("duplicates", 0)

    def save():
        if hasattr(st, "commit"):
            st.commit()

    app = FastAPI()

    @app.post("/zaravoice/usage")
    async def usage(request: Request):
        body = await request.body()
        if not verify_body(body, request.headers.get(SIG_HEADER), [secret_getter()]):
            st["rejected"] += 1
            save()
            return JSONResponse({"ok": False, "error": "bad signature"}, status_code=401)
        if st["fail"] > 0:
            st["fail"] -= 1
            st["events"].append({"failed_on_purpose": True, "at": time.time(), **json.loads(body)})
            save()
            return JSONResponse({"ok": False}, status_code=503)
        ev = json.loads(body)
        if ev["event_id"] in st["seen"]:
            st["duplicates"] += 1
            save()
            return {"ok": True, "duplicate": True}
        st["seen"].append(ev["event_id"])
        st["events"].append({"received_at": time.time(), **ev})
        s = st["sessions"].setdefault(ev["session_id"], {"user_id": ev["user_id"], "voice_id": ev["voice_id"],
                                                         "seconds_billed": 0.0, "events": 0, "ended": False})
        s["seconds_billed"] = max(s["seconds_billed"], float(ev["seconds_used"]))
        s["events"] += 1
        if ev["type"] == "session.end":
            s["ended"], s["reason"], s["summary"] = True, ev.get("reason"), ev.get("summary")
        st["sessions"][ev["session_id"]] = s
        save()
        return {"ok": True}

    @app.get("/events")
    def events():
        return {"events": st["events"], "rejected": st["rejected"], "duplicates": st["duplicates"]}

    @app.get("/sessions")
    def sessions():
        return st["sessions"]

    @app.post("/fail")
    def fail(n: int = 1):
        st["fail"] = int(n)
        save()
        return {"failing_next": st["fail"]}

    @app.post("/reset")
    def reset():
        st.update(events=[], seen=[], sessions={}, fail=0, rejected=0, duplicates=0)
        save()
        return {"ok": True}

    return app


if __name__ == "__main__":
    import argparse

    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--secret", default=os.environ.get("ZV_SHARED_SECRET", ""))
    p.add_argument("--port", type=int, default=8090)
    a = p.parse_args()
    uvicorn.run(create(lambda: a.secret), host="127.0.0.1", port=a.port)
