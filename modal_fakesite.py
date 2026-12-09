"""The fake ZaraFace website (tools/fake_website.py) hosted on Modal, so the STAGING voice server can reach it
(this laptop has no public address). Test use only; never point production at it.

  .\\zv fakesite deploy      -> prints its URL; `zv e2e` sets staging's ZV_USAGE_URL to <url>/zaravoice/usage
"""
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("zaravoice-fakesite")
image = (modal.Image.debian_slim(python_version="3.11").pip_install("fastapi==0.115.6")
         .add_local_dir(ROOT / "server", "/opt/app/server", ignore=["__pycache__"])
         .add_local_dir(ROOT / "tools", "/opt/app/tools", ignore=["__pycache__"]))
state = modal.Dict.from_name("zaravoice-fakesite-state", create_if_missing=True)


class _Persisted(dict):
    def commit(self):
        state.put("state", dict(self))


@app.function(image=image, secrets=[modal.Secret.from_name("zaravoice-staging-secrets")], max_containers=1,
              scaledown_window=300, region="eu")
@modal.asgi_app(label="zaravoice-fakesite")
def web():
    sys.path.insert(0, "/opt/app")
    from tools.fake_website import create
    st = _Persisted(state.get("state", {}) or {})
    return create(lambda: os.environ["ZV_SHARED_SECRET"], st)
