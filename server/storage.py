"""Voice storage on the environment's Modal Volume (mounted at /data), organised per user:

  /data/presets/<voice_id>/                 model.pth, model.index, meta.json            (shared preset voices)
  /data/users/<user_id>/voices/<voice_id>/  sample.flac, model.pth, model.index, meta.json  (one customer's voice)
  /data/usage/<YYYY-MM-DD>/<session_id>.json                                              (finished live sessions)

Rules that keep customers apart:
* every lookup of a customer voice takes the user id FROM THE SIGNED TOKEN and builds the path from it, so a
  token for user A can never reach /data/users/B/...; ids are checked against [A-Za-z0-9_-]{1,64} first, so
  "..", "/" and the like cannot appear in a path;
* preset voices are read-only for everyone; a customer voice can never use a preset's id;
* deleting a voice removes the whole folder: the sample AND the model.

The volume is shared by all containers: after another container writes, call reload() to see it; after writing,
commit() so others can see it (both are passed in by modal_app.py; no-ops in tests).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

from server.auth import ID_RE
from server.errors import ApiError

PUBLIC_META = ("voice_id", "kind", "status", "stage", "progress", "created_at", "updated_at", "ready_at", "source",
               "quality", "restored", "quality_after_restore", "sample", "model", "error", "label", "test",
               "description", "licence", "attribution", "timings")


def _check_id(x: str, what: str):
    if not isinstance(x, str) or not ID_RE.match(x):
        raise ApiError("BAD_REQUEST", f"invalid {what}")


class Store:
    def __init__(self, root: Path, reload: Optional[Callable] = None, commit: Optional[Callable] = None):
        self.root = Path(root)
        self._reload = reload
        self._commit = commit

    # ---- volume sync ----
    def reload(self):
        if self._reload:
            try:
                self._reload()
            except Exception:
                pass     # a reload can fail while files are open; the next one will catch up

    def commit(self):
        if self._commit:
            self._commit()

    # ---- paths ----
    def preset_dir(self, vid: str) -> Path:
        _check_id(vid, "voice id")
        return self.root / "presets" / vid

    def user_dir(self, uid: str) -> Path:
        _check_id(uid, "user id")
        return self.root / "users" / uid

    def voice_dir(self, uid: str, vid: str) -> Path:
        _check_id(vid, "voice id")
        return self.user_dir(uid) / "voices" / vid

    # ---- meta ----
    @staticmethod
    def _read(p: Path) -> Optional[dict]:
        try:
            return json.loads((p / "meta.json").read_text())
        except Exception:
            return None

    @staticmethod
    def write_json(path: Path, data: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, path)

    def save_meta(self, uid: str, vid: str, meta: dict, commit: bool = True):
        meta = {**meta, "updated_at": time.time()}
        self.write_json(self.voice_dir(uid, vid) / "meta.json", meta)
        if commit:
            self.commit()
        return meta

    @staticmethod
    def public(meta: dict) -> dict:
        return {k: meta[k] for k in PUBLIC_META if k in meta}

    # ---- presets ----
    def presets(self) -> list:
        d = self.root / "presets"
        if not d.exists():
            self.reload()
        out = []
        if d.exists():
            for p in sorted(d.iterdir()):
                m = self._read(p)
                if m and (p / "model.pth").exists():
                    out.append({**m, "voice_id": p.name, "kind": "preset", "status": "ready"})
        return out

    def is_preset(self, vid: str) -> bool:
        return (self.preset_dir(vid) / "model.pth").exists()

    # ---- customer voices ----
    def get_voice(self, uid: str, vid: str, reload: bool = True) -> Optional[dict]:
        d = self.voice_dir(uid, vid)
        m = self._read(d)
        if m is None and reload:
            self.reload()
            m = self._read(d)
        return m

    def list_voices(self, uid: str) -> list:
        self.reload()
        d = self.user_dir(uid) / "voices"
        if not d.exists():
            return []
        out = []
        for p in sorted(d.iterdir()):
            m = self._read(p)
            if m:
                out.append(m)
        return sorted(out, key=lambda m: m.get("created_at", 0))

    def count_voices(self, uid: str) -> int:
        return len(self.list_voices(uid))

    def save_sample(self, uid: str, vid: str, flac: bytes):
        d = self.voice_dir(uid, vid)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "sample.flac.tmp"
        tmp.write_bytes(flac)
        os.replace(tmp, d / "sample.flac")

    def delete_voice(self, uid: str, vid: str) -> bool:
        d = self.voice_dir(uid, vid)
        if not d.exists():
            self.reload()
        if not d.exists():
            return False
        shutil.rmtree(d)
        self.commit()
        return True

    def live_voice(self, uid: str, vid: str):
        """(cache key, directory, meta) of a voice this user may talk with: one of their own READY voices, or a
        preset. Raises VOICE_NOT_FOUND / VOICE_NOT_READY."""
        _check_id(vid, "voice id")
        own = self.voice_dir(uid, vid)
        for attempt in (0, 1):
            m = self._read(own)
            if m is not None:
                if m.get("status") != "ready" or not (own / "model.pth").exists():
                    raise ApiError("VOICE_NOT_READY", tip="Wait until the voice status is 'ready'.",
                                   status=m.get("status"), stage=m.get("stage"))
                return f"u/{uid}/{vid}", own, m
            pd = self.preset_dir(vid)
            if (pd / "model.pth").exists():
                return f"p/{vid}", pd, self._read(pd) or {}
            if attempt == 0:
                self.reload()          # made by another container a moment ago?
        raise ApiError("VOICE_NOT_FOUND")

    # ---- usage records ----
    def save_usage(self, record: dict):
        day = time.strftime("%Y-%m-%d", time.gmtime(record.get("started_at") or time.time()))
        self.write_json(self.root / "usage" / day / f"{record['session_id']}.json", record)
        self.commit()

    def usage(self, day_from: str, day_to: str, uid: Optional[str] = None) -> list:
        self.reload()
        base = self.root / "usage"
        out = []
        if not base.exists():
            return out
        for dd in sorted(base.iterdir()):
            if not (day_from <= dd.name <= day_to):
                continue
            for f in sorted(dd.glob("*.json")):
                try:
                    r = json.loads(f.read_text())
                except Exception:
                    continue
                if uid is None or r.get("user_id") == uid:
                    out.append(r)
        return out
