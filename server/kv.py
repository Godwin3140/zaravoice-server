"""A tiny key-value interface over modal.Dict (production) or a plain dict (tests, local runs).

modal.Dict is shared by every container of one app (live, API, trainer, cron) and is fast (a few ms), so it holds
the state that changes often: live session ledgers, training progress, the usage-callback outbox. Durable
records (voices, finished-session usage) go to the Modal Volume instead (server/storage.py).
"""
from __future__ import annotations

import threading


class MemoryKV:
    def __init__(self):
        self.d = {}
        self.lock = threading.Lock()

    def get(self, k, default=None):
        with self.lock:
            return self.d.get(k, default)

    def put(self, k, v):
        with self.lock:
            self.d[k] = v

    def put_new(self, k, v) -> bool:
        """Store only if the key is not there yet; True if stored."""
        with self.lock:
            if k in self.d:
                return False
            self.d[k] = v
            return True

    def pop(self, k, default=None):
        with self.lock:
            return self.d.pop(k, default)

    def keys(self) -> list:
        with self.lock:
            return list(self.d.keys())

    def items(self) -> list:
        with self.lock:
            return list(self.d.items())


class ModalKV:
    def __init__(self, name: str):
        import modal
        self.d = modal.Dict.from_name(name, create_if_missing=True)

    def get(self, k, default=None):
        return self.d.get(k, default)

    def put(self, k, v):
        self.d.put(k, v)

    def put_new(self, k, v) -> bool:
        return bool(self.d.put(k, v, skip_if_exists=True))

    def pop(self, k, default=None):
        try:
            return self.d.pop(k)
        except KeyError:
            return default

    def keys(self) -> list:
        return list(self.d.keys())

    def items(self) -> list:
        return list(self.d.items())


def modal_kvs(env: str) -> dict:
    """The shared stores of one environment (staging and prod never share anything)."""
    return {n: ModalKV(f"zaravoice-{env}-{n}") for n in ("sessions", "users", "outbox", "progress", "limits")}


def memory_kvs() -> dict:
    return {n: MemoryKV() for n in ("sessions", "users", "outbox", "progress", "limits")}
