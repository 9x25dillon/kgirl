"""A small model for small jobs, kept off the 8 GB GPU: the phone ("the pocket") when it is up, else a small local model.

    remote_small("classify" | "summary" | "title" | "scout")  ->  Backend | None

The pocket is Ollama inside Termux on the Pixel, forwarded over USB to 127.0.0.1:11435 by `kgirl-pocket`. This
module opens no sockets itself; every backend comes from one constructor (`_make`, which is `ollama_backend`).

Before probing the phone it reads `<KGIRL_HOME>/pocket.json`, which `kgirl-pocket watch` rewrites every 30 s:

    {"up": true, "model": "llama3.2:3b", "last_ok": 1763683200.0, "written": 1763683210.0}

* the file is fresh and says up    -> use the pocket (its backend still checks the model is there);
* the file is fresh and says down  -> skip the pocket without asking; a cold or resting phone costs nothing;
* no file, or one older than STATE_FRESH seconds (the watcher isn't running) -> probe, as before. The backend's own
  back-off keeps a dead phone from being asked on every call.

`KGIRL_POCKET_STATE` overrides the file's path and `KGIRL_POCKET_HOST` the forward (default http://127.0.0.1:11435).
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from ..util import harness_home
from .base import Backend

PURPOSES = frozenset({"classify", "summary", "title", "scout"})
POCKET_HOST = "http://127.0.0.1:11435"
POCKET_MODEL = "llama3.2:3b"
LOCAL_MODEL = "qwen2.5-coder:1.5b"
STATE_FRESH = 120.0  # seconds; the watcher writes every 30

_lock = threading.Lock()
_backends: dict[tuple[str, str | None], Backend] = {}


def _make(model: str, host: str | None = None) -> Backend:
    """The only place a backend is built."""
    from .profiles import ollama_backend  # lane A's frozen constructor
    return ollama_backend(model, host=host)


def state_path() -> Path:
    override = os.environ.get("KGIRL_POCKET_STATE")
    return Path(override) if override else harness_home() / "pocket.json"


def read_state(now: float | None = None) -> tuple[str, dict]:
    """("up" | "down" | "unknown", the file's content). Unknown covers a missing, unreadable or stale file."""
    try:
        data = json.loads(state_path().read_text())
        if not isinstance(data, dict):
            return "unknown", {}
        written = float(data.get("written") or data.get("last_ok") or 0)
    except (OSError, ValueError, TypeError):
        return "unknown", {}
    if (time.time() if now is None else now) - written > STATE_FRESH:
        return "unknown", data
    return ("up" if data.get("up") else "down"), data


def _backend(model: str, host: str | None) -> Backend:
    """One backend per (model, host), so its health memory and back-off outlive a single call."""
    with _lock:
        key = (model, host)
        if key not in _backends:
            _backends[key] = _make(model, host)
        return _backends[key]


def reset() -> None:
    with _lock:
        _backends.clear()


def remote_small(purpose: str) -> Backend | None:
    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {sorted(PURPOSES)}, not {purpose!r}")
    verdict, state = read_state()
    if verdict != "down":
        pocket = _backend(str(state.get("model") or POCKET_MODEL), os.environ.get("KGIRL_POCKET_HOST") or POCKET_HOST)
        if pocket.available():
            return pocket
    local = _backend(LOCAL_MODEL, None)
    return local if local.available() else None
