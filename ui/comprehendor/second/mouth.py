"""Say an answer through the local Voicebox, if it is already running.

Voicebox makes the sound and this plays it. A missing server, a missing voice,
or any address that is not this machine is ignored, and the words stay on screen.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.request
from urllib.parse import urlparse

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_CAP = 480
_MOST = 12 * 1024 * 1024
_VOICE = "kokoro:af_heart"  # built into Voicebox; VOICEBOX_PROFILE picks another
_lock = threading.Lock()
_now = {"playing": None, "until": 0.0, "turn": 0}


def say(text, *, poster=None) -> bool:
    """Ask Voicebox to speak. True when the ask was sent. Never raises."""
    spoken = _plain(text)
    base = _base()
    if not spoken or not base:
        return False
    if poster is not None:
        return bool(poster(base + "/v1/audio/speech", spoken))
    threading.Thread(target=_post, args=(base, spoken), daemon=True).start()
    return True


def _plain(text) -> str:
    s = re.sub(r"```.*?```", " ", text or "", flags=re.S)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) <= _CAP:
        return s
    cut = s[:_CAP]
    dot = cut.rfind(". ")
    return cut[: dot + 1] if dot > 80 else cut.rstrip()


def _base() -> str:
    raw = (os.environ.get("VOICEBOX_URL") or "http://127.0.0.1:17493").strip()
    try:
        url = urlparse(raw)
    except ValueError:
        return ""
    host = (url.hostname or "").strip("[]").lower()
    if url.scheme not in {"http", "https"} or host not in _LOOPBACK:
        return ""
    return raw.rstrip("/")


def talking() -> bool:
    """True while it speaks and just after, so its own voice isn't taken for yours."""
    return _now["playing"] is not None or time.monotonic() < _now["until"]


def hush() -> None:
    """Stop talking, and drop anything still being prepared."""
    with _lock:
        _now["turn"] += 1
        playing = _now["playing"]
    if playing is not None:
        playing.terminate()


def _post(base: str, text: str) -> bool:
    hush()
    with _lock:
        turn = _now["turn"]
    voice = (os.environ.get("VOICEBOX_PROFILE") or "").strip() or _VOICE
    body = {"model": "kokoro", "voice": voice, "input": text, "response_format": "wav"}
    req = urllib.request.Request(
        base + "/v1/audio/speech",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "X-Voicebox-Client-Id": "second",
        },
        method="POST",
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=40) as res:  # the first words after a restart load the voice
            sound = res.read(_MOST + 1)
        if sound[:4] != b"RIFF" or len(sound) > _MOST:
            return False
        return _play(sound, turn)
    except (OSError, ValueError):
        return False


def _play(sound: bytes, turn: int) -> bool:
    with tempfile.NamedTemporaryFile(prefix="second-", suffix=".wav") as f:
        f.write(sound)
        f.flush()
        with _lock:
            if turn != _now["turn"]:
                return False  # something newer is being said, or it was told to stop
            playing = _now["playing"] = subprocess.Popen(
                ["pw-play", f.name],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        try:
            return playing.wait(timeout=120) == 0
        except subprocess.TimeoutExpired:
            playing.kill()
            return False
        finally:
            with _lock:
                if _now["playing"] is playing:
                    _now["playing"], _now["until"] = None, time.monotonic() + 0.5
