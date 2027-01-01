"""Thin Unix-socket client attaching `second/` to the Single Spine offline voice helper (C3, §6.1).

Design invariants:
- Boot state is OFF (no auto-arm, no ambient capture).
- `second/` is a UI client only when the Spine voice helper socket is present: it never opens the
  capture device directly while connected to the helper.
- Fallback rule (§6.1): if the helper socket is missing or dies, state drops to `○ off` with
  `message = "voice helper unavailable"`. Local fallback is only permitted when no helper exists.
- Sends intents only (`hello`, `arm`, `disarm`, `ptt_down`, `ptt_up`, `cancel`); never approves Tier A.
"""

from __future__ import annotations

import json
import os
import socket
import threading
from pathlib import Path
from typing import Any, Callable

ALLOWED_INTENTS = frozenset({"hello", "arm", "disarm", "ptt_down", "ptt_up", "cancel"})
DEFAULT_CLIENT_NAME = "Cursor"


def default_voice_socket() -> Path:
    raw = (os.environ.get("KGIRL_VOICE_SOCKET") or "").strip()
    if raw:
        return Path(raw).expanduser()
    runtime = (os.environ.get("XDG_RUNTIME_DIR") or "").strip()
    if runtime:
        return Path(runtime) / "kgirl-voice.sock"
    return Path.home() / ".local" / "share" / "kgirl" / "voice.sock"


def unavailable_state() -> dict[str, Any]:
    return {
        "available": False,
        "state": "OFF",
        "indicator": "○ off",
        "ptt_owner": None,
        "transcript_preview": True,
        "heard_text": "",
        "message": "voice helper unavailable",
    }


class SpineVoiceClient:
    """Stdlib-only thin client for the shared kgirl Spine voice helper socket."""

    def __init__(
        self,
        sock_path: Path | None = None,
        client_name: str = DEFAULT_CLIENT_NAME,
    ):
        self.sock_path = (
            Path(sock_path) if sock_path is not None else default_voice_socket()
        )
        self.client_name = client_name
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self.state: dict[str, Any] = unavailable_state()

    def on_state(self, cb: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.append(cb)

    def _set_state(self, snap: dict[str, Any]) -> None:
        with self._lock:
            self.state = dict(snap)
        for cb in list(self._listeners):
            try:
                cb(dict(snap))
            except Exception:
                pass

    def should_use_local_fallback(self) -> bool:
        """Per §6.1: `second/` may open the mic itself ONLY when no Spine helper socket is reachable."""
        return not self.state.get("available", False)

    def connect(self, timeout: float = 1.0) -> bool:
        if not self.sock_path.exists():
            self._set_state(unavailable_state())
            return False
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            sock.connect(str(self.sock_path))
            sock.settimeout(0.2)
            self._sock = sock
            self._stop.clear()
            self._thread = threading.Thread(target=self._read_loop, daemon=True)
            self._thread.start()
            return self.send_intent("hello")
        except OSError:
            self._set_state(unavailable_state())
            return False

    def send_intent(self, intent: str, payload: dict[str, Any] | None = None) -> bool:
        cmd = (intent or "").strip().lower()
        if cmd not in ALLOWED_INTENTS:
            raise ValueError(f"voice client may not send intent {intent!r}")
        sock = self._sock
        if sock is None:
            self._set_state(unavailable_state())
            return False
        msg = (
            json.dumps(
                {"client": self.client_name, "intent": cmd, "payload": payload or {}},
                ensure_ascii=False,
            )
            + "\n"
        )
        try:
            sock.sendall(msg.encode("utf-8"))
            return True
        except OSError:
            self._set_state(unavailable_state())
            return False

    def close(self) -> None:
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.5)

    def _read_loop(self) -> None:
        buf = b""
        while not self._stop.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                self._set_state(unavailable_state())
                return
            if not chunk:
                self._set_state(unavailable_state())
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    snap = json.loads(line.decode("utf-8"))
                except ValueError:
                    continue
                if isinstance(snap, dict):
                    self._set_state(snap)
