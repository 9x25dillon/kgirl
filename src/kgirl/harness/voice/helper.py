"""Single Spine offline voice helper over a 0600 Unix domain socket (Contract §6.1).

Design invariants:
- Boot state is OFF (no auto-arm, no ambient capture).
- One helper owns the capture device; UI clients (`second/`, Workspace Desk) attach over the Unix socket
  and render `○ off` / `◌ armed` / `● listening` plus `transcript_preview`.
- Spawns offline STT with `unshare -rn` and `pywhispercpp` (`small.en`), framing PCM identical to `second/hear.py`
  (4-byte little-endian uint32 length prefix + 16 kHz signed 16-bit PCM).
- Waits `pre_warm_ms` (default 150 ms) after opening the mic on ARMED before accepting audio into transcription.
- PTT arbitration: only one client holds active PTT; competing presses broadcast `PTT owned by <client>`.
- Wake word is honored ONLY while ARMED, never while OFF.
- Exits cleanly on OFF or when zero clients remain attached.
- After any Tier A resolution or any denial, forces state to OFF (manual re-arm required).
"""

from __future__ import annotations

import json
import os
import socket
import struct
import sys
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Any, Callable

DEFAULT_PRE_WARM_MS = 150


class MicState(str, Enum):
    OFF = "OFF"
    ARMED = "ARMED"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    GATE = "GATE"


STATE_INDICATORS: dict[MicState, str] = {
    MicState.OFF: "○ off",
    MicState.ARMED: "◌ armed",
    MicState.LISTENING: "● listening",
    MicState.TRANSCRIBING: "⋯ transcribing",
    MicState.GATE: "◈ gate",
}


def encode_pcm_frame(pcm_s16le: bytes) -> bytes:
    """Frame 16 kHz signed 16-bit PCM identically to `second/hear.py`."""
    return struct.pack("<I", len(pcm_s16le)) + pcm_s16le


def build_offline_stt_command(
    hear_script: str | Path,
    model_path: str | Path,
    *,
    python_exe: str | None = None,
) -> list[str]:
    """Return the network-isolated offline STT command matching `second/hear.py`."""
    return [
        "unshare",
        "-rn",
        python_exe or sys.executable,
        str(hear_script),
        str(model_path),
    ]


class VoiceHelper:
    """Authoritative mic state machine and 0600 Unix-socket broadcaster."""

    def __init__(
        self,
        sock_path: Path,
        *,
        pre_warm_ms: int = DEFAULT_PRE_WARM_MS,
        wake_word_enabled: bool = False,
        transcriber: Callable[[bytes], str] | None = None,
        on_mic_open: Callable[[], None] | None = None,
        on_mic_close: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_exit: Callable[[], None] | None = None,
    ):
        self.sock_path = Path(sock_path)
        self.pre_warm_ms = max(0, int(pre_warm_ms))
        self.wake_word_enabled = bool(wake_word_enabled)
        self.transcriber = transcriber or (lambda pcm: "")
        self.on_mic_open = on_mic_open or (lambda: None)
        self.on_mic_close = on_mic_close or (lambda: None)
        self._clock = clock
        self._on_exit = on_exit

        self._lock = threading.RLock()
        self.state: MicState = MicState.OFF
        self.ptt_owner: str | None = None
        self.heard_text: str = ""
        self.message: str = ""
        self.mic_open: bool = False
        self._armed_at: float | None = None
        self._audio_chunks: list[bytes] = []
        self.exited: bool = False

        self._clients: dict[socket.socket, str] = {}
        self._server_sock: socket.socket | None = None
        self._stop = threading.Event()
        self._accept_thread: threading.Thread | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "available": not self.exited,
                "state": self.state.value,
                "indicator": STATE_INDICATORS[self.state],
                "ptt_owner": self.ptt_owner,
                "transcript_preview": True,
                "heard_text": self.heard_text,
                "message": self.message,
                "wake_word_enabled": self.wake_word_enabled,
                "pre_warm_ms": self.pre_warm_ms,
                "client_count": len(self._clients),
                "mic_open": self.mic_open,
            }

    def start(self) -> None:
        if self.sock_path.exists():
            self.sock_path.unlink()
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        os.chmod(str(self.sock_path), 0o600)
        srv.listen(8)
        srv.settimeout(0.1)
        self._server_sock = srv
        self._accept_thread = threading.Thread(
            target=self._accept_loop, daemon=True, name="voice-helper-accept"
        )
        self._accept_thread.start()

    def stop(self) -> None:
        with self._lock:
            self._force_off_locked("helper stopped", exit_helper=True)
            self._stop.set()
            srv = self._server_sock
            self._server_sock = None
            conns = list(self._clients.keys())
            self._clients.clear()
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        if (
            self._accept_thread is not None
            and self._accept_thread is not threading.current_thread()
        ):
            self._accept_thread.join(timeout=2.0)
        try:
            if self.sock_path.exists():
                self.sock_path.unlink()
        except OSError:
            pass

    def feed_audio(self, pcm_s16le: bytes) -> bool:
        """Accept 16 kHz s16le PCM only when past the 150 ms pre-warm window on ARMED/LISTENING."""
        with self._lock:
            if (
                self.state not in (MicState.ARMED, MicState.LISTENING)
                or self._armed_at is None
            ):
                return False
            elapsed_ms = (self._clock() - self._armed_at) * 1000.0
            if elapsed_ms < self.pre_warm_ms:
                return False
            if self.state == MicState.LISTENING:
                self._audio_chunks.append(pcm_s16le)
                return True
            return False

    def handle_intent(
        self, client: str, intent: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Process one client intent under the authoritative §6.1 state machine."""
        cmd = (intent or "").strip().lower()
        data = payload or {}
        with self._lock:
            if cmd == "arm":
                self.state = MicState.ARMED
                self._armed_at = self._clock()
                self.ptt_owner = None
                self.heard_text = ""
                self.message = "armed"
                if not self.mic_open:
                    self.mic_open = True
                    self.on_mic_open()
            elif cmd == "ptt_down":
                if self.state == MicState.OFF:
                    self.message = "mic is off; arm first"
                elif self.ptt_owner is not None and self.ptt_owner != client:
                    self.message = f"PTT owned by {self.ptt_owner}"
                else:
                    self.ptt_owner = client
                    self.state = MicState.LISTENING
                    self._audio_chunks.clear()
                    self.message = f"listening ({client})"
            elif cmd == "ptt_up":
                if self.ptt_owner != client:
                    self.message = (
                        f"PTT owned by {self.ptt_owner}"
                        if self.ptt_owner
                        else "no active PTT"
                    )
                else:
                    pcm = b"".join(self._audio_chunks)
                    self._audio_chunks.clear()
                    self.ptt_owner = None
                    self.state = MicState.TRANSCRIBING
                    self.message = "transcribing"
                    text = self.transcriber(pcm) if pcm else str(data.get("text") or "")
                    self.heard_text = text.strip()
                    self.state = MicState.GATE if self.heard_text else MicState.ARMED
                    self.message = (
                        "preview ready" if self.heard_text else "nothing heard"
                    )
            elif cmd == "wake_word":
                # Wake word is strictly ignored while OFF.
                if self.state == MicState.OFF or not self.wake_word_enabled:
                    self.message = (
                        "wake word ignored while OFF"
                        if self.state == MicState.OFF
                        else "wake word disabled"
                    )
                elif self.state == MicState.ARMED:
                    self.ptt_owner = client
                    self.state = MicState.LISTENING
                    self._audio_chunks.clear()
                    self.message = "wake word triggered"
            elif (
                cmd == "cancel"
                or cmd == "deny"
                or cmd == "disarm"
                or cmd == "tier_a_done"
            ):
                why = {
                    "cancel": "cancelled",
                    "deny": "denied — mic turned off",
                    "disarm": "mic turned off",
                    "tier_a_done": "Tier A complete — mic turned off (re-arm manually)",
                }[cmd]
                self._force_off_locked(why, exit_helper=(cmd == "disarm"))
            else:
                self.message = f"unknown intent: {cmd}"
            snap = self.snapshot()
        self._broadcast(snap)
        return snap

    def _force_off_locked(self, reason: str, *, exit_helper: bool = False) -> None:
        self.state = MicState.OFF
        self.ptt_owner = None
        self._armed_at = None
        self._audio_chunks.clear()
        self.message = reason
        if self.mic_open:
            self.mic_open = False
            self.on_mic_close()
        if exit_helper:
            self.exited = True
            self._stop.set()
            if self._on_exit is not None:
                self._on_exit()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            srv = self._server_sock
            if srv is None:
                break
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._lock:
                self._clients[conn] = "unknown"
            threading.Thread(
                target=self._client_loop, args=(conn,), daemon=True
            ).start()

    def _client_loop(self, conn: socket.socket) -> None:
        buf = b""
        try:
            self._send(conn, self.snapshot())
            while not self._stop.is_set():
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        req = json.loads(line.decode("utf-8"))
                    except ValueError:
                        continue
                    client_name = str(req.get("client") or "unknown")
                    with self._lock:
                        self._clients[conn] = client_name
                    intent = str(req.get("intent") or "")
                    if intent == "hello":
                        self._send(conn, self.snapshot())
                    else:
                        self.handle_intent(
                            client_name, intent, req.get("payload") or {}
                        )
        except OSError:
            pass
        finally:
            remaining = 0
            snap = None
            with self._lock:
                name = self._clients.pop(conn, "unknown")
                if self.ptt_owner == name:
                    self.ptt_owner = None
                    if self.state == MicState.LISTENING:
                        self.state = MicState.ARMED
                remaining = len(self._clients)
                if remaining == 0:
                    self._force_off_locked(
                        "zero clients attached — exiting", exit_helper=True
                    )
                snap = self.snapshot()
            try:
                conn.close()
            except OSError:
                pass
            if snap is not None and remaining > 0:
                self._broadcast(snap)

    @staticmethod
    def _send(conn: socket.socket, obj: dict[str, Any]) -> None:
        conn.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))

    def _broadcast(self, obj: dict[str, Any]) -> None:
        with self._lock:
            conns = list(self._clients.keys())
        for conn in conns:
            try:
                self._send(conn, obj)
            except OSError:
                pass


class VoiceClient:
    """Thin UI client (`second/` or Workspace Desk). Never opens the capture device."""

    def __init__(self, sock_path: Path, client_name: str):
        self.sock_path = Path(sock_path)
        self.client_name = client_name
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.state: dict[str, Any] = {
            "available": False,
            "state": MicState.OFF.value,
            "indicator": STATE_INDICATORS[MicState.OFF],
            "ptt_owner": None,
            "transcript_preview": True,
            "heard_text": "",
            "message": "voice helper unavailable",
        }
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

    def on_state(self, cb: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.append(cb)

    def _notify(self, snap: dict[str, Any]) -> None:
        with self._lock:
            self.state = dict(snap)
        for cb in list(self._listeners):
            try:
                cb(dict(snap))
            except Exception:  # noqa: BLE001
                pass

    def connect(self, timeout: float = 2.0) -> bool:
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            sock.connect(str(self.sock_path))
            sock.settimeout(0.2)
            self._sock = sock
            self._stop.clear()
            self._thread = threading.Thread(target=self._read_loop, daemon=True)
            self._thread.start()
            self.send_intent("hello")
            return True
        except OSError:
            self._mark_unavailable()
            return False

    def send_intent(self, intent: str, payload: dict[str, Any] | None = None) -> bool:
        sock = self._sock
        if sock is None:
            self._mark_unavailable()
            return False
        msg = (
            json.dumps(
                {
                    "client": self.client_name,
                    "intent": intent,
                    "payload": payload or {},
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        try:
            sock.sendall(msg.encode("utf-8"))
            return True
        except OSError:
            self._mark_unavailable()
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

    def _mark_unavailable(self) -> None:
        self._notify(
            {
                "available": False,
                "state": MicState.OFF.value,
                "indicator": STATE_INDICATORS[MicState.OFF],
                "ptt_owner": None,
                "transcript_preview": True,
                "heard_text": "",
                "message": "voice helper unavailable",
            }
        )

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
                self._mark_unavailable()
                return
            if not chunk:
                self._mark_unavailable()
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
                self._notify(snap)
