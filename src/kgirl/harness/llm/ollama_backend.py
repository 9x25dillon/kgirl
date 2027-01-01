"""Local models via Ollama's HTTP API (stdlib only).

Role in the harness: code edits, compilation-fix loops and Jev's per-step
decisions — the high-frequency calls that should cost nothing and never leave
the machine. Host from OLLAMA_HOST (default http://localhost:11434).
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from contextlib import nullcontext
import urllib.error
import urllib.request

from .base import BackendError, Completion, Message
from .gpu import gpu_slot, is_local_host


BACKOFF_FIRST = 5.0     # seconds a failed server is skipped before it is probed again ...
BACKOFF_MAX = 60.0      # ... doubling per failure in a row, up to this


def _is_timeout(exc: BaseException) -> bool:
    """A read that ran out of time: the server answered the connection and is working, just slowly."""
    reason = getattr(exc, "reason", None)
    return isinstance(exc, (TimeoutError, socket.timeout)) or isinstance(reason, (TimeoutError, socket.timeout))


class OllamaBackend:
    """Health: `available()` asks /api/tags once and remembers a yes. A failure (server unreachable, or the model
    not pulled) is remembered only for a while: the server is skipped for BACKOFF_FIRST seconds, doubling per
    failure in a row up to BACKOFF_MAX, and then asked again, so one bad moment does not turn the backend off
    for the whole session. A generation that times out does not count as the server being down. The health
    state is shared by every thread using this backend (a swarm's agents), so it changes under a lock.

    GPU: requests to the local server hold a slot of the GPU gate (`llm.gpu`) while they run; remote servers
    are not gated. Build backends through `llm.profiles.ollama_backend`, which picks the model's one window."""

    name = "ollama"

    def __init__(self, model: str, host: str | None = None, timeout: float = 300.0, keep_alive: str = "10m",
                 num_ctx: int | None = None):
        """`num_ctx` is the context window to load the model with. None leaves the server's default, which is
        small (4096 tokens on current Ollama): a longer prompt is cut from the front without an error. Ollama
        reloads a model when the window changes, so callers that share a model should share one backend."""
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx if num_ctx and num_ctx > 0 else None
        self._ok: bool | None = None
        self._fails = 0                   # failures in a row
        self._down_until = 0.0            # monotonic time before which the server is not asked again
        self._clock = time.monotonic      # tests swap it
        self._health = threading.Lock()
        self.local = is_local_host(self.host)

    def _mark_down(self) -> None:
        with self._health:
            self._fails += 1
            self._ok = None
            self._down_until = self._clock() + min(BACKOFF_MAX, BACKOFF_FIRST * 2 ** (self._fails - 1))

    def _mark_up(self) -> None:
        with self._health:
            self._fails = 0
            self._down_until = 0.0
            self._ok = True

    def _slot(self):
        return gpu_slot() if self.local else nullcontext()

    def _failed(self, exc: BaseException) -> None:
        """A request failed: the server is marked down unless the request merely ran out of time."""
        if not _is_timeout(exc):
            self._mark_down()

    def _payload(self, system: str, messages: list[Message], stream: bool, temperature: float, max_tokens: int,
                 stop: list[str] | None, format: dict | None = None) -> dict:
        payload = {
            "model": self.model, "stream": stream, "keep_alive": self.keep_alive,
            "messages": [{"role": "system", "content": system}] +
                        [{"role": m.role, "content": m.content} for m in messages],
            "options": self._options(temperature, max_tokens, stop),
        }
        if format:
            payload["format"] = format    # a JSON schema: Ollama constrains the reply to it
        return payload

    def _open_stream(self, payload: dict):
        """The raw newline-delimited JSON lines of a streamed reply (a context manager; tests swap it)."""
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        return urllib.request.urlopen(req, timeout=self.timeout)  # noqa: S310 - local, configured host

    def _options(self, temperature: float, max_tokens: int, stop: list[str] | None = None) -> dict:
        opts: dict = {"temperature": temperature, "num_predict": max_tokens}
        if stop:
            opts["stop"] = stop
        if self.num_ctx:
            opts["num_ctx"] = self.num_ctx
        return opts

    def _request(self, path: str, payload: dict | None, timeout: float) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.host + path, data=data,
                                     headers={"Content-Type": "application/json"},
                                     method="POST" if data else "GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - local, configured host
            return json.loads(resp.read().decode("utf-8"))

    def available(self) -> bool:
        with self._health:
            if self._ok:
                return True
            if self._clock() < self._down_until:
                return False
        try:
            tags = self._request("/api/tags", None, timeout=1.5)
        except (OSError, ValueError, urllib.error.URLError):
            self._mark_down()
            return False
        names = {m.get("name", "") for m in tags.get("models", [])}
        if self.model in names or f"{self.model}:latest" in names or any(n.split(":")[0] == self.model for n in names):
            self._mark_up()
            return True
        self._mark_down()                 # up, but the model is not pulled (yet): ask again later
        return False

    def complete(self, system: str, messages: list[Message], max_tokens: int = 1024,
                 temperature: float = 0.2, stop: list[str] | None = None, format: dict | None = None) -> Completion:
        payload = self._payload(system, messages, False, temperature, max_tokens, stop, format)
        try:
            with self._slot():
                out = self._request("/api/chat", payload, timeout=self.timeout)
        except (OSError, urllib.error.URLError) as exc:
            self._failed(exc)
            raise BackendError(f"ollama unreachable at {self.host}: {exc}") from exc
        if "error" in out:
            raise BackendError(f"ollama: {out['error']}")
        self._mark_up()
        return Completion(out.get("message", {}).get("content", ""), self.model, self.name,
                          out.get("prompt_eval_count", 0), out.get("eval_count", 0), out.get("done_reason", ""))

    def stream(self, system: str, messages: list[Message], max_tokens: int = 1024, temperature: float = 0.2,
               stop: list[str] | None = None, usage: dict | None = None):
        """Yield the reply as it is generated (Ollama's newline-delimited JSON stream). On the final `done` chunk,
        `usage` (when given) is filled with input_tokens, output_tokens and done_reason, and the server is marked up.
        The GPU slot is held until the stream ends or the caller stops reading."""
        payload = self._payload(system, messages, True, temperature, max_tokens, stop)
        try:
            with self._slot(), self._open_stream(payload) as resp:
                for raw in resp:
                    if not raw.strip():
                        continue
                    chunk = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                    if "error" in chunk:
                        raise BackendError(f"ollama: {chunk['error']}")
                    piece = chunk.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if chunk.get("done"):
                        if usage is not None:
                            usage.update(input_tokens=int(chunk.get("prompt_eval_count") or 0),
                                         output_tokens=int(chunk.get("eval_count") or 0),
                                         done_reason=chunk.get("done_reason", ""))
                        self._mark_up()
                        return
        except (OSError, urllib.error.URLError, ValueError) as exc:
            if not isinstance(exc, ValueError):
                self._failed(exc)
            raise BackendError(f"ollama stream failed at {self.host}: {exc}") from exc
