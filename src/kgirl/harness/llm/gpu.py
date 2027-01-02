"""The GPU gate: how many model requests may run on the local Ollama server at once.

The RTX 2080 SUPER has 8 GiB. Ollama runs OLLAMA_NUM_PARALLEL requests at once (default 1 here) and queues
the rest, but every parallel slot also reserves its own KV cache, so a swarm firing 4–6 requests at a
24k-token window either queues blindly inside the server or spills to CPU. This gate makes the queue
visible and bounded in-process: one slot per parallel request the server is configured for. Swarm and
Builder keep their thread pools for CPU work (sandboxes, scoring); only the model call waits here.

`OllamaBackend.complete/stream` take a slot themselves when they talk to the local server; remote servers
(the phone, a router) are other machines' memory and are never gated. Callers never take a slot themselves.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Iterator

_lock = threading.Lock()
_sem: threading.BoundedSemaphore | None = None
_size = 0
_busy = 0


def slots() -> int:
    """OLLAMA_NUM_PARALLEL (default 1), at least 1."""
    try:
        return max(1, int(os.environ.get("OLLAMA_NUM_PARALLEL", "1") or 1))
    except ValueError:
        return 1


def _semaphore() -> threading.BoundedSemaphore:
    global _sem, _size
    with _lock:
        if _sem is None:
            _size = slots()
            _sem = threading.BoundedSemaphore(_size)
        return _sem


def reset() -> None:
    """Forget the gate (tests, or after OLLAMA_NUM_PARALLEL changed). Only call with no request in flight."""
    global _sem, _size, _busy
    with _lock:
        _sem, _size, _busy = None, 0, 0


@contextmanager
def gpu_slot(timeout: float | None = None) -> Iterator[None]:
    """Hold one GPU slot for the duration. Raises TimeoutError when none frees up within `timeout` seconds."""
    global _busy
    sem = _semaphore()
    got = sem.acquire() if timeout is None else sem.acquire(timeout=timeout)
    if not got:
        raise TimeoutError(f"no GPU slot free within {timeout}s ({_size} in use)")
    with _lock:
        _busy += 1
    try:
        yield
    finally:
        with _lock:
            _busy -= 1
        sem.release()


def gpu_busy() -> int:
    """Slots in use right now."""
    with _lock:
        return _busy


def is_local_host(host: str | None) -> bool:
    """Is `host` (an Ollama URL; None = OLLAMA_HOST or the default) this machine's own server on :11434?"""
    h = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
    h = h.split("://", 1)[-1]
    if h.startswith("["):                                   # [::1]:11434
        name, _, port = h[1:].partition("]")
        port = port.lstrip(":")
    else:
        name, _, port = h.partition(":")
    return name in ("localhost", "127.0.0.1", "::1", "0.0.0.0") and port in ("", "11434")
