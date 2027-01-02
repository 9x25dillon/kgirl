"""One profile per local model: the context window it is loaded with, roughly what it costs in VRAM, and how
its replies must be read.

Why one window per model: Ollama keeps one copy of a model loaded with one context window. A request asking
for a different `num_ctx` makes it unload and reload the model (seconds of GPU time and a stall for every
other caller). kgirl used to build the smith backend with the server's default window and the build/chat
backend with KGIRL_MIND_CTX for the *same* qwen2.5-coder:7b, so a chat that started a swarm reloaded the
model twice. Every OllamaBackend for the local server is now built through `ollama_backend()`, which takes
the window from here, so one model always asks for one window.

Remote servers (the phone at :11435, a router) are other Ollama processes with their own memory: a caller
may give them their own window, which can never reload the desktop GPU's copy.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from .gpu import is_local_host
from .ollama_backend import OllamaBackend

DEFAULT_MIND_CTX = 8192
QWEN35 = "kwangsuklee/Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-GGUF"


@dataclass(frozen=True)
class ModelProfile:
    model: str
    num_ctx: int | None          # ONE window per model, used by every local backend for it (stops VRAM reloads)
    vram_gb: float               # rough resident size, for the GPU gate's bookkeeping
    thinks: bool = False         # emits <think>…</think> that must be stripped before parsing
    json_ok: bool = True         # accepts Ollama `format` (JSON schema)


def mind_ctx() -> int | None:
    """The big window: KGIRL_MIND_CTX (the launcher sets 16384 since 2026-12-04; 24576 stays fully on an 8 GiB GPU
    only when little else holds VRAM; 32k spills to CPU), default 8192; 0 means the server's default."""
    raw = os.environ.get("KGIRL_MIND_CTX", "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MIND_CTX
    except ValueError:
        value = DEFAULT_MIND_CTX
    return value if value > 0 else None


def _table() -> dict[str, ModelProfile]:
    big = mind_ctx()                                   # read per call: tests and the launcher set it late
    return {p.model: p for p in (
        ModelProfile("qwen2.5-coder:7b", big, 4.7),
        ModelProfile("qwen2.5-coder:14b", big, 9.0),   # does not fit 8 GiB whole; listed so its window is still one
        ModelProfile("qwen2.5-coder:1.5b", 8192, 1.0),
        ModelProfile("qwen2.5:3b", 8192, 1.9),
        ModelProfile("llama3.2:3b", 8192, 2.0),
        ModelProfile("deepseek-r1-distill-7b", 16384, 4.7, thinks=True),
        ModelProfile("nomic-embed-text", 2048, 0.3, json_ok=False),
        ModelProfile(QWEN35, 16384, 5.6, thinks=True),  # not measured: D's bar (bars/qwen35-9b.md) decides
    )}


def _base(model: str) -> str:
    return model[:-len(":latest")] if model.endswith(":latest") else model


def model_profile(model: str) -> ModelProfile:
    """The profile for `model` (":latest" ignored). An unknown model gets the big window, so it is at least
    consistent with itself: every caller of the same unknown model still asks for the same window."""
    table = _table()
    return table.get(model) or table.get(_base(model)) or ModelProfile(model, mind_ctx(), 0.0)


def ollama_backend(model: str, *, timeout: float = 300.0, host: str | None = None, keep_alive: str = "10m",
                   num_ctx: int | None = None) -> OllamaBackend:
    """The only way the harness builds an OllamaBackend. On the local server the window always comes from the
    model's profile (`num_ctx` is ignored there, on purpose). On a remote server `num_ctx`, when given, wins."""
    window = model_profile(model).num_ctx if is_local_host(host) or not num_ctx else num_ctx
    return OllamaBackend(model, host=host, timeout=timeout, keep_alive=keep_alive, num_ctx=window)


_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.S)


def strip_think(text: str) -> str:
    """Remove a leading <think>…</think> block (reasoning-distilled models); identity when there is none. An
    unclosed <think> (the reply was cut off mid-thought) leaves nothing usable, so it gives ""."""
    if not text:
        return text
    out = _THINK.sub("", text, count=1)
    if out is text or out == text:
        stripped = text.lstrip()
        if stripped.startswith("<think>") and "</think>" not in stripped:
            return ""
    return out
