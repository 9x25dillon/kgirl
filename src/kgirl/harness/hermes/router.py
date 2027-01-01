"""Hermes routing policy: which model serves which role, and what a request means.

Roles (the only thing callers name — never a vendor):

    scout  retrieval reranking, repo/task summaries, trajectory distillation
           -> Claude (cheap tier), falls back to the local coder model
    smith  code edits, compile/test fix loops
           -> local Ollama coder; Claude only if KGIRL_ALLOW_CLOUD_CODE=1
    jev    one-token-ish per-step decisions for Meeseeks agents
           -> smallest local model, then the local coder
    build  whole modules and test suites written from a spec (mind/builder.py)
           -> KGIRL_BUILD_MODEL (default: the smith model); Claude only if KGIRL_ALLOW_CLOUD_CODE=1
    chat   conversation, reflection and long-form writing (mind/)
           -> KGIRL_CHAT_MODEL (default: the build model, so one model stays resident on the GPU),
              then the build model; Claude first only if KGIRL_CHAT_CLOUD=1 and not local-only

Every local backend is built by `llm.profiles.ollama_backend`, which loads a model with ONE context window
(its profile's): the 7b used by smith, build and chat gets KGIRL_MIND_CTX (default 8192, the launcher sets
16384; 0 keeps the server's default) whichever role calls it. Before, smith kept the server's default window
for the same model, and Ollama reloaded the model each time a swarm started or ended inside a chat session.
A conversation prompt carries memory, summaries and tool results, and the server would cut a longer prompt
from the front without saying so, so the big window is the one every role shares.

Each role is an ordered fallback chain. A BackendError moves to the next link;
exhausting the chain raises NoBackend with every link's reason, so failures are
explained instead of silent.
"""

from __future__ import annotations

import inspect
import os
import re
import threading
from dataclasses import dataclass
from enum import Enum

from ..llm import AnthropicBackend, Backend, BackendError, Completion, Message, WeightRegistry
from ..llm.profiles import DEFAULT_MIND_CTX, mind_ctx, ollama_backend  # noqa: F401  (re-exported: helix imports mind_ctx)

SCOUT, SMITH, JEV, CHAT, BUILD = "scout", "smith", "jev", "chat", "build"
ALL_ROLES = (SCOUT, SMITH, JEV, CHAT, BUILD)


def _accepts(fn, name: str) -> bool:
    """Does `fn` take keyword `name`? Optional backend keywords (`format`, `usage`) go only to backends that do,
    so older backends and test fakes keep working unchanged."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())



class NoBackend(BackendError):
    pass


class Intent(str, Enum):
    ASK = "ask"          # explain / where / how does X work
    TASK = "task"        # change code: fix, implement, refactor, add
    BLAST = "blast"      # impact analysis
    ARCH = "arch"        # architecture overview of a repo
    RECALL = "recall"    # what do we remember about X


_INTENT_RULES: list[tuple[Intent, re.Pattern]] = [
    (Intent.BLAST, re.compile(r"\b(blast|impact|who (uses|calls|imports)|depends on|break if|affected)\b", re.I)),
    (Intent.ARCH, re.compile(r"\b(architecture|overview|structure|layout|map of)\b", re.I)),
    (Intent.RECALL, re.compile(r"\b(remember|recall|last time|lesson|memory of)\b", re.I)),
    (Intent.TASK, re.compile(r"^\s*(fix|implement|add|refactor|rename|remove|delete|write|create|make|port|"
                             r"update|upgrade|migrate|optimi[sz]e|compile|build)\b", re.I)),
]


def classify(text: str) -> Intent:
    for intent, pat in _INTENT_RULES:
        if pat.search(text):
            return intent
    return Intent.ASK


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    failures: int = 0


class Router:
    def __init__(self, chains: dict[str, list[Backend]], registry: WeightRegistry | None = None):
        self.chains = chains
        self._initial_chains: dict[str, list[Backend]] = {r: list(c) for r, c in chains.items()}
        self.registry = registry or WeightRegistry()
        self.active_situations: dict[str, str] = {}
        self.usage: dict[str, Usage] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "Router":
        smith_model = os.environ.get("KGIRL_SMITH_MODEL", "qwen2.5-coder:7b")
        jev_model = os.environ.get("KGIRL_JEV_MODEL", "qwen2.5-coder:1.5b")
        scout = AnthropicBackend()
        smith = ollama_backend(smith_model)
        jev = ollama_backend(jev_model, timeout=60.0)
        smith_chain: list[Backend] = [smith]
        build = ollama_backend(os.environ.get("KGIRL_BUILD_MODEL", smith_model), timeout=600.0)
        build_chain: list[Backend] = [build]
        chat_model = os.environ.get("KGIRL_CHAT_MODEL", build.model)
        chat_chain: list[Backend] = [build] if chat_model == build.model else \
            [ollama_backend(chat_model, timeout=600.0), build]
        if os.environ.get("KGIRL_LOCAL_ONLY") == "1":  # no cloud model in any chain, see docs/PRIVACY.md
            return cls({SCOUT: [smith], SMITH: smith_chain, JEV: [jev, smith], CHAT: chat_chain, BUILD: build_chain})
        if os.environ.get("KGIRL_ALLOW_CLOUD_CODE") == "1":
            cloud = AnthropicBackend(os.environ.get("KGIRL_CLOUD_CODE_MODEL", "claude-opus-5"))
            smith_chain.append(cloud)
            build_chain.append(cloud)
        if os.environ.get("KGIRL_CHAT_CLOUD") == "1":
            chat_chain = [scout, *chat_chain]
        return cls({SCOUT: [scout, smith], SMITH: smith_chain, JEV: [jev, smith], CHAT: chat_chain,
                    BUILD: build_chain})

    def context_tokens(self, role: str) -> int | None:
        """The context window the first backend of `role` asks for (None: the server's default, or no chain)."""
        for b in self.chains.get(role, []):
            return getattr(b, "num_ctx", None)
        return None

    def pick(self, role: str) -> Backend | None:
        for b in self.chains.get(role, []):
            if b.available():
                return b
        return None

    def describe(self) -> dict[str, list[str]]:
        return {role: [f"{b.name}:{b.model}{'' if b.available() else ' (down)'}" for b in chain]
                for role, chain in self.chains.items()}

    def _target_roles(self, role: str) -> list[str]:
        key = (role or CHAT).strip().lower()
        if key in ("all", "*"):
            return list(self.chains.keys()) or list(ALL_ROLES)
        if key not in self.chains and key not in ALL_ROLES:
            raise ValueError(f"unknown role {role!r}; choose from {', '.join(ALL_ROLES)} or 'all'")
        return [key]

    def set_role(self, role: str, backend: Backend, *, prepend: bool = True,
                 situation: str | None = None) -> list[str]:
        """Hot-swap the backend for one role (or 'all') while keeping fallback links intact."""
        roles = self._target_roles(role)
        with self._lock:
            for r in roles:
                existing = [b for b in self.chains.get(r, []) if not (b.name == backend.name and b.model == backend.model)]
                self.chains[r] = [backend, *existing] if prepend else [backend]
                if situation:
                    self.active_situations[r] = situation
                else:
                    self.active_situations.pop(r, None)
        return roles

    def reset_roles(self, role: str = "all") -> list[str]:
        roles = self._target_roles(role)
        with self._lock:
            for r in roles:
                if r in self._initial_chains:
                    self.chains[r] = list(self._initial_chains[r])
                self.active_situations.pop(r, None)
        return roles

    def use_model(self, *, model: str | None = None, weights: str | None = None,
                  quant: str | None = None, backend: str | None = None,
                  role: str = CHAT, situation: str | None = None,
                  prepend: bool = True, device: str = "auto") -> dict[str, object]:
        """Switch one role (or 'all') to a specific model, weight checkpoint, quant, or situation."""
        if situation and not (model or weights):
            b, info = self.registry.resolve_situation(situation, quant=quant, weights=weights, device=device)
        else:
            b, info = self.registry.build_backend(
                model=model, weights=weights, quant=quant, backend=backend, device=device,
            )
            if situation:
                info["situation"] = situation
        roles = self.set_role(role, b, prepend=prepend, situation=info.get("situation"))
        return {**info, "roles": roles, "available": b.available()}

    def use_situation(self, situation: str, *, role: str = CHAT, quant: str | None = None,
                      weights: str | None = None, device: str = "auto") -> dict[str, object]:
        return self.use_model(situation=situation, role=role, quant=quant, weights=weights, device=device)

    def save_situation(self, situation: str, *, model: str | None = None, weights: str | None = None,
                       quant: str | None = None, backend: str | None = None, description: str = "") -> dict[str, object]:
        return self.registry.save_situation(
            situation, model=model, weights=weights, quant=quant, backend=backend, description=description,
        )

    def list_weights(self) -> str:
        return self.registry.render_catalog(self.describe())

    def _override_backend(self, *, situation: str | None = None, model: str | None = None,
                          weights: str | None = None, quant: str | None = None) -> Backend | None:
        if not (situation or model or weights or quant):
            return None
        if situation and not (model or weights):
            b, _ = self.registry.resolve_situation(situation, quant=quant, weights=weights)
            return b
        b, _ = self.registry.build_backend(model=model, weights=weights, quant=quant)
        return b

    def complete(self, role: str, system: str, messages: list[Message], max_tokens: int = 1024,
                 temperature: float = 0.2, stop: list[str] | None = None, format: dict | None = None,
                 *, situation: str | None = None, model: str | None = None,
                 weights: str | None = None, quant: str | None = None) -> Completion:
        """`format`: a JSON schema for backends that can constrain their reply (Ollama); others get the plain call,
        so the caller always parses with a fallback."""
        reasons: list[str] = []
        override = self._override_backend(situation=situation, model=model, weights=weights, quant=quant)
        chain = [override, *self.chains.get(role, [])] if override is not None else list(self.chains.get(role, []))
        for b in chain:
            if not b.available():
                reasons.append(f"{b.name}:{b.model} unavailable")
                continue
            try:
                extra = {"format": format} if format and _accepts(b.complete, "format") else {}
                out = b.complete(system, messages, max_tokens=max_tokens, temperature=temperature, stop=stop, **extra)
            except BackendError as exc:
                reasons.append(f"{b.name}:{b.model} {exc}")
                with self._lock:
                    self.usage.setdefault(role, Usage()).failures += 1
                continue
            with self._lock:
                u = self.usage.setdefault(role, Usage())
                u.calls += 1
                u.input_tokens += out.input_tokens
                u.output_tokens += out.output_tokens
            return out
        raise NoBackend(f"no backend could serve role {role!r}: " + "; ".join(reasons or ["empty chain"]))

    def stream(self, role: str, system: str, messages: list[Message], max_tokens: int = 1024,
               temperature: float = 0.2, stop: list[str] | None = None, usage: dict | None = None,
               *, situation: str | None = None, model: str | None = None,
               weights: str | None = None, quant: str | None = None):
        """Yield text pieces from the first backend that can stream; otherwise one piece from `complete`.
        `usage`, when given, ends up with backend, model, input_tokens, output_tokens and done_reason (zeros when
        the backend reports none)."""
        override = self._override_backend(situation=situation, model=model, weights=weights, quant=quant)
        backend = override if (override is not None and override.available()) else self.pick(role)
        if backend is not None and hasattr(backend, "stream"):
            n = 0
            got: dict = {}
            extra = {"usage": got} if usage is not None and _accepts(backend.stream, "usage") else {}
            try:
                for piece in backend.stream(system, messages, max_tokens=max_tokens, temperature=temperature,
                                            stop=stop, **extra):
                    n += 1
                    yield piece
                with self._lock:
                    u = self.usage.setdefault(role, Usage())
                    u.calls += 1
                    u.input_tokens += int(got.get("input_tokens") or 0)
                    u.output_tokens += int(got.get("output_tokens") or 0)
                if usage is not None:
                    usage.update(backend=backend.name, model=backend.model,
                                 input_tokens=int(got.get("input_tokens") or 0),
                                 output_tokens=int(got.get("output_tokens") or 0),
                                 done_reason=got.get("done_reason", ""))
                return
            except BackendError:
                if n:          # half an answer was already shown: don't start a second one
                    raise
        out = self.complete(role, system, messages, max_tokens, temperature, stop,
                            situation=situation, model=model, weights=weights, quant=quant)
        if usage is not None:
            usage.update(backend=out.backend, model=out.model, input_tokens=out.input_tokens,
                         output_tokens=out.output_tokens, done_reason=getattr(out, "stop_reason", "") or "")
        yield out.text

    def as_service(self):
        """Adapter for `bus.serve('llm.complete', router.as_service())`."""
        def serve(p: dict) -> Completion:
            msgs = [m if isinstance(m, Message) else Message(**m) for m in p["messages"]]
            return self.complete(
                p["role"], p.get("system", ""), msgs, p.get("max_tokens", 1024),
                p.get("temperature", 0.2), p.get("stop"), format=p.get("format"),
                situation=p.get("situation"), model=p.get("model"),
                weights=p.get("weights"), quant=p.get("quant"),
            )
        return serve
