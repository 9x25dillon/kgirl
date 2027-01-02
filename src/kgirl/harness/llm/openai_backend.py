"""OpenAI-compatible chat backend for local servers (llama-server ``/v1/chat/completions``).

Used by the dual-mind judge lane. Availability probes ``/health`` on every call (no cache)
because the judge server is started on demand and may appear or disappear between calls.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .base import BackendError, Completion, Message


class OpenAICompatBackend:
    name = "openai_compat"

    def __init__(self, base_url: str, model: str = "local", *, api_key: str = "local",
                 timeout_s: float = 300.0, name: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        if name:
            self.name = name

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self._url("/health"), timeout=2.0) as resp:  # noqa: S310 (localhost only)
                return resp.status == 200
        except (OSError, ValueError, urllib.error.URLError):
            return False

    def complete(self, system: str, messages: list[Message], max_tokens: int = 1024,
                 temperature: float = 0.2, stop: list[str] | None = None,
                 format: dict | None = None) -> Completion:
        msgs = [{"role": "system", "content": system}] if system else []
        msgs.extend({"role": m.role, "content": m.content} for m in messages)
        payload: dict = {
            "model": self.model,
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if stop:
            payload["stop"] = stop
        if format is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": format}}
        req = urllib.request.Request(
            self._url("/v1/chat/completions"),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 (localhost only)
                raw = json.loads(resp.read().decode("utf-8"))
        except (OSError, ValueError, urllib.error.URLError) as exc:
            raise BackendError(f"{self.name} call to {self.base_url} failed: {exc}") from exc
        choice = (raw.get("choices") or [{}])[0]
        usage = raw.get("usage") or {}
        return Completion(
            text=(choice.get("message") or {}).get("content") or "",
            model=raw.get("model") or self.model,
            backend=self.name,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            stop_reason=choice.get("finish_reason") or "",
            meta={"id": raw.get("id", "")},
        )
