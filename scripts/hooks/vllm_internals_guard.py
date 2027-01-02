#!/usr/bin/env python3
"""vllm-internals-guard — advisory UserPromptSubmit hook for kgirl.

Reminds the user/agent that vLLM Hook v1 is available when prompts discuss
vLLM internals, activation steering, attention probing, or hidden-state capture.
Always exits 0 (advisory only). Python 3 stdlib only. Deterministic.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HOOK_NAME = "vllm_internals_guard"
REMINDER = (
    "vLLM Hook v1 is available for model-internals programming: passive probing "
    "or active steering via config file. Use it instead of patching vLLM internals directly."
)

TRIGGER_PATTERNS = [
    re.compile(r"\bvllm\b.*\b(internal|patch|hook|layer|module|forward|kv[_\s-]?cache)\b", re.IGNORECASE),
    re.compile(r"\b(patch|monkey[\s-]?patch|fork|modify|edit)\b.*\bvllm\b", re.IGNORECASE),
    re.compile(r"\bactivation[\s_-]?steering\b", re.IGNORECASE),
    re.compile(r"\battention[\s_-]?prob(e|ing)\b", re.IGNORECASE),
    re.compile(r"\bhidden[\s_-]?state[\s_-]?(capture|extract|probe|hook|steering)\b", re.IGNORECASE),
    re.compile(r"\bmechanistic[\s_-]?interpretability\b.*\bvllm\b", re.IGNORECASE),
    re.compile(r"\bmodel[\s_-]?internals\b", re.IGNORECASE),
]


def ledger_path(repo_root: Path | None = None) -> Path:
    env_dir = os.environ.get("KGIRL_HOOK_LEDGER_DIR")
    if env_dir:
        return Path(env_dir) / "hook-ledger.jsonl"
    base = repo_root or Path.cwd()
    if (base / ".kgirl").is_dir() or "kgirl" in base.name.lower() or (base / "sustain" / "invariants.yaml").is_file():
        return base / ".kgirl" / "hook-ledger.jsonl"
    return Path.home() / ".local" / "state" / "kgirl-hooks" / "hook-ledger.jsonl"


def find_repo_root(payload: dict) -> Path:
    cwd = payload.get("cwd")
    start = Path(cwd) if isinstance(cwd, str) and cwd else Path.cwd()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() or (candidate / "sustain" / "invariants.yaml").exists():
            return candidate
    return start


def append_ledger(entry: dict, repo_root: Path | None = None) -> None:
    try:
        lp = ledger_path(repo_root)
        lp.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **entry,
        }
        with lp.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        pass


def load_payload() -> dict:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def extract_prompt(payload: dict) -> str:
    for key in ("prompt", "user_prompt", "message", "text"):
        val = payload.get(key)
        if isinstance(val, str):
            return val
    return ""


def main() -> int:
    try:
        payload = load_payload()
        repo_root = find_repo_root(payload)
        prompt = extract_prompt(payload)
        event = str(payload.get("hook_event_name") or payload.get("event") or "UserPromptSubmit")

        matched = [p.pattern for p in TRIGGER_PATTERNS if p.search(prompt)]
        if matched:
            sys.stdout.write(REMINDER + "\n")
            append_ledger({
                "hook": HOOK_NAME,
                "event": event,
                "result": "allow",
                "advisory": True,
                "reason": f"Matched {len(matched)} vLLM-internals pattern(s); emitted Hook v1 reminder.",
            }, repo_root)
        else:
            append_ledger({
                "hook": HOOK_NAME,
                "event": event,
                "result": "allow",
                "advisory": False,
                "reason": "No vLLM-internals trigger matched.",
            }, repo_root)
        return 0
    except Exception as exc:  # fail-open per hook contract
        append_ledger({
            "hook": HOOK_NAME,
            "event": "UserPromptSubmit",
            "result": "allow",
            "error": f"{type(exc).__name__}: {exc}",
            "reason": "Hook error; failed open (exit 0).",
        })
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
