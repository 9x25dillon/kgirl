#!/usr/bin/env python3
"""codex-lifecycle-defaults — PreToolUse(Bash) guard hook for kgirl.

Blocks destructive shell operations:
  - --no-verify
  - git reset --hard
  - git push --force (and -f / --force-with-lease? Note: blocks --force & -f on git push)
  - rm -rf / (root deletion)

Never blocks: git status, git diff, ls, cat, pytest, ruff.
Exit 0 = allow, Exit 2 = block. Python 3 stdlib only. Deterministic.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HOOK_NAME = "codex_lifecycle_defaults"

SAFE_PREFIXES = (
    "git status",
    "git diff",
    "ls",
    "cat ",
    "pytest",
    "ruff",
)

# Ordered deterministic list: (label, regex)
BLOCKED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("--no-verify", re.compile(r"(?:^|\s)--no-verify(?:\s|$)")),
    ("git reset --hard", re.compile(r"\bgit\s+(?:-[^\n]*\s+)?reset\s+(?:[^\n]*\s+)?--hard\b")),
    ("git push --force", re.compile(r"\bgit\s+(?:-[^\n]*\s+)?push\s+(?:[^\n]*\s+)?(?:--force(?:-with-lease)?|-f)(?:\s|$)")),
    (
        "rm -rf /",
        re.compile(
            r"\brm\s+(?:-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*|-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*|--recursive\s+--force|--force\s+--recursive|-r\s+-f|-f\s+-r)\s+(?:--no-preserve-root\s+)?/(?:\*|\s|$|;|&|\|)"
        ),
    ),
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


def is_simple_safe_command(cmd: str) -> bool:
    stripped = cmd.strip()
    if not stripped:
        return True
    # Only fast-allow if there are no command chains/subshells hiding blocked commands.
    if any(tok in stripped for tok in (";", "&&", "||", "|", "`", "$(", "\n")):
        return False
    return stripped in ("cat", "ls") or stripped.startswith(SAFE_PREFIXES)


def main() -> int:
    try:
        payload = load_payload()
        repo_root = find_repo_root(payload)
        event = str(payload.get("hook_event_name") or payload.get("event") or "PreToolUse")
        tool_name = str(payload.get("tool_name") or "")
        tool_input = payload.get("tool_input") or {}
        if not isinstance(tool_input, dict):
            tool_input = {}

        if tool_name and tool_name.lower() not in ("bash", "shell", "command", "exec_command", "local_shell"):
            append_ledger({
                "hook": HOOK_NAME,
                "event": event,
                "tool": tool_name,
                "result": "allow",
                "reason": "Non-Bash tool ignored.",
            }, repo_root)
            return 0

        command = str(tool_input.get("command") or tool_input.get("cmd") or "")
        if is_simple_safe_command(command):
            append_ledger({
                "hook": HOOK_NAME,
                "event": event,
                "tool": tool_name or "Bash",
                "result": "allow",
                "reason": "Simple safe command allowlisted.",
            }, repo_root)
            return 0

        for label, pattern in BLOCKED_PATTERNS:
            if pattern.search(command):
                reason = (
                    f"Blocked by kgirl Codex lifecycle hook: {label}. "
                    "Use kgirl undo or the signed change record instead."
                )
                sys.stderr.write(reason + "\n")
                append_ledger({
                    "hook": HOOK_NAME,
                    "event": event,
                    "tool": tool_name or "Bash",
                    "matched_pattern": label,
                    "result": "deny",
                    "reason": reason,
                }, repo_root)
                return 2

        append_ledger({
            "hook": HOOK_NAME,
            "event": event,
            "tool": tool_name or "Bash",
            "result": "allow",
            "reason": "No blocked lifecycle pattern matched.",
        }, repo_root)
        return 0
    except Exception as exc:  # fail-open per hook contract
        append_ledger({
            "hook": HOOK_NAME,
            "event": "PreToolUse",
            "result": "allow",
            "error": f"{type(exc).__name__}: {exc}",
            "reason": "Hook error; failed open (exit 0).",
        })
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
