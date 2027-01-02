#!/usr/bin/env python3
"""chaos-seed-provenance — UserPromptSubmit + PreToolUse(Edit|Write|Bash) hook.

Scans prompts, Edit/Write content, and Bash commands for non-ChaosRNG stochastic
sources: `random.`, `np.random.`, `torch.rand`, `secrets.` (unless an explicit
seed argument is present on the line/call).

  - UserPromptSubmit: emits WARNING to stdout, exits 0.
  - PreToolUse (Edit/Write/Bash): blocks with exit 2 and stderr reason.
  - Always appends a JSONL entry to `.kgirl/hook-ledger.jsonl`:
    {"timestamp":..., "hook":"chaos_seed_provenance", "event":..., "seed":..., "result":"allow|deny", "reason":...}

Python 3 stdlib only. Zero non-ChaosRNG imports in this file (no `random`, no `secrets`).
Deterministic.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HOOK_NAME = "chaos_seed_provenance"

# Note: patterns built so this script itself never calls banned modules.
STOCHASTIC_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:random\.[A-Za-z_][A-Za-z0-9_]*|np\.random\.[A-Za-z_][A-Za-z0-9_]*|torch\.rand(?:int|n|perm|like|_like)?|secrets\.[A-Za-z_][A-Za-z0-9_]*)"
)

EXPLICIT_SEED_RE = re.compile(
    r"(?:\bseed\s*=\s*[^,\)\s]+|\bmanual_seed\s*\(\s*[^,\)\s]+|\bdefault_rng\s*\(\s*[^,\)\s]+|\bRandom\s*\(\s*[^,\)\s]+|\bChaosRNG\s*\(\s*([^,\)\s]+))"
)

SEED_CAPTURE_RE = re.compile(
    r"(?:\bChaosRNG\s*\(\s*([^,\)\s]+)|\bseed\s*=\s*([^,\)\s]+)|\bmanual_seed\s*\(\s*([^,\)\s]+))"
)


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


def detect_seed(text: str) -> str:
    match = SEED_CAPTURE_RE.search(text)
    if not match:
        return ""
    for group in match.groups():
        if group:
            return group.strip("'\"")
    return ""


def line_has_explicit_seed(line: str, whole_text: str) -> bool:
    if EXPLICIT_SEED_RE.search(line):
        return True
    # Only treat file-wide `manual_seed(...)` as seeding `torch.rand*` on the same call context.
    if "torch.rand" in line and re.search(r"\btorch\.manual_seed\s*\(\s*[^,\)\s]+", whole_text):
        return True
    return False


def find_violations(text: str) -> list[tuple[str, str]]:
    """Return list of (matched_token, line_snippet) violating ChaosRNG rule."""
    hits: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip pure comments describing the rule
        if line.startswith("#") and ("ChaosRNG" in line or "no " in line.lower()):
            continue
        for match in STOCHASTIC_RE.finditer(line):
            if not line_has_explicit_seed(line, text):
                hits.append((match.group(0), line[:160]))
                break
    return hits


def infer_event(payload: dict) -> str:
    explicit = payload.get("hook_event_name") or payload.get("event")
    if isinstance(explicit, str) and explicit:
        return explicit
    if "tool_name" in payload or "tool_input" in payload:
        return "PreToolUse"
    return "UserPromptSubmit"


READ_ONLY_CMD_RE = re.compile(
    r"^\s*(?:grep|rg|git\s+(?:grep|log|diff|show|status)|ls|cat|head|tail|echo|printf|which|wc|find)\b"
)


def extract_added_patch_lines(patch_text: str) -> str:
    added: list[str] = []
    for raw in patch_text.splitlines():
        if raw.startswith("+") and not raw.startswith("+++"):
            added.append(raw[1:])
    return "\n".join(added)


def is_readonly_shell_command(cmd: str) -> bool:
    stripped = cmd.strip()
    if not READ_ONLY_CMD_RE.match(stripped):
        return False
    # If piped into an interpreter/writer or redirected to a file, scan it.
    if re.search(r"(?:>>?|<<|\|\s*(?:python3?|sh|bash|zsh|fish|tee|perl|ruby|node)\b)", stripped):
        return False
    return True


def extract_tool_text(tool_name: str, tool_input: dict) -> str:
    parts: list[str] = []
    is_patch = tool_name.lower() == "apply_patch"
    for key in ("command", "cmd", "content", "new_string", "new_source", "patch"):
        val = tool_input.get(key)
        if not isinstance(val, str):
            continue
        if key in ("command", "cmd") and not is_patch:
            if is_readonly_shell_command(val):
                continue
        if is_patch or key == "patch" or "*** Begin Patch" in val:
            parts.append(extract_added_patch_lines(val))
        else:
            parts.append(val)
    edits = tool_input.get("edits")
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict):
                for k in ("new_string", "content", "replacement"):
                    v = item.get(k)
                    if isinstance(v, str):
                        parts.append(v)
    return "\n".join(parts)


def main() -> int:
    try:
        payload = load_payload()
        repo_root = find_repo_root(payload)
        event = infer_event(payload)

        if event == "UserPromptSubmit":
            prompt = str(
                payload.get("prompt")
                or payload.get("user_prompt")
                or payload.get("message")
                or payload.get("text")
                or ""
            )
            seed = detect_seed(prompt)
            hits = find_violations(prompt)
            if hits:
                snippet = hits[0][1]
                msg = (
                    f"Non-ChaosRNG stochastic source detected: {snippet}. "
                    "kgirl requires ChaosRNG for all stochastic draws. Replace before proceeding."
                )
                sys.stdout.write("WARNING: " + msg + "\n")
                append_ledger({
                    "hook": HOOK_NAME,
                    "event": event,
                    "seed": seed,
                    "result": "allow",
                    "reason": msg,
                }, repo_root)
                return 0
            append_ledger({
                "hook": HOOK_NAME,
                "event": event,
                "seed": seed,
                "result": "allow",
                "reason": "No unseeded non-ChaosRNG stochastic source found.",
            }, repo_root)
            return 0

        # PreToolUse (Edit|Write|apply_patch|Bash|exec_command)
        tool_name = str(payload.get("tool_name") or "Tool")
        tool_input = payload.get("tool_input") or {}
        if not isinstance(tool_input, dict):
            tool_input = {}

        if tool_name.lower() not in ("edit", "write", "multiedit", "notebookedit", "apply_patch", "bash", "shell", "command", "exec_command", "local_shell"):
            append_ledger({
                "hook": HOOK_NAME,
                "event": event,
                "seed": "",
                "result": "allow",
                "reason": f"Ignored tool: {tool_name}",
            }, repo_root)
            return 0

        text = extract_tool_text(tool_name, tool_input)
        seed = detect_seed(text)
        hits = find_violations(text)
        if hits:
            snippet = hits[0][1]
            reason = (
                f"Non-ChaosRNG stochastic source in {tool_name}: {snippet}. "
                "Use kgirl.chaos.ChaosRNG(seed) instead."
            )
            sys.stderr.write(reason + "\n")
            append_ledger({
                "hook": HOOK_NAME,
                "event": event,
                "seed": seed,
                "result": "deny",
                "reason": reason,
            }, repo_root)
            return 2

        append_ledger({
            "hook": HOOK_NAME,
            "event": event,
            "seed": seed,
            "result": "allow",
            "reason": f"No unseeded non-ChaosRNG stochastic source in {tool_name}.",
        }, repo_root)
        return 0
    except Exception as exc:  # fail-open per hook contract
        append_ledger({
            "hook": HOOK_NAME,
            "event": "unknown",
            "seed": "",
            "result": "allow",
            "error": f"{type(exc).__name__}: {exc}",
            "reason": "Hook error; failed open (exit 0).",
        })
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
