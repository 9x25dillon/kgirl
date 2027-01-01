#!/usr/bin/env python3
"""protected-file-guard — PreToolUse(Edit|Write) guard hook for kgirl.

Reads `protected_paths` from `<repo>/sustain/invariants.yaml` using a minimal
Python stdlib YAML-subset parser (falls back to a hardcoded list if absent).
Blocks edits to protected paths with exit 2.
Never blocks edits to tests/, docs/, or src/kgirl/ outside the protected list.
Python 3 stdlib only. Deterministic.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HOOK_NAME = "protected_file_guard"

DEFAULT_PROTECTED_PATHS: tuple[str, ...] = (
    "Makefile",
    "pyproject.toml",
    ".env",
    ".env.*",
    ".git/config",
    ".github/workflows/*",
    ".gitlab-ci.yml",
    ".circleci/config.yml",
    "sustain/invariants.yaml",
    "*sensor*.yaml",
    "*sensor*.yml",
    "*sensor*.json",
    "*sensor*.toml",
    "sensors/*",
)


def ledger_path(repo_root: Path) -> Path:
    env_dir = os.environ.get("KGIRL_HOOK_LEDGER_DIR")
    if env_dir:
        return Path(env_dir) / "hook-ledger.jsonl"
    if (repo_root / ".kgirl").is_dir() or "kgirl" in repo_root.name.lower() or (repo_root / "sustain" / "invariants.yaml").is_file():
        return repo_root / ".kgirl" / "hook-ledger.jsonl"
    return Path.home() / ".local" / "state" / "kgirl-hooks" / "hook-ledger.jsonl"


def append_ledger(repo_root: Path, entry: dict) -> None:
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


def find_repo_root(payload: dict) -> Path:
    cwd = payload.get("cwd")
    start = Path(cwd) if isinstance(cwd, str) and cwd else Path.cwd()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() or (candidate / "sustain" / "invariants.yaml").exists():
            return candidate
    return start


def parse_protected_paths_yaml(yaml_path: Path) -> list[str]:
    """Minimal deterministic YAML parser for `protected_paths:` lists."""
    text = yaml_path.read_text(encoding="utf-8")
    items: list[str] = []
    in_section = False
    section_indent = 0
    for raw_line in text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw_line).rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if re.match(r"^protected_paths\s*:", stripped):
            in_section = True
            section_indent = indent
            inline = stripped.split(":", 1)[1].strip()
            if inline.startswith("[") and inline.endswith("]"):
                inner = inline[1:-1].strip()
                if inner:
                    for part in inner.split(","):
                        val = part.strip().strip("'\"")
                        if val:
                            items.append(val)
                in_section = False
            continue

        if in_section:
            if indent <= section_indent and not stripped.startswith("-"):
                in_section = False
                continue
            if stripped.startswith("-"):
                val = stripped[1:].strip().strip("'\"")
                if val:
                    items.append(val)
    return items


def load_protected_paths(repo_root: Path, has_explicit_cwd: bool) -> tuple[list[str], str]:
    inv = repo_root / "sustain" / "invariants.yaml"
    if inv.is_file():
        parsed = parse_protected_paths_yaml(inv)
        if parsed:
            return parsed, str(inv)
    # Scope fallback list to kgirl repos or standalone invocations (no false blocks on unrelated repos).
    is_kgirl = (
        os.environ.get("KGIRL_FORCE_PROTECTED_GUARD") == "1"
        or "kgirl" in repo_root.name.lower()
        or (repo_root / ".kgirl").is_dir()
        or not has_explicit_cwd
        or not (repo_root / ".git").exists()
    )
    if is_kgirl:
        return list(DEFAULT_PROTECTED_PATHS), "default_fallback"
    return [], "non_kgirl_repo_skipped"


def extract_patch_paths(patch_text: str) -> list[str]:
    paths: list[str] = []
    for line in patch_text.splitlines():
        for prefix in ("*** Update File:", "*** Add File:", "*** Delete File:", "*** Move to:"):
            if line.startswith(prefix):
                val = line[len(prefix):].strip()
                if val:
                    paths.append(val)
    return paths


def normalize_rel_path(raw_path: str, repo_root: Path) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        try:
            rel = p.resolve().relative_to(repo_root.resolve())
            return rel.as_posix()
        except ValueError:
            return p.as_posix()
    clean = raw_path.replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    return clean


def matches_pattern(norm_path: str, pattern: str) -> bool:
    pat = pattern.replace("\\", "/").lstrip("./")
    base = Path(norm_path).name
    if norm_path == pat or base == pat:
        # Avoid matching e.g. src/kgirl/foo.py when pattern has a slash
        if "/" in pat:
            return norm_path == pat
        return True
    if fnmatch.fnmatch(norm_path, pat):
        return True
    if "/" not in pat and fnmatch.fnmatch(base, pat):
        return True
    if pat.endswith("/") and norm_path.startswith(pat):
        return True
    if norm_path.endswith("/" + pat):
        return True
    return False


def main() -> int:
    repo_root = Path.cwd()
    try:
        payload = load_payload()
        repo_root = find_repo_root(payload)
        event = str(payload.get("hook_event_name") or payload.get("event") or "PreToolUse")
        tool_name = str(payload.get("tool_name") or "")
        tool_input = payload.get("tool_input") or {}
        if not isinstance(tool_input, dict):
            tool_input = {}

        if tool_name and tool_name.lower() not in ("edit", "write", "multiedit", "notebookedit", "apply_patch"):
            append_ledger(repo_root, {
                "hook": HOOK_NAME,
                "event": event,
                "tool": tool_name,
                "result": "allow",
                "reason": "Non-edit tool ignored.",
            })
            return 0

        raw_path = str(tool_input.get("file_path") or tool_input.get("path") or "")
        candidate_paths: list[str] = [raw_path] if raw_path else []
        if not candidate_paths and isinstance(tool_input.get("patch"), str):
            candidate_paths = extract_patch_paths(tool_input["patch"])
        if not candidate_paths and isinstance(tool_input.get("command"), str) and "Begin Patch" in tool_input["command"]:
            candidate_paths = extract_patch_paths(tool_input["command"])
        if not candidate_paths:
            append_ledger(repo_root, {
                "hook": HOOK_NAME,
                "event": event,
                "tool": tool_name,
                "result": "allow",
                "reason": "No file_path or apply_patch paths in tool_input.",
            })
            return 0

        has_explicit_cwd = isinstance(payload.get("cwd"), str) and bool(payload["cwd"])
        protected_paths, source = load_protected_paths(repo_root, has_explicit_cwd)

        for cand in candidate_paths:
            norm_path = normalize_rel_path(cand, repo_root)
            for pat in protected_paths:
                if matches_pattern(norm_path, pat):
                    reason = (
                        f"Protected file: {cand}. kgirl sustain requires a signed change record "
                        "before editing this file. See kgirl.sustain.invariants."
                    )
                    sys.stderr.write(reason + "\n")
                    append_ledger(repo_root, {
                        "hook": HOOK_NAME,
                        "event": event,
                        "tool": tool_name or "Edit",
                        "file_path": norm_path,
                        "matched_pattern": pat,
                        "source": source,
                        "result": "deny",
                        "reason": reason,
                    })
                    return 2

        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": event,
            "tool": tool_name or "Edit",
            "file_path": normalize_rel_path(candidate_paths[0], repo_root),
            "source": source,
            "result": "allow",
            "reason": "File not in protected_paths.",
        })
        return 0
    except Exception as exc:  # fail-open per hook contract
        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": "PreToolUse",
            "result": "allow",
            "error": f"{type(exc).__name__}: {exc}",
            "reason": "Hook error; failed open (exit 0).",
        })
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
