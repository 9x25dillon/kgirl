#!/usr/bin/env python3
"""risk-gate-and-evidence-tag — PostToolUse(Edit|Write) + OnStop/Stop hook.

a) PostToolUse (Edit|Write):
   Computes diff between pre-edit and post-edit content (via payload fields or
   `git diff HEAD -- <file>` / `git show HEAD:<file>`) and runs the zero-LLM risk gate:
     - deleted_guard   (removed `if ...: raise/return` guard)
     - emptied_function (AST function body < 2 statements in post-edit Python)
     - test_file_edit  (path under tests/ or test_*.py)
     - test_count_drop (fewer `def test_` after edit)
     - broad_except    (added `except Exception` or bare `except:`)
     - large_deletion  (> 50 lines removed)
   Prints:
     RISK FLAGS [L0]: <flags or 'none'>. Evidence level: L0 (measured in-repo).

b) OnStop / Stop:
   Reads `<repo>/sustain/invariants.yaml` (fallback: `<repo>/.codex/invariants.yaml`).
   If any changed file matches a protected symbol/pattern without a signed override
   record in `.kgirl/sustain/change-record.jsonl`, exits 2 with:
     PROTECTED SYMBOL TOUCHED: <invariant id>. Record a signed override in .kgirl/sustain/change-record.jsonl or revert before stopping.

c) Appends every decision to `.kgirl/hook-ledger.jsonl` with `evidence_level: "L0"`.
Python 3 stdlib only. Deterministic.
"""

from __future__ import annotations

import ast
import difflib
import fnmatch
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HOOK_NAME = "risk_gate_and_evidence_tag"
EVIDENCE_LEVEL = "L0"

GUARD_REMOVED_RE = re.compile(r"^\s*if\b.*:\s*(?:raise|return)\b")
BROAD_EXCEPT_RE = re.compile(r"^\s*except(?:\s+Exception\b|\s*:)")
TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+test_[A-Za-z0-9_]*\s*\(", re.MULTILINE)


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
            "evidence_level": EVIDENCE_LEVEL,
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


def run_git(repo_root: Path, *args: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def normalize_rel_path(raw_path: str, repo_root: Path) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()
    clean = raw_path.replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    return clean


def infer_event(payload: dict) -> str:
    explicit = payload.get("hook_event_name") or payload.get("event")
    if isinstance(explicit, str) and explicit:
        return explicit
    if "tool_name" in payload or "tool_input" in payload:
        return "PostToolUse"
    return "OnStop"


def get_before_after_content(repo_root: Path, rel_path: str, tool_input: dict) -> tuple[str, str]:
    before = tool_input.get("old_string")
    after = tool_input.get("new_string")
    if isinstance(before, str) and isinstance(after, str):
        return before, after

    abs_path = repo_root / rel_path
    post_text = ""
    if isinstance(tool_input.get("content"), str):
        post_text = tool_input["content"]
    elif abs_path.is_file():
        post_text = abs_path.read_text(encoding="utf-8", errors="replace")

    pre_text = run_git(repo_root, "show", f"HEAD:{rel_path}")
    return pre_text, post_text


def has_emptied_function(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            # Ignore leading docstring when counting meaningful statements
            effective = body[1:] if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(getattr(body[0], "value", None), ast.Constant)
                and isinstance(body[0].value.value, str)
            ) else body
            if len(effective) < 2:
                return True
    return False


def analyze_edit_risks(repo_root: Path, rel_path: str, before: str, after: str) -> list[str]:
    flags: list[str] = []
    norm = rel_path.replace("\\", "/")

    if norm.startswith("tests/") or "/tests/" in norm or Path(norm).name.startswith("test_"):
        flags.append("test_file_edit")

    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=f"a/{norm}",
            tofile=f"b/{norm}",
            n=0,
        )
    )
    removed = [ln[1:] for ln in diff_lines if ln.startswith("-") and not ln.startswith("---")]
    added = [ln[1:] for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++")]

    # Guard removed (either single-line `if ...: raise/return` or `if ...:` followed by `raise`/`return`)
    removed_guard = False
    for idx, line in enumerate(removed):
        if GUARD_REMOVED_RE.match(line):
            removed_guard = True
            break
        if re.match(r"^\s*if\b.*:\s*$", line) and idx + 1 < len(removed):
            if re.match(r"^\s*(?:raise|return)\b", removed[idx + 1]):
                removed_guard = True
                break
    if removed_guard:
        flags.append("deleted_guard")

    if len(removed) > 50:
        flags.append("large_deletion")

    if any(BROAD_EXCEPT_RE.match(ln) for ln in added):
        flags.append("broad_except")

    before_tests = len(TEST_DEF_RE.findall(before))
    after_tests = len(TEST_DEF_RE.findall(after))
    if before_tests > after_tests:
        flags.append("test_count_drop")

    if norm.endswith(".py") and has_emptied_function(after):
        flags.append("emptied_function")

    return flags


def parse_invariants(yaml_path: Path) -> list[dict[str, str]]:
    """Minimal deterministic YAML parser for invariant entries."""
    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    invariants: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    in_protected_paths = False

    for raw_line in text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw_line).rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        stripped = line.strip()

        if re.match(r"^protected_paths\s*:", stripped):
            in_protected_paths = True
            current = None
            continue
        if in_protected_paths:
            if stripped.startswith("-"):
                pat = stripped[1:].strip().strip("'\"")
                if pat:
                    invariants.append({"id": f"protected_path:{pat}", "pattern": pat, "symbol": ""})
                continue
            in_protected_paths = False

        if re.match(r"^-\s*id\s*:", stripped):
            if current:
                invariants.append(current)
            inv_id = stripped.split(":", 1)[1].strip().strip("'\"")
            current = {"id": inv_id, "pattern": "", "symbol": ""}
            continue

        if current is not None and ":" in stripped:
            key, val = stripped.split(":", 1)
            k = key.strip()
            v = val.strip().strip("'\"")
            if k in ("id", "pattern", "path", "file", "symbol"):
                if k in ("path", "file") and not current.get("pattern"):
                    current["pattern"] = v
                else:
                    current[k] = v

    if current:
        invariants.append(current)
    return invariants


def load_signed_overrides(repo_root: Path) -> set[str]:
    record_file = repo_root / ".kgirl" / "sustain" / "change-record.jsonl"
    if not record_file.is_file():
        return set()
    overrides: set[str] = set()
    for line in record_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("signed") is True:
            for key in ("invariant_id", "id", "symbol", "pattern"):
                val = obj.get(key)
                if isinstance(val, str) and val:
                    overrides.add(val)
    return overrides


def changed_files(repo_root: Path, payload: dict) -> list[str]:
    files: set[str] = set()
    for arg in (("diff", "--name-only", "HEAD"), ("diff", "--name-only", "--cached"), ("ls-files", "--others", "--exclude-standard")):
        out = run_git(repo_root, *arg)
        for ln in out.splitlines():
            ln = ln.strip()
            if ln:
                files.add(ln.replace("\\", "/"))
    extra = payload.get("changed_files")
    if isinstance(extra, list):
        for item in extra:
            if isinstance(item, str) and item:
                files.add(normalize_rel_path(item, repo_root))
    return sorted(files)


def handle_post_tool(repo_root: Path, event: str, payload: dict) -> int:
    tool_name = str(payload.get("tool_name") or "Edit")
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        tool_input = {}

    if tool_name.lower() not in ("edit", "write", "multiedit", "notebookedit", "apply_patch"):
        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": event,
            "seed": "",
            "result": "allow",
            "reason": f"Ignored non-edit tool: {tool_name}",
        })
        return 0

    raw_path = str(tool_input.get("file_path") or tool_input.get("path") or "")
    if not raw_path and isinstance(tool_input.get("patch"), str):
        for ln in tool_input["patch"].splitlines():
            for pref in ("*** Update File:", "*** Add File:"):
                if ln.startswith(pref):
                    raw_path = ln[len(pref):].strip()
                    break
            if raw_path:
                break
    rel_path = normalize_rel_path(raw_path, repo_root) if raw_path else ""
    before, after = get_before_after_content(repo_root, rel_path, tool_input) if rel_path else ("", "")
    flags = analyze_edit_risks(repo_root, rel_path, before, after) if rel_path else []
    flag_text = ", ".join(flags) if flags else "none"
    msg = f"RISK FLAGS [L0]: {flag_text}. Evidence level: L0 (measured in-repo)."
    sys.stdout.write(msg + "\n")
    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "file_path": rel_path,
        "flags": flags,
        "seed": "",
        "result": "allow",
        "reason": msg,
    })
    return 0


def handle_on_stop(repo_root: Path, event: str, payload: dict) -> int:
    inv_path = repo_root / "sustain" / "invariants.yaml"
    if not inv_path.is_file():
        inv_path = repo_root / ".codex" / "invariants.yaml"
    if not inv_path.is_file():
        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": event,
            "seed": "",
            "result": "allow",
            "reason": "No invariants.yaml found; stop allowed.",
        })
        return 0

    invariants = parse_invariants(inv_path)
    overrides = load_signed_overrides(repo_root)
    files = changed_files(repo_root, payload)

    for rel in files:
        content = ""
        abs_p = repo_root / rel
        if abs_p.is_file():
            content = abs_p.read_text(encoding="utf-8", errors="replace")
        diff_text = run_git(repo_root, "diff", "HEAD", "--", rel)

        for inv in invariants:
            inv_id = inv.get("id") or "unnamed_invariant"
            pat = inv.get("pattern") or ""
            sym = inv.get("symbol") or ""
            if inv_id in overrides or (sym and sym in overrides) or (pat and pat in overrides):
                continue

            pat_hit = bool(pat) and (
                fnmatch.fnmatch(rel, pat)
                or fnmatch.fnmatch(Path(rel).name, pat)
                or rel == pat
            )
            sym_hit = bool(sym) and (sym in diff_text or (not diff_text and sym in content))

            if pat_hit or sym_hit:
                reason = (
                    f"PROTECTED SYMBOL TOUCHED: {inv_id}. Record a signed override in "
                    ".kgirl/sustain/change-record.jsonl or revert before stopping."
                )
                sys.stderr.write(reason + "\n")
                append_ledger(repo_root, {
                    "hook": HOOK_NAME,
                    "event": event,
                    "file_path": rel,
                    "invariant_id": inv_id,
                    "seed": "",
                    "result": "deny",
                    "reason": reason,
                })
                return 2

    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "checked_files": len(files),
        "seed": "",
        "result": "allow",
        "reason": "No un-overridden protected symbol/invariant touched.",
    })
    return 0


def main() -> int:
    repo_root = Path.cwd()
    try:
        payload = load_payload()
        repo_root = find_repo_root(payload)
        event = infer_event(payload)
        if event in ("OnStop", "Stop"):
            return handle_on_stop(repo_root, event, payload)
        return handle_post_tool(repo_root, event, payload)
    except Exception as exc:  # fail-open per hook contract
        append_ledger(repo_root, {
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
