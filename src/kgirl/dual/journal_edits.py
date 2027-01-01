"""Accepted code edits from kgirl's undo journal as SFT rows: the edits Claude Code, Codex, Antigravity and Qwen
made through kgirl and nobody undid.

Each change becomes one row per diff hunk: the file path and the lines before, then the lines after. Undone changes,
new files, non-code files, oversized hunks, anything the Atlas secret detector flags, and workspaces matching an
exclude pattern (by default The Tithe and anything under a `private` folder, which must stay out of shared stores)
are left out. The journal is opened read-only; the rows stay on this machine.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterator

from kgirl.harness.atlas.secrets import secret_reason

CODE_SUFFIXES = (".py", ".ts", ".tsx", ".js", ".mjs", ".gd", ".rs", ".go", ".jl", ".cpp", ".h", ".cs", ".sh", ".css")
DEFAULT_EXCLUDE = ("tithe", "/private/")
SYSTEM = "You are a precise coding agent. Rewrite the given lines of the file as the change requires."


def _hunks(before: str, after: str, context: int, max_lines: int) -> Iterator[tuple[str, str]]:
    a, b = before.splitlines(), after.splitlines()
    for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(context):
        i1, i2 = group[0][1], group[-1][2]
        j1, j2 = group[0][3], group[-1][4]
        old, new = a[i1:i2], b[j1:j2]
        if 0 < len(old) <= max_lines and len(new) <= max_lines and old != new:
            yield "\n".join(old), "\n".join(new)


def rows(journal: str | Path, *, exclude: tuple[str, ...] = DEFAULT_EXCLUDE, context: int = 3, max_lines: int = 40,
         max_chars: int = 3000) -> Iterator[dict[str, Any]]:
    con = sqlite3.connect(f"file:{Path(journal)}?mode=ro", uri=True)
    try:
        cur = con.execute("SELECT id, workspace, rel_path, before_text, after_text, caller FROM changes "
                          "WHERE undone_at IS NULL AND before_text IS NOT NULL ORDER BY id")
        seen: set[str] = set()
        for cid, ws, path, before, after, caller in cur:
            low = f"{ws}/{path}".lower()
            if any(p in low for p in exclude) or not path.endswith(CODE_SUFFIXES):
                continue
            if secret_reason(path, before) or secret_reason(path, after):
                continue
            for old, new in _hunks(before, after, context, max_lines):
                if len(old) + len(new) > max_chars:
                    continue
                key = hashlib.sha256(f"{path}\0{old}\0{new}".encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                yield {"system": SYSTEM, "prompt": f"FILE: {path}\nBEFORE:\n{old}\nAFTER:", "completion": new,
                       "source": "journal", "change": cid, "caller": caller.split("-")[0]}
    finally:
        con.close()


def write(journal: str | Path, out: str | Path, **kw: Any) -> dict[str, Any]:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    callers: dict[str, int] = {}
    changes: set[int] = set()
    with path.open("w", encoding="utf-8") as fh:
        for r in rows(journal, **kw):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
            changes.add(r["change"])
            callers[r["caller"]] = callers.get(r["caller"], 0) + 1
    return {"path": str(path), "rows": n, "changes": len(changes), "by_caller": callers}
