"""Enshittification: select text anywhere, save it as a file in a consistent local folder.

Format is auto-detected from the content (json / patch / python / markdown / txt) and the
user may override. Every capture appends to index.jsonl for later retrieval.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import time
from pathlib import Path

FORMATS = ("auto", "python", "json", "markdown", "patch", "txt")
EXT = {"python": "py", "json": "json", "markdown": "md", "patch": "patch", "txt": "txt"}


def detect_format(text: str) -> str:
    s = text.strip()
    if not s:
        return "txt"
    try:
        json.loads(s)
        return "json"
    except (ValueError, TypeError):
        pass
    if re.search(r"^(diff --git |--- .+\n\+\+\+ |@@ )", s, re.M):
        return "patch"
    try:
        tree = ast.parse(s)
    except SyntaxError:
        tree = None
    if tree is not None and any(not isinstance(n, ast.Expr) for n in tree.body):
        return "python"
    if re.search(r"^(#{1,6} |```|- \[[ x]\] |\*\*|> )", s, re.M):
        return "markdown"
    return "txt"


def _slug(text: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", text)[:4]
    return "-".join(w.lower() for w in words) or "capture"


def save_capture(text: str, source: str, fmt: str, root: Path) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if fmt == "auto":
        fmt = detect_format(text)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = root / f"{stamp}-{_slug(text)}.{EXT[fmt]}"
    n = 1
    while path.exists():
        path = root / f"{stamp}-{_slug(text)}-{n}.{EXT[fmt]}"
        n += 1
    path.write_text(text, encoding="utf-8")
    entry = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": source,
        "format": fmt,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "preview": text.strip().replace("\n", " ")[:120],
        "file": path.name,
    }
    with (root / "index.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return path


def read_index(root: Path, limit: int = 50) -> list[dict]:
    idx = Path(root) / "index.jsonl"
    if not idx.is_file():
        return []
    rows = []
    for line in idx.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows[-limit:]
