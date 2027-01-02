"""Live-worktree symbol overlay: Atlas answers as of the files on disk now, not as of the last `kgirl index`.

`atlas.db` holds a repo as it was when it was indexed (its `head` and per-file digests), while real edits happen in
dirty worktrees (`~/work/kgirl-*`). The overlay finds what changed since then and re-parses only those files:

    ov = LiveOverlay(atlas, "kgirl", "~/work/kgirl-agent")
    ov.refresh()                      # cheap: git diff against the indexed head + untracked files, mtime/size cache
    ov.lookup("CodingService.code")   # live definitions: changed files from disk, the rest from the index

Candidates come from `git diff --name-only <indexed head>` plus untracked files; outside git (or when the indexed
head is unknown) every file is walked once and later refreshes reuse the mtime/size cache. A file counts as changed
when its digest differs from the indexed one (the same `sha1(PARSER_VERSION + text)` the index stores), and it is
parsed with the same extractor the index uses, so live and indexed answers have the same shape.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from ...access_rules import restricted_path
from ..util import sha1
from .secrets import secret_reason
from .parse import PARSER_VERSION, Symbol, detect_language, extract


@dataclass(frozen=True)
class LiveSymbol:
    path: str
    qualname: str
    name: str
    kind: str
    line: int
    end_line: int
    signature: str
    live: bool          # True: read from the file on disk now; False: from the index (file unchanged)


class LiveOverlay:
    def __init__(self, atlas, repo: str | None, root):
        self.atlas = atlas
        self.repo = repo
        self.root = Path(root).expanduser().resolve()
        self.changed: dict[str, list[Symbol]] = {}     # rel -> live symbols of changed or new files
        self.deleted: set[str] = set()                 # indexed files that are gone
        self._cache: dict[str, tuple[int, int, str, list[Symbol] | None]] = {}   # rel -> (mtime_ns, size, digest, syms)
        self._idx_key: tuple | None = None
        self._idx: dict[str, str] = {}
        self._head = ""

    # ------------------------------------------------------------------ index state
    def _indexed(self) -> dict[str, str]:
        if not self.repo:
            return {}
        row = self.atlas.db.execute("SELECT id, head, indexed_at FROM repos WHERE name=?", (self.repo,)).fetchone()
        if row is None:
            return {}
        key = (row["id"], row["indexed_at"])
        if key != self._idx_key:                       # re-read only after a re-index
            self._idx = {r["path"]: r["sha"] for r in
                         self.atlas.db.execute("SELECT path, sha FROM files WHERE repo_id=?", (row["id"],))}
            self._head, self._idx_key = row["head"] or "", key
            self._cache.clear()
        return self._idx

    def _git(self, *args: str) -> list[str] | None:
        try:
            # repo-local git config is attacker-controllable in copied/unpacked trees: never run its hooks
            out = subprocess.run(
                ["git", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
                 "-C", str(self.root), *args],
                capture_output=True, timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if out.returncode != 0:
            return None
        return [p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]

    def _candidates(self, idx: dict[str, str]) -> set[str]:
        diff = self._git("diff", "--name-only", "-z", self._head) if self._head else None
        others = self._git("ls-files", "--others", "--exclude-standard", "-z") if diff is not None else None
        from .store import SKIP_DIRS, skip_top_level
        if diff is None or others is None:              # not git, or the indexed head is unknown: walk everything
            found = set(idx)
            for p in self.root.rglob("*"):
                rel = p.relative_to(self.root)
                if p.is_file() and not any(part in SKIP_DIRS or part.startswith(".") for part in rel.parts[:-1]):
                    found.add(rel.as_posix())
        else:
            found = set(diff) | set(others)
        return {p for p in found if "/" not in p or not skip_top_level(p.split("/", 1)[0])}

    # ------------------------------------------------------------------ public API
    def refresh(self) -> dict:
        """Recompute which files differ from the index; parse only new or modified ones."""
        idx = self._indexed()
        cands = self._candidates(idx) | set(self.changed) | self.deleted
        changed: dict[str, list[Symbol]] = {}
        deleted: set[str] = set()
        parsed = 0
        for rel in cands:
            full = self.root / rel
            if restricted_path(full) or secret_reason(rel, "") or secret_reason(str(full.resolve()), ""):
                continue
            try:
                st = full.stat()
            except OSError:
                if rel in idx:
                    deleted.add(rel)
                continue
            if not full.is_file():
                continue
            hit = self._cache.get(rel)
            if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
                digest, syms = hit[2], hit[3]
            else:
                try:
                    raw = full.read_bytes()
                except OSError:
                    continue
                if b"\x00" in raw[:4096]:
                    self._cache[rel] = (st.st_mtime_ns, st.st_size, "", None)
                    continue
                text = raw.decode("utf-8", errors="replace")
                lang = detect_language(rel, text[:200])
                digest = sha1(PARSER_VERSION + "\x00" + text) if lang else ""
                syms = extract(rel, text, lang).symbols if lang and digest != idx.get(rel) else None
                self._cache[rel] = (st.st_mtime_ns, st.st_size, digest, syms)
                parsed += 1
            if not digest or digest == idx.get(rel):
                continue
            changed[rel] = list(syms or [])
        self.changed, self.deleted = changed, deleted
        return {"changed": len(changed), "deleted": len(deleted), "parsed": parsed, "candidates": len(cands)}

    def _indexed_rows(self, bare: str, path: str | None, limit: int | None) -> list:
        """Index rows for a name in this repo. Unlike `Atlas.find_symbol` (LIMIT 50) this is uncapped by default,
        so a common name like `run` is never silently cut to 50 of its definitions."""
        sql = ("SELECT s.*, f.path FROM symbols s JOIN files f ON f.id=s.file_id JOIN repos r ON r.id=f.repo_id "
               "WHERE r.name=? AND (s.qualname=? OR s.name=?)")
        args: list = [self.repo, bare, bare]
        if path:
            sql += " AND (f.path=? OR f.path LIKE ?)"
            args += [path, "%/" + path]
        sql += " ORDER BY length(f.path), f.path, s.line"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self.atlas.db.execute(sql, args).fetchall()

    def lookup(self, name: str, limit: int | None = None) -> list[LiveSymbol]:
        """Definitions of `name` (a name, a qualname, or `path::qualname`) as the worktree has them now."""
        path = None
        bare = name
        if "::" in name:
            path, bare = name.split("::", 1)
        out: list[LiveSymbol] = []
        if self.repo:
            for r in self._indexed_rows(bare, path, None):
                if r["path"] in self.changed or r["path"] in self.deleted:
                    continue
                out.append(LiveSymbol(r["path"], r["qualname"], r["name"], r["kind"], r["line"], r["end_line"],
                                      r["signature"] or "", False))
        for rel, syms in self.changed.items():
            if path and not (rel == path or rel.endswith("/" + path)):
                continue
            for s in syms:
                if bare in (s.name, s.qualname):
                    out.append(LiveSymbol(rel, s.qualname, s.name, s.kind, s.line, s.end_line, s.signature, True))
        return out[:limit] if limit else out
