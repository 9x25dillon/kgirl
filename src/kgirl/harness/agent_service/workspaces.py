"""Persistent multi-workspace journal, staged patches, and audited workspace operations.

All four CLIs (Claude Code, Antigravity, Codex, Qwen Code) share one SQLite journal at
`$KGIRL_HOME/agent_service/journal.db`. Every direct write/edit/apply records exact before/after
snapshots so `kgirl_undo` works even across daemon restarts or standalone fallback calls.
"""

from __future__ import annotations

import difflib
import json
import os
import secrets
import shlex
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..atlas.secrets import secret_reason
from ..jev.code_env import _SECRET_ENV
from ..mind.workspace import RUN_OUTPUT, Workspace, WorkspaceError, contained_path
from ..util import clip
from .symbols import SymbolError, replace_symbol
from .policy import (
    CommandPolicy,
    diff_only_mode,
    validate_workspace_root,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS changes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    before_text TEXT,
    after_text TEXT NOT NULL,
    caller TEXT NOT NULL DEFAULT 'mcp',
    tool TEXT NOT NULL DEFAULT 'edit',
    created_at REAL NOT NULL,
    undone_at REAL
);
CREATE INDEX IF NOT EXISTS idx_changes_ws ON changes(workspace, id);

CREATE TABLE IF NOT EXISTS staged_patches (
    patch_id TEXT PRIMARY KEY,
    workspace TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    files_json TEXT NOT NULL,
    diff_text TEXT NOT NULL,
    caller TEXT NOT NULL DEFAULT 'mcp',
    tool TEXT NOT NULL DEFAULT 'agent',
    created_at REAL NOT NULL,
    applied_at REAL
);
CREATE INDEX IF NOT EXISTS idx_patches_ws ON staged_patches(workspace, created_at);

CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace TEXT NOT NULL,
    caller TEXT NOT NULL DEFAULT 'mcp',
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    outcome TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_ws ON audit(workspace, id);
"""


def unified_diff_text(rel_path: str, before: str | None, after: str | None) -> str:
    old = (before or "").splitlines(keepends=True)
    new = (after or "").splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            old,
            new,
            f"a/{rel_path}" if before is not None else "/dev/null",
            f"b/{rel_path}" if after is not None else "/dev/null",
            n=3,
        )
    )


def _atomic_write_bytes(full: Path, data: bytes) -> None:
    """Write via sibling temp + os.replace so an interrupted write never leaves a partial file."""
    full.parent.mkdir(parents=True, exist_ok=True)
    tmp = full.with_name(f".{full.name}.kgirl-tmp-{secrets.token_hex(6)}")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, full)
        dir_fd = os.open(full.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


@dataclass(frozen=True)
class ChangeRecord:
    id: int
    workspace: str
    rel_path: str
    before_text: str | None
    after_text: str
    caller: str
    tool: str
    created_at: float
    undone_at: float | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class StagedPatch:
    patch_id: str
    workspace: str
    summary: str
    files: dict[str, tuple[str | None, str]]   # rel_path -> (before_or_None, after)
    diff_text: str
    caller: str
    tool: str
    created_at: float
    applied_at: float | None = None
    session_id: str | None = None


class JournalStore:
    """Thread-safe SQLite store for undo history, staged patches, and workspace audit events."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.path.parent.chmod(0o700)
        except OSError:
            pass
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._conn.executescript(SCHEMA)
            self._conn.commit()
            self._migrate_session_columns()

    def _migrate_session_columns(self) -> None:
        # guild M1 records-first: additive nullable identity columns; NULL = legacy row
        cols = {
            "changes": ("session_id", "ws_fp", "run_id"),
            "staged_patches": ("session_id", "ws_fp", "run_id", "applied_session_id"),
            "audit": ("session_id", "ws_fp", "run_id"),
        }
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            for table, names in cols.items():
                for name in names:
                    try:
                        self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} TEXT")
                    except sqlite3.OperationalError as exc:
                        if "duplicate column" not in str(exc).lower():
                            raise
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def record_change(
        self,
        workspace: str,
        rel_path: str,
        before: str | None,
        after: str,
        *,
        caller: str = "mcp",
        tool: str = "edit",
        session_id: str | None = None,
    ) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO changes(workspace, rel_path, before_text, after_text, caller, tool, created_at, session_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (workspace, rel_path, before, after, caller, tool, now, session_id),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def record_audit(self, workspace: str, caller: str, action: str, target: str, outcome: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit(workspace, caller, action, target, outcome, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (workspace, caller, action, target, outcome, time.time()),
            )
            self._conn.commit()

    def active_changes(self, workspace: str, since_id: int | None = None) -> list[ChangeRecord]:
        with self._lock:
            if since_id is not None:
                rows = self._conn.execute(
                    "SELECT * FROM changes WHERE workspace=? AND undone_at IS NULL AND id>? ORDER BY id ASC",
                    (workspace, int(since_id)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM changes WHERE workspace=? AND undone_at IS NULL ORDER BY id ASC",
                    (workspace,),
                ).fetchall()
        return [self._row_to_change(r) for r in rows]

    def recent_changes(self, workspace: str | None = None, limit: int = 20) -> list[ChangeRecord]:
        with self._lock:
            if workspace:
                rows = self._conn.execute(
                    "SELECT * FROM changes WHERE workspace=? ORDER BY id DESC LIMIT ?",
                    (workspace, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM changes ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [self._row_to_change(r) for r in rows]

    def mark_undone(self, change_id: int) -> None:
        with self._lock:
            self._conn.execute("UPDATE changes SET undone_at=? WHERE id=?", (time.time(), int(change_id)))
            self._conn.commit()

    def stage_patch(
        self,
        workspace: str,
        files: dict[str, tuple[str | None, str]],
        summary: str = "",
        *,
        caller: str = "mcp",
        tool: str = "agent",
        session_id: str | None = None,
    ) -> StagedPatch:
        patch_id = "p_" + secrets.token_hex(6)
        diff_parts = [unified_diff_text(rel, before, after) for rel, (before, after) in sorted(files.items())]
        diff_text = "\n".join(p.rstrip("\n") for p in diff_parts if p)
        payload = {rel: [before, after] for rel, (before, after) in sorted(files.items())}
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO staged_patches(patch_id, workspace, summary, files_json, diff_text, caller, tool, created_at, session_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (patch_id, workspace, summary, json.dumps(payload, ensure_ascii=False), diff_text, caller, tool, now, session_id),
            )
            self._conn.commit()
        return StagedPatch(patch_id, workspace, summary, dict(files), diff_text, caller, tool, now, None, session_id)

    def get_patch(self, patch_id: str) -> StagedPatch | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM staged_patches WHERE patch_id=?",
                (patch_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_patch(row)

    def mark_patch_applied(self, patch_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE staged_patches SET applied_at=? WHERE patch_id=?",
                (time.time(), patch_id),
            )
            self._conn.commit()

    def pending_patches(self, workspace: str | None = None, limit: int = 20) -> list[StagedPatch]:
        with self._lock:
            if workspace:
                rows = self._conn.execute(
                    "SELECT * FROM staged_patches WHERE workspace=? AND applied_at IS NULL "
                    "ORDER BY created_at DESC LIMIT ?",
                    (workspace, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM staged_patches WHERE applied_at IS NULL ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [self._row_to_patch(r) for r in rows]

    def recent_audit(self, workspace: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            if workspace:
                rows = self._conn.execute(
                    "SELECT * FROM audit WHERE workspace=? ORDER BY id DESC LIMIT ?",
                    (workspace, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _row_to_change(r: sqlite3.Row) -> ChangeRecord:
        return ChangeRecord(
            id=int(r["id"]),
            workspace=r["workspace"],
            rel_path=r["rel_path"],
            before_text=r["before_text"],
            after_text=r["after_text"],
            caller=r["caller"],
            tool=r["tool"],
            created_at=float(r["created_at"]),
            undone_at=float(r["undone_at"]) if r["undone_at"] is not None else None,
            session_id=r["session_id"] if "session_id" in r.keys() else None,
        )

    @staticmethod
    def _row_to_patch(r: sqlite3.Row) -> StagedPatch:
        raw = json.loads(r["files_json"])
        files = {k: (v[0], v[1]) for k, v in raw.items()}
        return StagedPatch(
            patch_id=r["patch_id"],
            workspace=r["workspace"],
            summary=r["summary"],
            files=files,
            diff_text=r["diff_text"],
            caller=r["caller"],
            tool=r["tool"],
            created_at=float(r["created_at"]),
            applied_at=float(r["applied_at"]) if r["applied_at"] is not None else None,
            session_id=r["session_id"] if "session_id" in r.keys() else None,
        )


class GuardedWorkspace(Workspace):
    """A `Workspace` bound to `CommandPolicy`, Porter claim checks, and persistent `JournalStore`.

    Used both for direct MCP gateway tools and inside autonomous `Mind` coding sessions so every
    file change and command execution follows the exact same security boundaries and undo journal.
    """

    def __init__(
        self,
        root: str | os.PathLike,
        journal: JournalStore,
        policy: CommandPolicy,
        *,
        auto_edit: bool = True,
        caller: str = "mcp",
        tool_tag: str = "workspace",
        porter_session: str | None = None,
        session_id: str | None = None,
        run_timeout: float = 120.0,
        notify=None,
    ):
        resolved = validate_workspace_root(root, write=auto_edit)
        super().__init__(resolved, confirm=None, auto_edit=auto_edit, run_timeout=run_timeout, notify=notify)
        self.journal_store = journal
        self.policy = policy
        self.caller = caller
        self.tool_tag = tool_tag
        self.porter_session = porter_session
        self.session_id = session_id
        self.change_ids: list[int] = []

    def _apply(self, full: Path, before: str | None, after: str) -> str:
        validate_workspace_root(self.root, write=True)
        rel = self.rel(full)
        why_secret = secret_reason(rel, after)
        if why_secret:
            raise WorkspaceError(f"the content for {rel} looks like it holds a secret ({why_secret}); not written")
        conflict = self.policy.check_porter_write(self.root, rel, caller_session=self.porter_session)
        if conflict:
            self.journal_store.record_audit(str(self.root), self.caller, "edit", rel, f"blocked: {conflict}")
            raise WorkspaceError(conflict)
        out = super()._apply(full, before, after)
        if full.suffix == ".py":
            pycache = full.parent / "__pycache__"
            if pycache.is_dir():
                for pyc in pycache.glob(f"{full.stem}.*.pyc"):
                    try:
                        pyc.unlink()
                    except OSError:
                        pass
        cid = self.journal_store.record_change(
            str(self.root), rel, before, after, caller=self.caller, tool=self.tool_tag,
            session_id=self.session_id,
        )
        self.change_ids.append(cid)
        self.journal_store.record_audit(
            str(self.root), self.caller, "create" if before is None else "edit", rel, f"applied (#{cid})"
        )
        return out

    def run(self, command: str) -> str:
        try:
            argv, extra_env = self.policy.parse_and_check(command, self.root)
        except (PermissionError, ValueError) as exc:
            self.journal_store.record_audit(str(self.root), self.caller, "run", "[blocked]", "refused by policy")
            raise WorkspaceError(str(exc)) from exc
        return self._execute_guarded(argv, extra_env)

    def _execute_guarded(self, argv: list[str], extra_env: dict[str, str]) -> str:
        shown = shlex.join(argv)
        env = {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}
        env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        env.update(extra_env)
        self.notify(f"$ {shown}")
        try:
            proc = subprocess.run(
                argv,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=self.run_timeout,
                env=env,
                stdin=subprocess.DEVNULL,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            self._audit("run", shown, f"timeout after {self.run_timeout:g} s")
            self.journal_store.record_audit(str(self.root), self.caller, "run", shown, "timeout")
            return f"$ {shown}\ntimed out after {self.run_timeout:g} s"
        except OSError as exc:
            self._audit("run", shown, f"could not start: {type(exc).__name__}")
            self.journal_store.record_audit(str(self.root), self.caller, "run", shown, f"error: {type(exc).__name__}")
            return f"$ {shown}\ncould not start: {exc}"
        out = (proc.stdout or "") + (proc.stderr or "")
        if len(out) > RUN_OUTPUT:
            out = f"…(output truncated; showing last {RUN_OUTPUT} characters)\n" + out[-RUN_OUTPUT:]
        self._audit("run", shown, f"exit={proc.returncode}")
        self.journal_store.record_audit(str(self.root), self.caller, "run", shown, f"exit={proc.returncode}")
        return f"$ {shown}\nexit={proc.returncode}\n{out}".rstrip()

    def describe(self) -> str:
        base = super().describe()
        if self.policy.safe_exec:
            return base + " Safe dev/test/lint/build and read-only git commands are enabled for `run`."
        return base


class WorkspaceRegistry:
    """Per-workspace locking, direct operations, persistent undo, and staged-patch apply."""

    def __init__(self, journal: JournalStore, policy: CommandPolicy):
        self.journal = journal
        self.policy = policy
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.RLock] = {}

    def lock_for(self, root: Path) -> threading.RLock:
        key = str(root.resolve())
        with self._locks_guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.RLock()
                self._locks[key] = lock
            return lock

    def workspace(
        self,
        root: str | os.PathLike,
        *,
        write: bool = False,
        caller: str = "mcp",
        tool_tag: str = "workspace",
        porter_session: str | None = None,
        session_id: str | None = None,
        run_timeout: float = 120.0,
        notify=None,
    ) -> GuardedWorkspace:
        return GuardedWorkspace(
            root,
            self.journal,
            self.policy,
            auto_edit=write,
            caller=caller,
            tool_tag=tool_tag,
            porter_session=porter_session,
            session_id=session_id,
            run_timeout=run_timeout,
            notify=notify,
        )

    def patch_file(
        self,
        root: str | os.PathLike,
        path: str,
        search: str,
        replace: str,
        *,
        caller: str = "mcp",
        porter_session: str | None = None,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        stage_only = dry_run or diff_only_mode()
        resolved = validate_workspace_root(root, write=not stage_only)
        with self.lock_for(resolved):
            ws = self.workspace(resolved, write=not stage_only, caller=caller, tool_tag="kgirl_patch",
                                porter_session=porter_session, session_id=session_id)
            full = ws.resolve(path, write=True)
            if not full.is_file():
                raise WorkspaceError(f"{path} does not exist; use kgirl_write to create it")
            if not search or not search.strip():
                raise WorkspaceError("kgirl_patch needs exact text in `search`")
            rel = ws.rel(full)
            raw = full.read_bytes().decode("utf-8")
            crlf = "\r\n" in raw
            text = raw.replace("\r\n", "\n") if crlf else raw
            s_norm, r_norm = search.replace("\r\n", "\n"), replace.replace("\r\n", "\n")
            count = text.count(s_norm)
            if count == 1:
                new = text.replace(s_norm, r_norm, 1)
            elif count == 0:
                from ..jev.code_env import _loose_replace
                new = _loose_replace(text, s_norm, r_norm)
            else:
                new = None
            if new is None:
                raise WorkspaceError(
                    f"the search text occurs {count} times in {rel}; it must match exactly once. "
                    "Read the file with kgirl_read and include enough surrounding lines."
                )
            return self._commit_text(resolved, full, rel, raw, text, new, crlf, caller=caller,
                                     porter_session=porter_session, session_id=session_id,
                                     stage_only=stage_only, tool="kgirl_patch")

    def patch_symbol_file(
        self,
        root: str | os.PathLike,
        path: str,
        symbol: str,
        replacement: str,
        *,
        caller: str = "mcp",
        porter_session: str | None = None,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Replace one definition (`func`, `Class.method`) by name; see `symbols.replace_symbol`."""
        stage_only = dry_run or diff_only_mode()
        resolved = validate_workspace_root(root, write=not stage_only)
        with self.lock_for(resolved):
            ws = self.workspace(resolved, write=not stage_only, caller=caller, tool_tag="kgirl_patch_symbol",
                                porter_session=porter_session, session_id=session_id)
            full = ws.resolve(path, write=True)
            if not full.is_file():
                raise WorkspaceError(f"{path} does not exist; use kgirl_write to create it")
            rel = ws.rel(full)
            raw = full.read_bytes().decode("utf-8")
            crlf = "\r\n" in raw
            text = raw.replace("\r\n", "\n") if crlf else raw
            try:
                new = replace_symbol(text, rel, symbol, replacement.replace("\r\n", "\n"))
            except SymbolError as exc:
                raise WorkspaceError(str(exc)) from None
            return self._commit_text(resolved, full, rel, raw, text, new, crlf, caller=caller,
                                     porter_session=porter_session, session_id=session_id,
                                     stage_only=stage_only, tool="kgirl_patch_symbol")

    def _commit_text(self, resolved: Path, full: Path, rel: str, raw: str, text: str, new: str, crlf: bool, *,
                     caller: str, porter_session: str | None, stage_only: bool, tool: str,
                     session_id: str | None = None) -> dict[str, Any]:
        """Shared tail of the patch tools: secret check, diff, then stage it or (Porter-checked) write + journal."""
        if new == text:
            return {"changed": False, "path": rel, "diff": "", "message": f"{rel}: no change"}
        final = new.replace("\n", "\r\n") if crlf else new
        why_secret = secret_reason(rel, final)
        if why_secret:
            raise WorkspaceError(f"refused: patched {rel} looks like it holds a secret ({why_secret})")
        diff = unified_diff_text(rel, raw, final)
        if stage_only:
            patch = self.journal.stage_patch(
                str(resolved), {rel: (raw, final)}, summary=f"patch {rel}", caller=caller, tool=tool,
                session_id=session_id,
            )
            return {
                "changed": True,
                "applied": False,
                "patch_id": patch.patch_id,
                "path": rel,
                "diff": diff,
            }
        conflict = self.policy.check_porter_write(resolved, rel, caller_session=porter_session)
        if conflict:
            self.journal.record_audit(str(resolved), caller, "patch", rel, f"blocked: {conflict}")
            raise WorkspaceError(conflict)
        full.write_bytes(final.encode("utf-8"))
        cid = self.journal.record_change(str(resolved), rel, raw, final, caller=caller, tool=tool,
                                          session_id=session_id)
        self.journal.record_audit(str(resolved), caller, "patch", rel, f"applied (#{cid})")
        return {
            "changed": True,
            "applied": True,
            "change_id": cid,
            "path": rel,
            "diff": diff,
        }

    def write_file(
        self,
        root: str | os.PathLike,
        path: str,
        content: str,
        *,
        caller: str = "mcp",
        porter_session: str | None = None,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        stage_only = dry_run or diff_only_mode()
        resolved = validate_workspace_root(root, write=not stage_only)
        with self.lock_for(resolved):
            ws = self.workspace(resolved, write=not stage_only, caller=caller, tool_tag="kgirl_write",
                                porter_session=porter_session, session_id=session_id)
            full = ws.resolve(path, write=True)
            if full.exists() and not full.is_file():
                raise WorkspaceError(f"{path} is not a regular file")
            rel = ws.rel(full)
            why_secret = secret_reason(rel, content)
            if why_secret:
                raise WorkspaceError(f"refused: {rel} looks like it holds a secret ({why_secret})")
            before = full.read_bytes().decode("utf-8") if full.exists() else None
            if before == content:
                return {"changed": False, "path": rel, "diff": "", "message": f"{rel}: already identical"}
            diff = unified_diff_text(rel, before, content)
            if stage_only:
                patch = self.journal.stage_patch(
                    str(resolved), {rel: (before, content)}, summary=f"write {rel}", caller=caller,
                    tool="kgirl_write", session_id=session_id
                )
                return {
                    "changed": True,
                    "applied": False,
                    "patch_id": patch.patch_id,
                    "path": rel,
                    "diff": diff,
                }
            conflict = self.policy.check_porter_write(resolved, rel, caller_session=porter_session)
            if conflict:
                self.journal.record_audit(str(resolved), caller, "write", rel, f"blocked: {conflict}")
                raise WorkspaceError(conflict)
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_bytes(content.encode("utf-8"))
            cid = self.journal.record_change(str(resolved), rel, before, content, caller=caller,
                                              tool="kgirl_write", session_id=session_id)
            self.journal.record_audit(
                str(resolved), caller, "create" if before is None else "write", rel, f"applied (#{cid})"
            )
            return {
                "changed": True,
                "applied": True,
                "change_id": cid,
                "path": rel,
                "created": before is None,
                "diff": diff,
            }

    def apply_files(
        self,
        root: str | os.PathLike,
        files: dict[str, tuple[str | None, str]],
        *,
        caller: str = "mcp",
        tool: str = "apply",
        porter_session: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Verify and apply a multi-file edit as one recoverable transaction."""
        resolved = validate_workspace_root(root, write=True)
        with self.lock_for(resolved):
            ws = self.workspace(resolved, write=True, caller=caller, tool_tag=tool,
                                porter_session=porter_session, session_id=session_id)
            conflicts: list[str] = []
            plan: list[tuple[str, Path, str | None, str]] = []
            for rel_raw, (expected_before, after) in sorted(files.items()):
                full = ws.resolve(rel_raw, write=True)
                rel = ws.rel(full)
                why_secret = secret_reason(rel, after)
                if why_secret:
                    raise WorkspaceError(f"refused: {rel} looks like it holds a secret ({why_secret})")
                porter_err = self.policy.check_porter_write(resolved, rel, caller_session=porter_session)
                if porter_err:
                    raise WorkspaceError(porter_err)
                current = full.read_bytes().decode("utf-8") if full.is_file() else None
                if current != expected_before:
                    conflicts.append(rel)
                    continue
                plan.append((rel, full, current, after))
            if conflicts:
                return {
                    "applied": [],
                    "conflicts": conflicts,
                    "change_ids": [],
                    "diff": "",
                }

            applied: list[tuple[str, Path, str | None, int | None]] = []
            diffs: list[str] = []
            try:
                for rel, full, before, after in plan:
                    if before == after:
                        continue
                    _atomic_write_bytes(full, after.encode("utf-8"))
                    applied.append((rel, full, before, None))
                    cid = self.journal.record_change(
                        str(resolved), rel, before, after, caller=caller, tool=tool,
                        session_id=session_id,
                    )
                    applied[-1] = (rel, full, before, cid)
                    self.journal.record_audit(
                        str(resolved), caller, "create" if before is None else "edit",
                        rel, f"applied (#{cid})",
                    )
                    diffs.append(unified_diff_text(rel, before, after))
            except Exception as exc:
                rollback_errors: list[str] = []
                for rel, full, before, cid in reversed(applied):
                    try:
                        if before is None:
                            full.unlink(missing_ok=True)
                        else:
                            _atomic_write_bytes(full, before.encode("utf-8"))
                        if cid is not None:
                            self.journal.mark_undone(cid)
                        self.journal.record_audit(
                            str(resolved), caller, "rollback", rel,
                            f"rolled back after {type(exc).__name__}",
                        )
                    except Exception as rollback_exc:
                        detail = f"{rel}: {type(rollback_exc).__name__}: {rollback_exc}"
                        rollback_errors.append(detail)
                        try:
                            self.journal.record_audit(
                                str(resolved), caller, "rollback", rel, f"FAILED: {detail}",
                            )
                        except Exception:
                            pass
                try:
                    outcome = f"rolled back after {type(exc).__name__}"
                    if rollback_errors:
                        outcome += f"; errors: {'; '.join(rollback_errors)}"
                    self.journal.record_audit(
                        str(resolved), caller, "apply",
                        ",".join(rel for rel, _, _, _ in applied), outcome,
                    )
                except Exception as audit_exc:
                    rollback_errors.append(
                        f"transaction audit: {type(audit_exc).__name__}: {audit_exc}"
                    )
                if rollback_errors:
                    exc.add_note("apply rollback encountered errors: " + "; ".join(rollback_errors))
                raise

            return {
                "applied": [rel for rel, _, _, _ in applied],
                "conflicts": [],
                "change_ids": [cid for _, _, _, cid in applied if cid is not None],
                "diff": "\n".join(d.rstrip("\n") for d in diffs if d),
            }

    def apply_patch(self, patch_id: str, *, caller: str = "mcp", porter_session: str | None = None,
                    session_id: str | None = None, allow_cross_session: bool = False) -> dict[str, Any]:
        patch = self.journal.get_patch(patch_id)
        if patch is None:
            raise KeyError(f"unknown patch_id {patch_id!r}")
        if patch.applied_at is not None:
            raise ValueError(f"patch {patch_id} was already applied")
        if patch.session_id and patch.session_id != session_id and not allow_cross_session:
            self.journal.record_audit(patch.workspace, caller, "apply", patch_id,
                                      "refused: cross-session patch; allow_cross_session required")
            raise PermissionError("cross-session apply requires allow_cross_session=True")
        res = self.apply_files(
            patch.workspace,
            patch.files,
            caller=caller,
            tool=f"apply:{patch.tool}",
            porter_session=porter_session,
            session_id=session_id,
        )
        if res["applied"] and not res["conflicts"]:
            self.journal.mark_patch_applied(patch_id)
        res["patch_id"] = patch_id
        res["workspace"] = patch.workspace
        return res

    def diff_workspace(self, root: str | os.PathLike, since_id: int | None = None) -> str:
        resolved = validate_workspace_root(root, write=False)
        changes = self.journal.active_changes(str(resolved), since_id=since_id)
        if not changes:
            return f"kgirl has no active journaled changes in {resolved}"
        first_before: dict[str, str | None] = {}
        for ch in changes:
            first_before.setdefault(ch.rel_path, ch.before_text)
        parts: list[str] = []
        for rel, before in first_before.items():
            full = contained_path(resolved, rel)
            current = full.read_bytes().decode("utf-8", errors="replace") if full.is_file() else None
            if current != before:
                parts.append(unified_diff_text(rel, before, current))
        body = "\n".join(p.rstrip("\n") for p in parts if p)
        if not body:
            return f"all journaled changes in {resolved} match their original state"
        ids = ", ".join(f"#{c.id}" for c in changes[-10:])
        return f"workspace: {resolved}\nactive changes: {len(changes)} (latest: {ids})\n\n{clip(body, 24000)}"

    def undo_workspace(self, root: str | os.PathLike, steps: int = 1, *, caller: str = "mcp",
                       porter_session: str | None = None, session_id: str | None = None,
                       allow_cross_session: bool = False) -> str:
        resolved = validate_workspace_root(root, write=True)
        n = max(1, min(50, int(steps)))
        with self.lock_for(resolved):
            changes = self.journal.active_changes(str(resolved))
            if not changes:
                return f"nothing to undo in {resolved}"
            undone: list[str] = []
            for ch in reversed(changes[-n:]):
                if ch.session_id and ch.session_id != session_id and not allow_cross_session:
                    self.journal.record_audit(str(resolved), caller, "undo", ch.rel_path,
                                              "refused: cross-session edit; allow_cross_session required")
                    undone.append(f"STOPPED at #{ch.id} {ch.rel_path}: cross-session edit")
                    break
                conflict = self.policy.check_porter_write(resolved, ch.rel_path, caller_session=porter_session)
                if conflict:
                    self.journal.record_audit(str(resolved), caller, "undo", ch.rel_path, f"refused (#{ch.id}): {conflict}")
                    undone.append(f"STOPPED at #{ch.id} {ch.rel_path}: {conflict}")
                    break
                try:
                    full = contained_path(resolved, ch.rel_path, write=True)
                except WorkspaceError as exc:
                    self.journal.record_audit(str(resolved), caller, "undo", ch.rel_path, f"refused (#{ch.id}): {exc}")
                    undone.append(f"STOPPED at #{ch.id} {ch.rel_path}: {exc}")
                    break
                current = full.read_bytes().decode("utf-8") if full.is_file() else None
                if current != ch.after_text:
                    self.journal.record_audit(str(resolved), caller, "undo", ch.rel_path, f"refused (#{ch.id}): changed")
                    undone.append(f"STOPPED at #{ch.id} {ch.rel_path}: file was modified externally since kgirl edited it")
                    break
                if ch.before_text is None:
                    if full.is_file():
                        full.unlink()
                else:
                    full.parent.mkdir(parents=True, exist_ok=True)
                    full.write_bytes(ch.before_text.encode("utf-8"))
                self.journal.mark_undone(ch.id)
                self.journal.record_audit(str(resolved), caller, "undo", ch.rel_path, f"reverted (#{ch.id})")
                undone.append(f"undid #{ch.id} ({ch.tool}) {ch.rel_path}")
            return "\n".join(undone)
