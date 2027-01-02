"""Durable SQLite job & result ledger shared by the web console and TUI (UI v2 Phases A, B, E).

Design invariants:
- Never applies clip() to canonical job results or primary text.
- Writes complete JSON-safe, secret-shielded results atomically before `job_end` is emitted.
- Recovers terminal jobs across restarts and marks abandoned `running` jobs as `interrupted`.
- Preserves 100% backward compatibility with existing result keys (`text`, `markdown`, `render`,
  `explain`, `code`, `files`, `tools`, `audit`, `citations`, `result`).
- Zero network imports and stdlib-only so offline and privacy checks always hold.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
CONTRACT_VERSION = "kgirl.contract/v1"

# Secret patterns shielded before persisting or crossing the HTTP/TUI boundary.
_URL_USERINFO_RE = re.compile(
    r"(https?|postgres(?:ql)?|mysql|redis|amqp|ftp|ssh)://([^/@\s:]+:[^/@\s]+)@", re.I
)
_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{24,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)

# Phase A machine-readable inventory of result shapes for every job kind.
JOB_RESULT_SHAPES: dict[str, dict[str, Any]] = {
    "chat": {
        "primary_keys": ["text"],
        "extra_keys": [
            "conv_id",
            "recalled",
            "tools",
            "stored",
            "verdict",
            "rules_hits",
            "rules_left",
            "rules_revised",
            "budget",
            "related",
            "audit",
        ],
        "heavy": True,
        "notes": "Conversation turn reply; also saved to conversations.db.",
    },
    "ask": {
        "primary_keys": ["text"],
        "extra_keys": ["intent", "backend", "citations", "context_tokens"],
        "heavy": True,
        "notes": "One-shot grounded answer outside conversations.",
    },
    "task": {
        "primary_keys": ["text", "files[].diff"],
        "extra_keys": ["root", "winner", "trajectories", "files"],
        "heavy": True,
        "notes": "Sandboxed Jev specialist swarm; verified diff requires explicit apply.",
    },
    "build": {
        "primary_keys": ["code", "explain", "tests", "notes"],
        "extra_keys": ["confidence", "group_size", "passed", "credible", "summary"],
        "heavy": True,
        "notes": "Spec-to-code builder on Forge; optional accept as exemplar.",
    },
    "builder": {
        "primary_keys": ["code", "explain", "tests", "agreed"],
        "extra_keys": [
            "chosen",
            "confidence",
            "candidates",
            "disputed",
            "suites",
            "exemplars",
            "notes",
            "summary",
        ],
        "heavy": True,
        "notes": "Read-only candidate matrix inspection.",
    },
    "write": {
        "primary_keys": ["markdown"],
        "extra_keys": ["draft"],
        "heavy": True,
        "notes": "Long-form writer; draft footer split into draft id.",
    },
    "matrix": {
        "primary_keys": ["hits"],
        "extra_keys": ["query", "count", "shortlist", "hits"],
        "heavy": False,
        "notes": "CPU embedding + KGVM coarse/fine vector search.",
    },
    "helix": {
        "primary_keys": ["result.answer", "render"],
        "extra_keys": ["result", "render"],
        "heavy": True,
        "notes": "Budgeted HELIX-9 experts -> CRITIC -> SYNTHESIST run.",
    },
    "holo-build": {
        "primary_keys": ["summary", "render"],
        "extra_keys": ["entities", "overlaps", "storage", "built"],
        "heavy": False,
        "notes": "Offline Holo store derivation from chunk index.",
    },
    "holo-query": {
        "primary_keys": ["hits", "entities"],
        "extra_keys": ["ms", "matrix", "prior", "entities", "hits"],
        "heavy": False,
        "notes": "CPU embedding + KGVM provenance query.",
    },
    "evolve": {
        "primary_keys": ["render"],
        "extra_keys": ["render"],
        "heavy": True,
        "notes": "Memory reflection, curation, profiling, and skill forging.",
    },
    "mcp": {
        "primary_keys": ["content[].text"],
        "extra_keys": ["content", "isError"],
        "heavy": True,
        "notes": "Slow MCP tool invocation via JSON-RPC.",
    },
    "index": {
        "primary_keys": ["stats", "failures"],
        "extra_keys": ["stats", "failures"],
        "heavy": False,
        "notes": "Atlas repo clone/parse/store update (CPU/disk only).",
    },
    "subsystem": {
        "primary_keys": ["render", "text", "output"],
        "extra_keys": [
            "subsystem",
            "action",
            "ok",
            "data",
            "warnings",
            "artifacts",
            "render",
        ],
        "heavy": False,
        "notes": "Bounded, training-safe scientific/model/tool subsystem action.",
    },
}

# Phase A & E clipping classification audit.
CLIPPING_AUDIT: list[dict[str, str]] = [
    {
        "location": "console/store.py (JobLedger)",
        "tier": "canonical-storage",
        "policy": "never clipped; complete UTF-8 text and JSON payload stored atomically",
    },
    {
        "location": "console/server.py GET /api/jobs/<id> & /output",
        "tier": "transport",
        "policy": "never clipped; full canonical text and structured payload delivered",
    },
    {
        "location": "console/static/app.js drawer & left-rail pills",
        "tier": "summary",
        "policy": "labels/last-event sliced for compact row display; clicking opens unclipped Job Detail modal",
    },
    {
        "location": "console/static/app.js feedEvent()",
        "tier": "presentation",
        "policy": "bounded 300-row activity stream; canonical outputs live in Job Detail and Transcript",
    },
    {
        "location": "console/static/style.css .render / .diff-file pre",
        "tier": "presentation",
        "policy": "scrollable preview panels with explicit Expand / Full Output / Raw / Download controls",
    },
    {
        "location": "ui/app.py LIVE_LINES (10 lines)",
        "tier": "presentation",
        "policy": "streaming preview strip only; full unclipped answer written to RichLog and JobLedger on completion",
    },
    {
        "location": "agent_service/engine.py DIFF_CLIP_CHARS",
        "tier": "summary",
        "policy": "agent tool turn summary; full workspace diff remains available via /diff and /api/workspace",
    },
]


def shield_text(text: str) -> str:
    """Redact credentials in URLs and common API token formats without clipping text."""
    if not text:
        return text
    out = _URL_USERINFO_RE.sub(r"\1://<redacted>@", text)
    for pat in _TOKEN_PATTERNS:
        out = pat.sub("<redacted-token>", out)
    return out


def json_safe(obj: Any, *, _depth: int = 0) -> Any:
    """Recursively convert any Python object into a JSON-safe, secret-shielded copy."""
    if _depth > 24:
        return shield_text(str(obj))
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return str(obj)
        return obj
    if isinstance(obj, str):
        return shield_text(obj)
    if isinstance(obj, (bytes, bytearray)):
        decoded = bytes(obj).decode("utf-8", errors="replace")
        return shield_text(decoded)
    if isinstance(obj, Path):
        return shield_text(str(obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return json_safe(dataclasses.asdict(obj), _depth=_depth + 1)
    if isinstance(obj, sqlite3.Row):
        return json_safe(dict(obj), _depth=_depth + 1)
    if isinstance(obj, dict):
        return {str(k): json_safe(v, _depth=_depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(x, _depth=_depth + 1) for x in obj]
    return shield_text(str(obj))


def extract_primary_text(kind: str, result: Any) -> str:
    """Extract the complete, unclipped canonical human-readable text for any job kind."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if not isinstance(result, dict):
        return json.dumps(result, indent=2, ensure_ascii=False, default=str)

    parts: list[str] = []

    if kind == "helix":
        inner = result.get("result")
        if (
            isinstance(inner, dict)
            and isinstance(inner.get("answer"), str)
            and inner["answer"].strip()
        ):
            parts.append(inner["answer"])
        if isinstance(result.get("render"), str) and result["render"].strip():
            rec = result["render"]
            if parts and rec.startswith(parts[0]):
                rec = rec[len(parts[0]) :].lstrip()
            if rec:
                parts.append(rec)
        if parts:
            return "\n\n".join(parts)

    if kind == "mcp":
        content = result.get("content")
        if isinstance(content, list):
            texts = [
                c.get("text", "")
                for c in content
                if isinstance(c, dict) and isinstance(c.get("text"), str)
            ]
            joined = "\n".join(t for t in texts if t)
            if joined.strip():
                return joined

    if kind in ("build", "builder"):
        if isinstance(result.get("code"), str) and result["code"].strip():
            parts.append(result["code"])
        if isinstance(result.get("explain"), str) and result["explain"].strip():
            parts.append("--- Explanation ---\n" + result["explain"])
        if isinstance(result.get("tests"), str) and result["tests"].strip():
            parts.append("--- Tests ---\n" + result["tests"])
        if parts:
            return "\n\n".join(parts)

    if kind == "task":
        if isinstance(result.get("text"), str) and result["text"].strip():
            parts.append(result["text"])
        files = result.get("files")
        if isinstance(files, list) and files:
            diffs = [
                f.get("diff", "")
                for f in files
                if isinstance(f, dict) and f.get("diff")
            ]
            if diffs:
                parts.append("\n".join(diffs))
        if parts:
            return "\n\n".join(parts)

    for key in ("text", "markdown", "render", "output", "stdout", "explain", "code"):
        val = result.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)
            if key in ("text", "markdown", "render"):
                break

    if parts:
        return "\n\n".join(parts)

    return json.dumps(result, indent=2, ensure_ascii=False, default=str)


def safe_filename_part(text: str, fallback: str = "job") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text or "")).strip("-")
    return cleaned[:48] or fallback


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 of UTF-8 text."""
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()


def clip_preview(text: str, max_bytes: int, full_result_ref: str) -> dict[str, Any]:
    """Produce an explicitly flagged UTF-8-safe preview; never clips silently."""
    raw = str(text or "")
    encoded = raw.encode("utf-8")
    total_bytes = len(encoded)
    limit = max(0, int(max_bytes))
    if total_bytes <= limit:
        return {
            "text": raw,
            "clipped": False,
            "shown_bytes": total_bytes,
            "total_bytes": total_bytes,
            "full_result_ref": full_result_ref,
        }
    sliced = encoded[:limit].decode("utf-8", errors="ignore")
    shown_bytes = len(sliced.encode("utf-8"))
    return {
        "text": sliced,
        "clipped": True,
        "shown_bytes": shown_bytes,
        "total_bytes": total_bytes,
        "full_result_ref": full_result_ref,
    }


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


class JobLedger:
    """Durable SQLite persistence for console/TUI jobs, sequenced events, and unclipped results."""

    def __init__(self, db_path: Path, max_retained: int = 500, *, recover: bool = True):
        self.db_path = Path(db_path)
        self.max_retained = max(20, int(max_retained))
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.db_path.parent, 0o700)
        except OSError:
            pass
        self._con = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=15.0
        )
        self._con.row_factory = sqlite3.Row
        self._init_schema()
        if recover:
            self.recover_abandoned()

    def _init_schema(self) -> None:
        with self._lock, self._con:
            self._con.execute("PRAGMA journal_mode=WAL")
            self._con.execute("PRAGMA synchronous=NORMAL")
            self._con.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created REAL NOT NULL,
                    ended REAL,
                    error TEXT NOT NULL DEFAULT '',
                    owner TEXT NOT NULL DEFAULT 'console',
                    workspace TEXT NOT NULL DEFAULT '',
                    result_json TEXT,
                    primary_text TEXT NOT NULL DEFAULT '',
                    char_count INTEGER NOT NULL DEFAULT 0,
                    byte_count INTEGER NOT NULL DEFAULT 0,
                    result_version INTEGER NOT NULL DEFAULT 0,
                    last_event_seq INTEGER NOT NULL DEFAULT 0,
                    last_event_ts REAL NOT NULL DEFAULT 0,
                    provenance_json TEXT NOT NULL DEFAULT '{}',
                    origin_json TEXT NOT NULL DEFAULT '{}',
                    clipped INTEGER NOT NULL DEFAULT 0,
                    shown_bytes INTEGER NOT NULL DEFAULT 0,
                    total_bytes INTEGER NOT NULL DEFAULT 0,
                    full_result_ref TEXT NOT NULL DEFAULT ''
                )
                """
            )
            # Safe additive migration for pre-contract console_jobs.db files.
            existing_cols = {
                str(r[1])
                for r in self._con.execute("PRAGMA table_info(jobs)").fetchall()
            }
            migrations = (
                ("provenance_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("origin_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("clipped", "INTEGER NOT NULL DEFAULT 0"),
                ("shown_bytes", "INTEGER NOT NULL DEFAULT 0"),
                ("total_bytes", "INTEGER NOT NULL DEFAULT 0"),
                ("full_result_ref", "TEXT NOT NULL DEFAULT ''"),
            )
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    self._con.execute(
                        f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}"
                    )
            self._con.execute(
                """
                CREATE TABLE IF NOT EXISTS job_events (
                    job_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    type TEXT NOT NULL,
                    ts REAL NOT NULL,
                    text TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (job_id, seq)
                )
                """
            )
            self._con.execute(
                """
                CREATE TABLE IF NOT EXISTS approval_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    approval_id TEXT NOT NULL,
                    job_id TEXT NOT NULL DEFAULT '',
                    action_kind TEXT NOT NULL DEFAULT '',
                    target TEXT NOT NULL DEFAULT '',
                    action_digest_sha256 TEXT NOT NULL DEFAULT '',
                    state TEXT NOT NULL,
                    decided_by_kind TEXT NOT NULL DEFAULT '',
                    decided_by_actor TEXT NOT NULL DEFAULT '',
                    auth_channel TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL DEFAULT '',
                    ts REAL NOT NULL,
                    provenance_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            self._con.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created DESC)"
            )
            self._con.execute(
                "CREATE INDEX IF NOT EXISTS idx_approval_audit_ts ON approval_audit(ts DESC)"
            )

    def recover_abandoned(self) -> int:
        """Mark console-owned jobs left in `running` state from an earlier process as `interrupted`.

        Leaves external daemon/MCP rows (`id LIKE 'job_mcp_%'`) untouched because another process owns them.
        """
        now = time.time()
        reason = "interrupted: console restarted before this job finished"
        with self._lock, self._con:
            cur = self._con.execute(
                """
                UPDATE jobs
                SET status = 'interrupted',
                    ended = COALESCE(ended, ?),
                    error = CASE WHEN error = '' THEN ? ELSE error END
                WHERE status = 'running' AND id NOT LIKE 'job_mcp_%'
                """,
                (now, reason),
            )
            return int(cur.rowcount or 0)

    def record_start(
        self,
        job_id: str,
        kind: str,
        label: str,
        created: float,
        *,
        workspace: str = "",
        owner: str = "console",
        provenance: dict[str, Any] | None = None,
        origin: dict[str, Any] | None = None,
        full_result_ref: str = "",
    ) -> None:
        prov_json = json.dumps(
            json_safe(provenance or {}), ensure_ascii=False, default=str
        )
        orig_json = json.dumps(json_safe(origin or {}), ensure_ascii=False, default=str)
        ref = full_result_ref or f"/api/jobs/{job_id}/output"
        with self._lock, self._con:
            self._con.execute(
                """
                INSERT OR REPLACE INTO jobs
                    (id, kind, label, status, created, ended, error, owner, workspace,
                     result_json, primary_text, char_count, byte_count, result_version,
                     last_event_seq, last_event_ts, provenance_json, origin_json,
                     clipped, shown_bytes, total_bytes, full_result_ref)
                VALUES (?, ?, ?, 'running', ?, NULL, '', ?, ?, NULL, '', 0, 0, 0, 0, ?, ?, ?, 0, 0, 0, ?)
                """,
                (
                    job_id,
                    kind,
                    shield_text(label),
                    created,
                    owner,
                    workspace,
                    created,
                    prov_json,
                    orig_json,
                    ref,
                ),
            )

    def append_event(
        self,
        job_id: str,
        seq: int,
        ev_type: str,
        ts: float,
        payload: dict[str, Any],
    ) -> None:
        safe = json_safe(payload)
        text = str(safe.get("text", "")) if isinstance(safe, dict) else ""
        encoded = json.dumps(safe, ensure_ascii=False, default=str)
        with self._lock, self._con:
            self._con.execute(
                """
                INSERT OR REPLACE INTO job_events (job_id, seq, type, ts, text, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, int(seq), str(ev_type), float(ts), text, encoded),
            )
            self._con.execute(
                """
                UPDATE jobs
                SET last_event_seq = CASE WHEN ? > last_event_seq THEN ? ELSE last_event_seq END,
                    last_event_ts = CASE WHEN ? > last_event_ts THEN ? ELSE last_event_ts END
                WHERE id = ?
                """,
                (int(seq), int(seq), float(ts), float(ts), job_id),
            )

    def record_finish(
        self,
        job_id: str,
        kind: str,
        status: str,
        ended: float,
        *,
        result: Any = None,
        error: str = "",
        result_version: int = 1,
        clipped: bool = False,
        shown_bytes: int | None = None,
        total_bytes: int | None = None,
        full_result_ref: str = "",
    ) -> tuple[Any, str, int, int]:
        """Atomically persist final job state & complete unclipped result before `job_end` emits."""
        safe_result = json_safe(result) if result is not None else None
        primary_text = (
            extract_primary_text(kind, safe_result) if safe_result is not None else ""
        )
        char_count = len(primary_text)
        byte_count = len(primary_text.encode("utf-8"))
        tot_b = byte_count if total_bytes is None else int(total_bytes)
        shw_b = tot_b if shown_bytes is None else int(shown_bytes)
        is_clipped = 1 if (clipped or shw_b < tot_b) else 0
        ref = full_result_ref or f"/api/jobs/{job_id}/output"
        result_json = (
            json.dumps(safe_result, ensure_ascii=False, default=str)
            if safe_result is not None
            else None
        )
        safe_error = shield_text(error)
        with self._lock, self._con:
            self._con.execute(
                """
                UPDATE jobs
                SET status = ?,
                    ended = ?,
                    error = ?,
                    result_json = ?,
                    primary_text = ?,
                    char_count = ?,
                    byte_count = ?,
                    result_version = ?,
                    clipped = ?,
                    shown_bytes = ?,
                    total_bytes = ?,
                    full_result_ref = ?
                WHERE id = ?
                """,
                (
                    status,
                    float(ended),
                    safe_error,
                    result_json,
                    primary_text,
                    char_count,
                    byte_count,
                    int(result_version),
                    is_clipped,
                    shw_b,
                    tot_b,
                    ref,
                    job_id,
                ),
            )
            self._prune_locked(self.max_retained)
        return safe_result, primary_text, char_count, byte_count

    def record_external_event(
        self,
        job_id: str,
        kind: str,
        label: str,
        status: str,
        ts: float,
        *,
        workspace: str = "",
        owner: str = "mcp",
        provenance: dict[str, Any] | None = None,
        origin: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        error: str = "",
        result: Any = None,
        ended: float | None = None,
    ) -> None:
        """Mirror an agent_service/daemon job lifecycle event into the unified JobLedger."""
        with self._lock, self._con:
            row = self._con.execute(
                "SELECT last_event_seq FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None:
                prov_json = json.dumps(
                    json_safe(provenance or {}), ensure_ascii=False, default=str
                )
                orig_json = json.dumps(
                    json_safe(origin or {}), ensure_ascii=False, default=str
                )
                self._con.execute(
                    """
                    INSERT INTO jobs
                        (id, kind, label, status, created, ended, error, owner, workspace,
                         result_json, primary_text, char_count, byte_count, result_version,
                         last_event_seq, last_event_ts, provenance_json, origin_json,
                         clipped, shown_bytes, total_bytes, full_result_ref)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, '', 0, 0, 0, 0, ?, ?, ?, 0, 0, 0, ?)
                    """,
                    (
                        job_id,
                        kind,
                        shield_text(label),
                        status,
                        float(ts),
                        ended,
                        shield_text(error),
                        owner,
                        workspace,
                        float(ts),
                        prov_json,
                        orig_json,
                        f"/api/jobs/{job_id}/output",
                    ),
                )
                seq = 1
            else:
                seq = int(row["last_event_seq"] or 0) + 1
            ev_payload = json_safe(payload or {"status": status, "error": error})
            ev_text = (
                str(ev_payload.get("text", status))
                if isinstance(ev_payload, dict)
                else str(status)
            )
            self._con.execute(
                """
                INSERT OR REPLACE INTO job_events (job_id, seq, type, ts, text, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    seq,
                    f"daemon.{status}",
                    float(ts),
                    ev_text,
                    json.dumps(ev_payload, ensure_ascii=False, default=str),
                ),
            )
            if result is not None:
                safe_result = json_safe(result)
                primary_text = extract_primary_text(kind, safe_result)
                c_len = len(primary_text)
                b_len = len(primary_text.encode("utf-8"))
                self._con.execute(
                    """
                    UPDATE jobs
                    SET status = ?, ended = COALESCE(?, ended), error = ?,
                        result_json = ?, primary_text = ?, char_count = ?, byte_count = ?,
                        result_version = result_version + 1, last_event_seq = ?, last_event_ts = ?,
                        clipped = 0, shown_bytes = ?, total_bytes = ?
                    WHERE id = ?
                    """,
                    (
                        status,
                        ended,
                        shield_text(error),
                        json.dumps(safe_result, ensure_ascii=False, default=str),
                        primary_text,
                        c_len,
                        b_len,
                        seq,
                        float(ts),
                        b_len,
                        b_len,
                        job_id,
                    ),
                )
            else:
                self._con.execute(
                    """
                    UPDATE jobs
                    SET status = ?, ended = COALESCE(?, ended), error = CASE WHEN ? != '' THEN ? ELSE error END,
                        last_event_seq = ?, last_event_ts = ?
                    WHERE id = ?
                    """,
                    (
                        status,
                        ended,
                        shield_text(error),
                        shield_text(error),
                        seq,
                        float(ts),
                        job_id,
                    ),
                )

    def record_approval_audit(self, entry: dict[str, Any]) -> None:
        prov_json = json.dumps(
            json_safe(entry.get("provenance") or {}), ensure_ascii=False, default=str
        )
        with self._lock, self._con:
            self._con.execute(
                """
                INSERT INTO approval_audit
                    (approval_id, job_id, action_kind, target, action_digest_sha256,
                     state, decided_by_kind, decided_by_actor, auth_channel, reason, ts, provenance_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(entry.get("approval_id") or ""),
                    str(entry.get("job_id") or ""),
                    str(entry.get("action_kind") or ""),
                    shield_text(str(entry.get("target") or "")),
                    str(entry.get("action_digest_sha256") or ""),
                    str(entry.get("state") or ""),
                    str(entry.get("decided_by_kind") or ""),
                    shield_text(str(entry.get("decided_by_actor") or "")),
                    str(entry.get("auth_channel") or ""),
                    shield_text(str(entry.get("reason") or "")),
                    float(entry.get("ts") or time.time()),
                    prov_json,
                ),
            )

    def list_approval_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(500, int(limit)))
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM approval_audit ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["provenance"] = _parse_json_dict(d.pop("provenance_json", "{}"))
            out.append(d)
        return out

    def _prune_locked(self, keep: int) -> int:
        rows = self._con.execute(
            """
            SELECT id FROM jobs
            WHERE status != 'running'
            ORDER BY created DESC
            LIMIT -1 OFFSET ?
            """,
            (max(10, int(keep)),),
        ).fetchall()
        if not rows:
            return 0
        ids = [r["id"] for r in rows]
        marks = ",".join("?" * len(ids))
        self._con.execute(f"DELETE FROM job_events WHERE job_id IN ({marks})", ids)
        self._con.execute(f"DELETE FROM jobs WHERE id IN ({marks})", ids)
        return len(ids)

    def cleanup(self, keep: int = 200) -> int:
        with self._lock, self._con:
            return self._prune_locked(keep)

    def _row_to_summary(self, r: sqlite3.Row) -> dict[str, Any]:
        jid = r["id"]
        keys = set(r.keys())
        has_result = r["result_json"] is not None or bool(r["primary_text"])
        byte_count = int(r["byte_count"] or 0)
        tot_bytes = int(r["total_bytes"] or 0) if "total_bytes" in keys else byte_count
        if tot_bytes == 0 and byte_count > 0:
            tot_bytes = byte_count
        shw_bytes = int(r["shown_bytes"] or 0) if "shown_bytes" in keys else tot_bytes
        if (
            shw_bytes == 0
            and tot_bytes > 0
            and not (bool(r["clipped"]) if "clipped" in keys else False)
        ):
            shw_bytes = tot_bytes
        is_clipped = (
            bool(r["clipped"]) if "clipped" in keys else (shw_bytes < tot_bytes)
        )
        full_ref = (
            r["full_result_ref"]
            if "full_result_ref" in keys and r["full_result_ref"]
            else f"/api/jobs/{jid}/output"
        )
        prov = (
            _parse_json_dict(r["provenance_json"]) if "provenance_json" in keys else {}
        )
        orig = _parse_json_dict(r["origin_json"]) if "origin_json" in keys else {}
        preview_src = r["primary_text"] or r["label"] or ""
        return {
            "id": jid,
            "kind": r["kind"],
            "label": r["label"],
            "status": r["status"],
            "created": r["created"],
            "ended": r["ended"],
            "error": r["error"],
            "last_event": r["last_event_ts"] or r["created"],
            "has_result": has_result,
            "char_count": int(r["char_count"] or 0),
            "byte_count": byte_count,
            "event_count": int(r["last_event_seq"] or 0),
            "last_seq": int(r["last_event_seq"] or 0),
            "result_version": int(r["result_version"] or 0),
            "workspace": r["workspace"] or "",
            "owner": r["owner"] or "console",
            "result_url": f"/api/jobs/{jid}/output",
            "full_result_ref": full_ref,
            "clipped": is_clipped,
            "shown_bytes": shw_bytes,
            "total_bytes": tot_bytes,
            "summary_preview": clip_preview(preview_src, 240, full_ref),
            "provenance": prov,
            "origin": orig,
            "contract_version": CONTRACT_VERSION,
            "schema_version": SCHEMA_VERSION,
        }

    def list_summaries(self, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(500, int(limit)))
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_summary(r) for r in rows]

    def get_events(
        self, job_id: str, since_seq: int = 0, limit: int = 5000
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                """
                SELECT seq, type, ts, text, payload_json
                FROM job_events
                WHERE job_id = ? AND seq > ?
                ORDER BY seq ASC
                LIMIT ?
                """,
                (job_id, int(since_seq), max(1, min(20000, int(limit)))),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                payload = json.loads(r["payload_json"])
            except ValueError:
                payload = {}
            if not isinstance(payload, dict):
                payload = {"value": payload}
            ev = {**payload, "seq": int(r["seq"]), "type": r["type"], "ts": r["ts"]}
            if r["text"] and "text" not in ev:
                ev["text"] = r["text"]
            out.append(ev)
        return out

    def get_full(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        summary = self._row_to_summary(row)
        result = None
        if row["result_json"] is not None:
            try:
                result = json.loads(row["result_json"])
            except ValueError:
                result = row["result_json"]
        events = self.get_events(job_id, since_seq=0)
        primary = row["primary_text"] or ""
        p_bytes = len(primary.encode("utf-8"))
        return {
            **summary,
            "primary_text": primary,
            "primary_text_meta": {
                "clipped": summary["clipped"],
                "shown_bytes": summary["shown_bytes"]
                if summary["clipped"]
                else p_bytes,
                "total_bytes": max(summary["total_bytes"], p_bytes),
                "full_result_ref": summary["full_result_ref"],
                "sha256": sha256_text(primary),
            },
            "result": result,
            "events": events,
            "output_url": f"/api/jobs/{job_id}/output",
            "events_url": f"/api/jobs/{job_id}/events",
        }

    def get_output(self, job_id: str) -> tuple[str, str, str] | None:
        with self._lock:
            row = self._con.execute(
                "SELECT id, kind, primary_text, result_json, error FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        text = row["primary_text"] or ""
        if not text and row["result_json"]:
            try:
                text = extract_primary_text(row["kind"], json.loads(row["result_json"]))
            except ValueError:
                text = row["result_json"]
        if not text and row["error"]:
            text = row["error"]
        fname = f"kgirl-{safe_filename_part(row['kind'])}-{safe_filename_part(row['id'])}.txt"
        return text, fname, "text/plain; charset=utf-8"

    def close(self) -> None:
        with self._lock:
            try:
                self._con.close()
            except Exception:  # noqa: BLE001
                pass
