"""Console state: live events, jobs, approvals, and one shared harness.

Design notes that matter for correctness:
- The bus dispatches handlers synchronously on the publisher's thread (swarm workers publish their own
  steps), so the hub handler only enqueues. A slow browser drops events; it never stalls a run.
- Model-driven work (chat, task, build, write, evolve, index) shares one heavy lock: the metabolism keeps
  a single episode slot and the GPU holds one model, so these serialize by design, not by accident.
- Workspace.confirm becomes an HTTP round-trip. An unanswered approval times out to "no", so an
  unattended console never edits or runs anything silently.
"""

from __future__ import annotations

import dataclasses
import difflib
import hashlib
import hmac
import json
import os
import queue
import re
import secrets
import shlex
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from ..assistant import Assistant
from ..mind import Mind
from ..mind.mind import episode
from ..mind.conversations import ConversationStore
from ..mind.workspace import Workspace
from .capabilities import (
    KEYMAP,
    _bundled_tools_info,
    capabilities_snapshot,
    inspect_repo_item,
    repo_map as build_repo_map,
    run_subsystem_action,
)
from .store import (
    CONTRACT_VERSION,
    SCHEMA_VERSION,
    JobLedger,
    clip_preview,
    extract_primary_text,
    json_safe,
    safe_filename_part,
    sha256_text,
    shield_text,
)

TERMINAL_CANDIDATES = (
    "alacritty",
    "konsole",
    "kitty",
    "wezterm",
    "gnome-terminal",
    "xfce4-terminal",
    "foot",
    "xterm",
)


def resolve_terminal_emulator() -> dict[str, Any]:
    """Resolve terminal emulator at runtime without hard-coding an unconfirmed choice.

    Preference order: $TERMINAL -> xdg-terminal-exec -> None (lists installed candidates for owner confirmation).
    """
    env_term = (os.environ.get("TERMINAL") or "").strip() or None
    env_bin = shutil.which(env_term) if env_term else None
    xdg_term = shutil.which("xdg-terminal-exec")
    candidates = [
        {"name": name, "path": found}
        for name in TERMINAL_CANDIDATES
        if (found := shutil.which(name)) is not None
    ]
    if env_term and env_bin:
        resolved = env_bin
        source = "$TERMINAL"
    elif xdg_term:
        resolved = xdg_term
        source = "xdg-terminal-exec"
    else:
        resolved = None
        source = "unconfirmed"
    return {
        "env_terminal": env_term,
        "xdg_terminal_exec": xdg_term,
        "installed_candidates": candidates,
        "resolved": resolved,
        "source": source,
    }


def compute_provenance(
    home: Path,
    code_root: Path | None = None,
    environment_mode: str | None = None,
) -> dict[str, Any]:
    """Stamp exact codebase path, branch, commit SHA, and dirty digest using read-only git."""
    root = (
        Path(code_root)
        if code_root is not None
        else Path(__file__).resolve().parents[4]
    )

    def _git(*args: str) -> str | None:
        r = subprocess.run(
            [
                "git",
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.hooksPath=/dev/null",
                "-C",
                str(root),
                *args,
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return r.stdout if r.returncode == 0 else None

    commit_sha = "unknown"
    git_branch = "unknown"
    dirty: bool | None = None
    dirty_digest: str | None = None
    try:
        head = _git("rev-parse", "HEAD")
        if head is not None and head.strip():
            commit_sha = head.strip()
        br = _git("rev-parse", "--abbrev-ref", "HEAD")
        if br is not None and br.strip():
            git_branch = br.strip()
        st = _git("status", "--porcelain")
        if st is not None:
            dirty = bool(st.strip())
            if dirty:
                diff = _git("diff", "HEAD") or ""
                dirty_digest = hashlib.sha256(
                    (st + "\n" + diff).encode("utf-8", errors="replace")
                ).hexdigest()[:12]
    except (OSError, subprocess.SubprocessError):
        pass

    home_path = Path(home)
    if environment_mode is None:
        real_home = Path.home() / ".kgirl"
        try:
            mode = "live" if home_path.resolve() == real_home.resolve() else "scratch"
        except OSError:
            mode = "scratch"
    else:
        mode = environment_mode

    return {
        "codebase_path": str(root),
        "git_branch": git_branch,
        "commit_sha": commit_sha,
        "dirty": dirty,
        "dirty_digest": dirty_digest,
        "kgirl_home": str(home_path),
        "python_executable": sys.executable,
        "environment_mode": mode,
    }


def compute_action_digest(
    action_kind: str,
    target: str,
    payload: str,
    workspace: str,
    commit_sha: str,
) -> str:
    """Canonical SHA-256 binding an approval to the exact action, target, payload, workspace, and commit."""
    canon = json.dumps(
        {
            "action_kind": str(action_kind or ""),
            "target": str(target or ""),
            "payload": str(payload or ""),
            "workspace": str(workspace or ""),
            "commit_sha": str(commit_sha or ""),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canon.encode("utf-8", errors="replace")).hexdigest()


def plain(obj):
    """A JSON-ready copy of dataclasses, sqlite rows and containers of them."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, sqlite3.Row):
        return dict(obj)
    if isinstance(obj, (list, tuple)):
        return [plain(x) for x in obj]
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    return obj


def frag_dict(f) -> dict:
    return {**plain(f), "utility": round(f.utility, 3), "bound": round(f.bound(-1), 3)}


def swarm_dict(res, root: str) -> dict:
    out = plain(res)
    out["root"] = root
    out["files"] = []
    if res.winner is not None:
        for path, (orig, new) in sorted(res.winner.edited.items()):
            diff = "".join(
                difflib.unified_diff(
                    orig.splitlines(keepends=True),
                    new.splitlines(keepends=True),
                    fromfile=f"a/{path}",
                    tofile=f"b/{path}",
                )
            )
            out["files"].append({"path": path, "diff": diff})
    return out


def build_dict(res) -> dict:
    out = {**plain(res), "confidence": round(res.confidence, 3)}
    # explain()/summary_dict() arrive with the builder lane; on older results the panel stays hidden.
    try:
        explain = getattr(res, "explain", None)
        out["explain"] = explain() if callable(explain) else ""
    except Exception:
        out["explain"] = ""
    try:
        summary = getattr(res, "summary_dict", None)
        out["summary"] = summary() if callable(summary) else None
    except Exception:
        out["summary"] = None
    return out


def rules_meta(turn) -> dict:
    """The rules-check record of an answer turn: names it revised away and names it still breaks."""
    meta = getattr(turn, "meta", None) or {}
    hits, left = meta.get("rules_hits"), meta.get("rules_left")
    return {
        "rules_hits": list(hits) if isinstance(hits, list) else [],
        "rules_left": list(left) if isinstance(left, list) else [],
        "rules_revised": bool(meta.get("rules_revised")),
    }


# "(saved as draft #N; `kgirl write --resume N` continues one)" — the voice lane's writer footer.
DRAFT_FOOTER = re.compile(r"\n*\(saved as draft #(\d+)[^\n]*\)\s*$")


def split_draft_footer(text: str) -> tuple[str, int | None]:
    """The body of a write result and the draft id its footer names (None when there is no footer)."""
    m = DRAFT_FOOTER.search(text or "")
    return (text[: m.start()].rstrip() + "\n", int(m.group(1))) if m else (text, None)


def _dicts(value) -> list[dict]:
    return [x for x in value if isinstance(x, dict)] if isinstance(value, list) else []


def answer_meta(turn) -> dict:
    """What an answer turn's meta tells a reader beyond the text, each part feature-detected (absent → empty):
    the rules check, `budget` (block sizes and what the prompt budget cut) and `related` (earlier
    conversations pulled in, and why)."""
    meta = getattr(turn, "meta", None) or {}
    budget = meta.get("budget")
    return {
        **rules_meta(turn),
        "budget": budget if isinstance(budget, dict) else None,
        "related": _dicts(meta.get("related")),
    }


def budget_line(budget: dict | None) -> str:
    """One line for a chip: "context 3120/4096 · cut memory, earlier" (empty without a budget record)."""
    if not budget:
        return ""
    line = f"context {budget.get('used', 0)}/{budget.get('limit', 0)}"
    dropped = budget.get("dropped") or {}
    if isinstance(dropped, dict) and dropped:
        line += " · cut " + ", ".join(sorted(dropped))
    if budget.get("overflow"):
        line += f" · over by {budget['overflow']}"
    return line


def related_line(item: dict) -> str:
    """Why an earlier conversation was pulled into the prompt."""
    why = (
        f"same topic: {', '.join(map(str, item.get('tags') or []))}"
        if item.get("via") == "tags"
        else "matching words"
    )
    return f"conv #{item.get('conv')} ({why})"


def audit_line(event: dict) -> str:
    """One workspace audit record (seq, action, target, outcome) as a line."""
    return " ".join(str(event.get(k, "")) for k in ("action", "target")).strip() + (
        f" → {event['outcome']}" if event.get("outcome") else ""
    )


def gpu_status() -> dict:
    """Read-only GPU and Ollama status: nvidia-smi, /api/ps (with a best-effort /api/show for the native
    context window), and the active KGIRL_MIND_CTX. Warns when a model is not fully GPU-resident or the
    GPU is at/above 95 C. Nothing here mutates the GPU or the models; Ollama is reached on loopback only."""
    out = {"gpu": None, "ollama": None, "mind_ctx": None, "warnings": []}
    ctx = (os.environ.get("KGIRL_MIND_CTX") or "").strip()
    out["mind_ctx"] = int(ctx) if ctx.isdigit() else None
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            used, total, util, temp = (
                float(x) for x in r.stdout.strip().splitlines()[0].split(",")
            )
            out["gpu"] = {
                "memory_used": used,
                "memory_total": total,
                "utilization": util,
                "temperature": temp,
            }
            if temp >= 95:
                out["warnings"].append(f"GPU at {temp:.0f} C — heat alert (>= 95 C)")
            elif temp >= 83:
                out["warnings"].append(
                    f"GPU at {temp:.0f} C — inside 83–88 C thermal throttle band (sustained envelope < 80 C)"
                )
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=5) as resp:
            ps = json.load(resp)
        models = []
        for m in ps.get("models", []):
            size, vram = m.get("size") or 0, m.get("size_vram") or 0
            pct = round(vram / size * 100, 1) if size else 0.0
            details = m.get("details") or {}
            entry = {
                "name": m.get("name"),
                "size": size,
                "size_vram": vram,
                "gpu_pct": pct,
                "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
                "context_length": None,
            }
            if size and vram < size:
                out["warnings"].append(
                    f"{entry['name']} is {pct:.0f}% GPU — not 100% resident"
                )
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/show",
                    data=json.dumps({"name": m.get("name")}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as sr:
                    info = json.load(sr).get("model_info") or {}
                entry["context_length"] = next(
                    (v for k, v in info.items() if k.endswith(".context_length")), None
                )
            except (OSError, ValueError):
                pass
            models.append(entry)
        out["ollama"] = {"models": models}
    except (OSError, ValueError):
        out["ollama"] = {"error": "Ollama /api/ps unreachable on 127.0.0.1:11434"}
    return out


class Hub:
    """Fan-out of live events to SSE clients with monotonic sequence numbers and reconnect replay."""

    def __init__(self, maxsize: int = 2000, history_size: int = 500):
        self._lock = threading.Lock()
        self._clients: list[queue.Queue] = []
        self._maxsize = maxsize
        self._seq = 0
        self._history: deque = deque(maxlen=max(50, int(history_size)))

    def current_seq(self) -> int:
        with self._lock:
            return self._seq

    def replay(self, since_seq: int) -> list[dict]:
        with self._lock:
            return [ev for ev in self._history if int(ev.get("seq") or 0) > since_seq]

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(self._maxsize)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def emit(self, kind: str, /, **data) -> dict:
        # kind is positional-only: job_start/job_end carry the job's own `kind` field in **data.
        with self._lock:
            self._seq += 1
            seq = self._seq
            event = {"seq": seq, "type": kind, "ts": time.time(), **data}
            self._history.append(event)
            clients = list(self._clients)
        for q in clients:
            try:
                q.put_nowait(event)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except (queue.Empty, queue.Full):
                    pass
        return event


@dataclass
class Job:
    id: str
    kind: str
    label: str
    status: str = "running"  # running | done | error | interrupted | cancelled
    created: float = field(default_factory=time.time)
    ended: float | None = None
    result: Any = None  # JSON-ready; never clipped
    error: str = ""
    events: deque = field(default_factory=lambda: deque(maxlen=2000))
    workspace: str = ""
    owner: str = "console"
    primary_text: str = ""
    char_count: int = 0
    byte_count: int = 0
    result_version: int = 0
    last_seq: int = 0
    provenance: dict[str, Any] = field(default_factory=dict)
    origin: dict[str, Any] = field(default_factory=dict)
    clipped: bool = False
    shown_bytes: int = 0
    total_bytes: int = 0
    full_result_ref: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def cancel(self) -> bool:
        if self.status != "running":
            return False
        self.cancel_event.set()
        return True

    def summary(self) -> dict:
        # last_event lets the tray flag a running job that has gone silent (stuck after 120 s).
        last = self.events[-1]["ts"] if self.events else self.created
        has_result = self.result is not None or bool(self.primary_text)
        tot_b = self.total_bytes or self.byte_count
        shw_b = self.shown_bytes if self.clipped else tot_b
        ref = self.full_result_ref or f"/api/jobs/{self.id}/output"
        preview_src = self.primary_text or self.label
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "status": self.status,
            "created": self.created,
            "ended": self.ended,
            "error": self.error,
            "last_event": last,
            "has_result": has_result,
            "char_count": self.char_count,
            "byte_count": self.byte_count,
            "event_count": len(self.events),
            "last_seq": self.last_seq,
            "result_version": self.result_version,
            "workspace": self.workspace,
            "owner": self.owner,
            "result_url": f"/api/jobs/{self.id}/output",
            "full_result_ref": ref,
            "clipped": bool(self.clipped),
            "shown_bytes": shw_b,
            "total_bytes": tot_b,
            "summary_preview": clip_preview(preview_src, 240, ref),
            "provenance": dict(self.provenance),
            "origin": dict(self.origin),
            "contract_version": CONTRACT_VERSION,
            "schema_version": SCHEMA_VERSION,
        }

    def full(self) -> dict:
        primary = self.primary_text or (
            extract_primary_text(self.kind, self.result)
            if self.result is not None
            else ""
        )
        p_bytes = len(primary.encode("utf-8"))
        summary = self.summary()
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
            "result": self.result,
            "events": list(self.events),
            "output_url": f"/api/jobs/{self.id}/output",
            "events_url": f"/api/jobs/{self.id}/events",
        }


class JobManager:
    """Long operations run here, one worker thread each, backed by a durable SQLite JobLedger.
    Results are persisted atomically before `job_end` emits so no completed output is ever lost."""

    def __init__(
        self,
        hub: Hub,
        ledger: JobLedger | None = None,
        workspace: str = "",
        provenance: dict[str, Any] | None = None,
    ):
        self.hub = hub
        self.ledger = ledger
        self.workspace = workspace
        self.provenance = dict(provenance or {})
        self.heavy = threading.Lock()
        self._heavy_owner: int | None = (
            None  # thread ident holding `heavy` (None: free, or handed back)
        )
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}

    @contextmanager
    def released_heavy(self) -> Iterator[None]:
        """Inside a heavy job's thread: let go of the heavy lock while waiting on a person (an approval click can
        take ten minutes), and take it back afterwards, so other model work runs meanwhile. A no-op on a thread
        that does not hold it."""
        me = threading.get_ident()
        if self._heavy_owner != me:
            yield
            return
        self._heavy_owner = None
        self.heavy.release()
        try:
            yield
        finally:
            self.heavy.acquire()
            self._heavy_owner = me

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def get_full(self, job_id: str) -> dict | None:
        job = self.get(job_id)
        if job is not None:
            return job.full()
        if self.ledger is not None:
            return self.ledger.get_full(job_id)
        return None

    def get_events(self, job_id: str, since_seq: int = 0) -> list[dict]:
        job = self.get(job_id)
        if job is not None:
            evs = list(job.events)
            return [e for e in evs if int(e.get("seq") or 0) > since_seq]
        if self.ledger is not None:
            return self.ledger.get_events(job_id, since_seq=since_seq)
        return []

    def get_output(self, job_id: str) -> tuple[str, str, str] | None:
        job = self.get(job_id)
        if job is not None:
            text = job.primary_text or (
                extract_primary_text(job.kind, job.result)
                if job.result is not None
                else ""
            )
            if not text and job.error:
                text = job.error
            fname = (
                f"kgirl-{safe_filename_part(job.kind)}-{safe_filename_part(job.id)}.txt"
            )
            return text, fname, "text/plain; charset=utf-8"
        if self.ledger is not None:
            return self.ledger.get_output(job_id)
        return None

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or not job.cancel():
            return False
        job.last_seq += 1
        ev = {
            "seq": job.last_seq,
            "type": "cancel_requested",
            "ts": time.time(),
            "text": "cancellation requested by user",
        }
        job.events.append(ev)
        if self.ledger is not None:
            try:
                self.ledger.append_event(
                    job.id, job.last_seq, "cancel_requested", ev["ts"], ev
                )
            except Exception:  # noqa: BLE001
                pass
        self.hub.emit("job", job=job.id, event=ev)
        return True

    def cleanup(self, keep: int = 200) -> int:
        keep = max(10, int(keep))
        removed = 0
        with self._lock:
            terminal = sorted(
                (j for j in self._jobs.values() if j.status != "running"),
                key=lambda j: j.created,
                reverse=True,
            )
            for old in terminal[keep:]:
                del self._jobs[old.id]
                removed += 1
        if self.ledger is not None:
            removed = max(removed, self.ledger.cleanup(keep=keep))
        return removed

    def list(self, limit: int = 100) -> list[dict]:
        limit = max(1, min(500, int(limit)))
        merged: dict[str, dict] = {}
        if self.ledger is not None:
            for row in self.ledger.list_summaries(limit=limit):
                merged[row["id"]] = row
        with self._lock:
            for j in self._jobs.values():
                merged[j.id] = j.summary()
        return sorted(
            merged.values(), key=lambda r: r.get("created") or 0, reverse=True
        )[:limit]

    def start(
        self,
        kind: str,
        label: str,
        fn: Callable[[Callable], Any],
        heavy: bool = False,
        *,
        origin: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> Job:
        prov = dict(provenance if provenance is not None else self.provenance)
        orig = dict(
            origin
            if origin is not None
            else {
                "lens": "desk",
                "actor_kind": "human",
                "actor_name": "owner",
                "session_id": None,
                "porter_session": None,
            }
        )
        jid = uuid.uuid4().hex[:12]
        full_ref = f"/api/jobs/{jid}/output"
        job = Job(
            jid,
            kind,
            shield_text(label),
            workspace=self.workspace,
            provenance=prov,
            origin=orig,
            full_result_ref=full_ref,
        )
        with self._lock:
            self._jobs[job.id] = job
            if len(self._jobs) > 200:
                for old in sorted(self._jobs.values(), key=lambda j: j.created)[:-200]:
                    if old.status != "running":
                        del self._jobs[old.id]
        if self.ledger is not None:
            try:
                self.ledger.record_start(
                    job.id,
                    job.kind,
                    job.label,
                    job.created,
                    workspace=job.workspace,
                    owner=job.owner,
                    provenance=prov,
                    origin=orig,
                    full_result_ref=full_ref,
                )
            except Exception:  # noqa: BLE001
                pass

        def emit(_kind: str, **data) -> None:
            ts = time.time()
            job.last_seq += 1
            ev = {"seq": job.last_seq, "type": _kind, "ts": ts, **data}
            job.events.append(ev)
            if self.ledger is not None:
                try:
                    self.ledger.append_event(job.id, job.last_seq, _kind, ts, ev)
                except Exception:  # noqa: BLE001
                    pass
            self.hub.emit("job", job=job.id, event=ev)

        def finalize(status: str, result: Any, error: str) -> None:
            ended = time.time()
            job.result_version += 1
            if self.ledger is not None:
                try:
                    safe_res, primary, chars, nbytes = self.ledger.record_finish(
                        job.id,
                        job.kind,
                        status,
                        ended,
                        result=result,
                        error=error,
                        result_version=job.result_version,
                    )
                except Exception:  # noqa: BLE001
                    safe_res = json_safe(result) if result is not None else None
                    primary = (
                        extract_primary_text(job.kind, safe_res)
                        if safe_res is not None
                        else ""
                    )
                    chars, nbytes = len(primary), len(primary.encode("utf-8"))
            else:
                safe_res = result
                primary = (
                    extract_primary_text(job.kind, result) if result is not None else ""
                )
                chars, nbytes = len(primary), len(primary.encode("utf-8"))
            job.result = safe_res
            job.primary_text = primary
            job.char_count = chars
            job.byte_count = nbytes
            job.clipped = False
            job.shown_bytes = nbytes
            job.total_bytes = nbytes
            job.status = status
            job.error = shield_text(error)
            job.ended = ended
            self.hub.emit(
                "job_end",
                job=job.id,
                kind=job.kind,
                status=job.status,
                error=job.error,
                result_version=job.result_version,
                result_url=f"/api/jobs/{job.id}/output",
                full_result_ref=job.full_result_ref,
                clipped=job.clipped,
                shown_bytes=job.shown_bytes,
                total_bytes=job.total_bytes,
                provenance=job.provenance,
                has_result=(job.result is not None or bool(job.primary_text)),
                char_count=job.char_count,
                last_seq=job.last_seq,
            )

        def worker() -> None:
            res = None
            err = ""
            st = "done"
            try:
                if heavy:
                    if self.heavy.locked():
                        emit(
                            "queued", text="waiting for the current operation to finish"
                        )
                    with self.heavy:
                        self._heavy_owner = threading.get_ident()
                        try:
                            res = fn(emit)
                        finally:
                            self._heavy_owner = None
                else:
                    res = fn(emit)
                if job.cancel_event.is_set():
                    st = "cancelled"
                    err = "cancelled by user"
            except Exception as exc:  # noqa: BLE001 - a failed job is a result the UI shows
                st, err = "error", f"{type(exc).__name__}: {exc}"
            finally:
                finalize(st, res, err)

        try:
            self.hub.emit("job_start", job=job.id, kind=kind, label=job.label)
            threading.Thread(
                target=worker, daemon=True, name=f"console-{kind}-{job.id}"
            ).start()
        except Exception as exc:  # noqa: BLE001 - a job whose thread never started must not stay "running"
            finalize("error", None, f"{type(exc).__name__}: {exc}")
        return job


class Approvals:
    """Digest-bound, expiring, human-only approval boundary bridged to Workspace Desk."""

    def __init__(
        self,
        hub: Hub,
        timeout: float = 600.0,
        *,
        audit_cb: Callable[[dict[str, Any]], None] | None = None,
        provenance: dict[str, Any] | None = None,
    ):
        self.hub = hub
        self.timeout = float(timeout)
        self.audit_cb = audit_cb
        self.provenance = dict(provenance or {})
        self._lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}

    def _audit(
        self,
        ap: dict[str, Any],
        state: str,
        *,
        decided_by_kind: str = "",
        decided_by_actor: str = "",
        auth_channel: str = "",
        reason: str = "",
    ) -> None:
        if self.audit_cb is None:
            return
        try:
            self.audit_cb(
                {
                    "approval_id": ap.get("id", ""),
                    "job_id": ap.get("job_id") or "",
                    "action_kind": ap.get("action_kind", ""),
                    "target": ap.get("target", ""),
                    "action_digest_sha256": ap.get("action_digest_sha256", ""),
                    "state": state,
                    "decided_by_kind": decided_by_kind,
                    "decided_by_actor": decided_by_actor,
                    "auth_channel": auth_channel,
                    "reason": reason,
                    "ts": time.time(),
                    "provenance": ap.get("provenance") or self.provenance,
                }
            )
        except Exception:  # noqa: BLE001 - audit failure must never auto-approve
            pass

    @staticmethod
    def _public(ap: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in ap.items() if k not in ("event", "answer")}

    def ask(
        self,
        question: str,
        detail: str,
        *,
        action_kind: str = "workspace_action",
        target: str = "",
        job_id: str | None = None,
        workspace: str = "",
        requested_by: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
        ttl_s: float | None = None,
    ) -> bool:
        aid = "apr_" + uuid.uuid4().hex[:12]
        now = time.time()
        ttl = self.timeout if ttl_s is None else max(0.05, float(ttl_s))
        prov = dict(provenance if provenance is not None else self.provenance)
        commit_sha = str(prov.get("commit_sha") or "unknown")
        safe_detail = shield_text(str(detail or ""))
        digest = compute_action_digest(
            action_kind, target, safe_detail, workspace, commit_sha
        )
        full_ref = f"/api/approvals/{aid}/payload"
        ap: dict[str, Any] = {
            "schema_version": "kgirl.approval/v1",
            "id": aid,
            "job_id": job_id,
            "question": shield_text(question),
            "detail": safe_detail,
            "action_kind": action_kind,
            "target": shield_text(target),
            "requested_by": dict(
                requested_by
                if requested_by is not None
                else {"actor_kind": "agent", "actor_name": "kgirl", "session_id": None}
            ),
            "diff_or_command_preview": clip_preview(safe_detail, 4096, full_ref),
            "action_digest_sha256": digest,
            "created": now,
            "expires_at": now + ttl,
            "provenance": prov,
            "decision": {
                "state": "pending",
                "decided_by_kind": None,
                "decided_by_actor": None,
                "decided_at": None,
                "auth_channel": None,
                "reason": None,
            },
            "event": threading.Event(),
            "answer": False,
        }
        with self._lock:
            self._pending[aid] = ap
        self.hub.emit("approval", **self._public(ap))
        try:
            signaled = ap["event"].wait(ttl)
            if not signaled and ap["decision"]["state"] == "pending":
                ap["decision"] = {
                    "state": "expired",
                    "decided_by_kind": None,
                    "decided_by_actor": None,
                    "decided_at": time.time(),
                    "auth_channel": None,
                    "reason": "approval request timed out (fail-closed)",
                }
                self._audit(ap, "expired", reason="timeout")
            return bool(ap["answer"])
        finally:
            with self._lock:
                self._pending.pop(aid, None)
            self.hub.emit(
                "approval_done",
                id=aid,
                answer=bool(ap["answer"]),
                state=ap["decision"]["state"],
                action_digest_sha256=digest,
            )

    def decide(
        self,
        aid: str,
        yes: bool,
        *,
        action_digest_sha256: str | None = None,
        decided_by_kind: str = "human",
        decided_by_actor: str = "owner",
        auth_channel: str = "desk_human_nonce",
        reason: str | None = None,
        require_digest: bool = True,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Resolve an approval with human-only, expiry, and exact-digest enforcement."""
        with self._lock:
            ap = self._pending.get(aid)
        if ap is None:
            return False, "not_found", None

        if decided_by_kind != "human":
            self._audit(
                ap,
                "rejected_non_human",
                decided_by_kind=decided_by_kind,
                decided_by_actor=decided_by_actor,
                auth_channel=auth_channel,
                reason=reason or "non-human callers may never approve or decide",
            )
            return False, "forbidden", self._public(ap)

        now = time.time()
        if now > float(ap["expires_at"]):
            with self._lock:
                ap["answer"] = False
                ap["decision"] = {
                    "state": "expired",
                    "decided_by_kind": None,
                    "decided_by_actor": None,
                    "decided_at": now,
                    "auth_channel": None,
                    "reason": "approval expired before decision",
                }
                ap["event"].set()
            self._audit(
                ap,
                "expired",
                decided_by_kind=decided_by_kind,
                decided_by_actor=decided_by_actor,
                auth_channel=auth_channel,
                reason="approval expired before decision",
            )
            return False, "expired", self._public(ap)

        expected = str(ap["action_digest_sha256"])
        supplied = str(action_digest_sha256 or "")
        if require_digest and not hmac.compare_digest(supplied, expected):
            with self._lock:
                ap["answer"] = False
                ap["decision"] = {
                    "state": "invalidated",
                    "decided_by_kind": decided_by_kind,
                    "decided_by_actor": decided_by_actor,
                    "decided_at": now,
                    "auth_channel": auth_channel,
                    "reason": "action_digest_sha256 missing or mismatched; re-prompt required",
                }
                ap["event"].set()
            self._audit(
                ap,
                "invalidated",
                decided_by_kind=decided_by_kind,
                decided_by_actor=decided_by_actor,
                auth_channel=auth_channel,
                reason="action_digest_sha256 mismatch",
            )
            return False, "invalidated", self._public(ap)

        state = "approved" if yes else "denied"
        with self._lock:
            ap["answer"] = bool(yes)
            ap["decision"] = {
                "state": state,
                "decided_by_kind": decided_by_kind,
                "decided_by_actor": decided_by_actor,
                "decided_at": now,
                "auth_channel": auth_channel,
                "reason": reason,
            }
            ap["event"].set()
        self._audit(
            ap,
            state,
            decided_by_kind=decided_by_kind,
            decided_by_actor=decided_by_actor,
            auth_channel=auth_channel,
            reason=reason or "",
        )
        return True, state, self._public(ap)

    def resolve(self, aid: str, yes: bool) -> bool:
        """Backward-compat internal helper (HTTP routes always call decide(..., require_digest=True))."""
        ok, _, _ = self.decide(
            aid,
            yes,
            decided_by_kind="human",
            decided_by_actor="owner",
            auth_channel="internal",
            require_digest=False,
        )
        return ok

    def pending(self) -> list[dict]:
        with self._lock:
            return [self._public(ap) for ap in self._pending.values()]


class DaemonEventBridge:
    """Streams live Hermes Bus & MCP events from the shared `$KGIRL_HOME/agent.sock` daemon into `Console.hub`."""

    def __init__(
        self,
        home: Path,
        hub: Hub,
        *,
        sock_path: Path | None = None,
        poll_s: float = 0.5,
    ):
        self.home = Path(home)
        self.hub = hub
        self.sock_path = sock_path
        self.poll_s = max(0.02, float(poll_s))
        self.last_seq = 0
        # attach at the daemon's live cursor so we don't replay its whole event history
        sock = self._socket()
        if sock.exists():
            from ..agent_service.daemon import daemon_status

            st = daemon_status(self.home, sock_path=sock, timeout=0.6)
            if st.get("running"):
                self.last_seq = int(st.get("event_seq") or 0)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="console-daemon-bridge"
        )
        self._thread.start()

    def _socket(self) -> Path:
        if self.sock_path is not None:
            return self.sock_path
        raw = os.environ.get("KGIRL_AGENT_SOCKET", "").strip()
        return Path(raw).expanduser() if raw else (self.home / "agent.sock")

    def _run(self) -> None:
        from ..agent_service.daemon import daemon_events

        while not self._stop.is_set():
            sock = self._socket()
            if sock.exists():
                res = daemon_events(
                    self.home,
                    since_seq=self.last_seq,
                    limit=100,
                    sock_path=sock,
                    timeout=0.6,
                )
                if res.get("running"):
                    for ev in res.get("events") or []:
                        seq = int(ev.get("seq") or 0)
                        if seq > self.last_seq:
                            self.last_seq = seq
                        self.hub.emit("daemon", event=ev)
                        self.hub.emit(
                            "bus",
                            origin="daemon",
                            seq=ev.get("seq"),
                            topic=ev.get("topic"),
                            sender=ev.get("sender"),
                            payload=ev.get("payload"),
                            id=ev.get("id"),
                            correlation_id=ev.get("correlation_id"),
                        )
                else:
                    self.last_seq = 0  # reset cursor if daemon restarted
            self._stop.wait(self.poll_s)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)


class Console:
    """One Assistant, one shared workspace, a Mind per conversation plus one for direct tool calls."""

    def __init__(
        self,
        a: Assistant,
        workspace_root: Path | None = None,
        auto_edit: bool = False,
        enable_desktop: bool | None = None,
        full_exec: bool | None = None,
        daemon_bridge: bool = True,
        daemon_sock: Path | None = None,
        daemon_poll_s: float = 0.5,
    ):
        self.a = a
        # Per-launch secret the page must echo on every /api call. A cross-site page cannot read it
        # (same-origin only), so it cannot forge a request even though the browser would send cookies.
        self.token = secrets.token_urlsafe(32)
        self.hub = Hub()
        # Deliberate CSPRNG allowance for the human-only approval nonce; never exported to env/MCP.
        self.human_nonce = secrets.token_urlsafe(32)
        self.code_root = Path(__file__).resolve().parents[4]
        self.provenance = compute_provenance(a.home, code_root=self.code_root)
        self.ledger = JobLedger(a.home / "console_jobs.db")
        self.jobs = JobManager(
            self.hub,
            ledger=self.ledger,
            workspace=str(workspace_root or ""),
            provenance=self.provenance,
        )
        self.approvals = Approvals(
            self.hub,
            audit_cb=self.ledger.record_approval_audit,
            provenance=self.provenance,
        )
        self.store = ConversationStore(a.home / "conversations.db")
        from ..mind.desktop import DesktopController, user_exec_enabled

        self.full_exec = user_exec_enabled() if full_exec is None else bool(full_exec)
        self.workspace = (
            Workspace(
                workspace_root,
                confirm=self._confirm,
                auto_edit=auto_edit,
                notify=lambda text: self.hub.emit("workspace", text=text),
                full_exec=self.full_exec,
            )
            if workspace_root is not None
            else None
        )
        use_desktop = (
            (os.environ.get("KGIRL_NO_DESKTOP") != "1")
            if enable_desktop is None
            else bool(enable_desktop)
        )
        if use_desktop:
            self.desktop = DesktopController(
                confirm=self._confirm,
                auto_approve=auto_edit,
                full_exec=self.full_exec,
                cwd=workspace_root or Path.home(),
                notify_cb=lambda text: self.hub.emit("workspace", text=text),
            )
        else:
            self.desktop = None
        self.search_lock = (
            threading.Lock()
        )  # retriever pipes are shared subprocess streams
        self._lock = threading.Lock()
        self._minds: dict[int, Mind] = {}
        self._chat_locks: dict[int, threading.Lock] = {}
        self._ops: Mind | None = None
        self._mcp = None
        self.retriever = None
        try:
            from ..atlas.retrieval import Retriever

            try:  # the hardware lane's from_env(home) finds <home>/chunks/all/ without env vars
                self.retriever = Retriever.from_env(a.home)
            except TypeError:
                self.retriever = Retriever.from_env()
        except Exception:  # noqa: BLE001 - an unconfigured index is a state the UI shows, not a crash
            self.retriever = None
        self._bus_sub_token = a.bus.subscribe("*", self._on_bus, name="console")
        self.daemon_bridge = (
            DaemonEventBridge(
                a.home, self.hub, sock_path=daemon_sock, poll_s=daemon_poll_s
            )
            if daemon_bridge
            else None
        )

    def _on_bus(self, env) -> None:
        self.hub.emit(
            "bus",
            topic=env.topic,
            sender=env.sender,
            payload=env.payload,
            id=env.id,
            correlation_id=env.correlation_id,
        )

    def mind(self, conv_id: int) -> Mind:
        with self._lock:
            m = self._minds.get(conv_id)
            if m is None:
                m = Mind(
                    self.a,
                    store=self.store,
                    workspace=self.workspace,
                    desktop=self.desktop,
                )
                self._minds[conv_id] = m
                self._chat_locks[conv_id] = threading.Lock()
            return m

    def chat_lock(self, conv_id: int) -> threading.Lock:
        with self._lock:
            return self._chat_locks.setdefault(conv_id, threading.Lock())

    def ops(self) -> Mind:
        """The Mind behind direct tool calls (Specialists, Forge): owns the console's last_task/last_build."""
        with self._lock:
            if self._ops is None:
                self._ops = Mind(
                    self.a,
                    store=self.store,
                    workspace=self.workspace,
                    desktop=self.desktop,
                )
            return self._ops

    def set_full_exec(self, enabled: bool) -> str:
        self.full_exec = bool(enabled)
        if self.workspace is not None:
            self.workspace.full_exec = self.full_exec
        if self.desktop is not None:
            self.desktop.full_exec = self.full_exec
        with self._lock:
            for m in self._minds.values():
                if m.workspace is not None:
                    m.workspace.full_exec = self.full_exec
                if m.desktop is not None:
                    m.desktop.full_exec = self.full_exec
        mode = (
            "full user execution (shell operators, git/dev commands enabled; secrets still shielded)"
            if self.full_exec
            else "guarded"
        )
        return f"execution mode: {mode}"

    def attach_workspace(self, path: str | Path) -> str:
        target = (
            self.desktop._resolve_local_path(path, must_exist=True)
            if self.desktop is not None
            else Path(path).expanduser().resolve()
        )
        if not target.is_dir():
            raise WorkspaceError(f"{target} is not a directory")
        auto = (
            self.workspace.auto_edit
            if self.workspace is not None
            else (self.desktop.auto_approve if self.desktop else False)
        )
        self.workspace = Workspace(
            target,
            confirm=self._confirm,
            auto_edit=auto,
            notify=lambda text: self.hub.emit("workspace", text=text),
            full_exec=self.full_exec,
        )
        if self.desktop is not None:
            self.desktop.set_cwd(target)
        with self._lock:
            for m in self._minds.values():
                m.workspace = self.workspace
            if self._ops is not None:
                self._ops.workspace = self.workspace
        branch = self.workspace.branch()
        return f"workspace attached: {target}" + (
            f" (branch {branch})" if branch else ""
        )

    # ------------------------------------------------------------------ shared operations
    # The web console and the `kgirl ui` TUI both start work through these, so a job looks the same
    # (kind, label, result shape) whichever surface started it.

    def search(self, query: str, limit: int = 10) -> dict:
        """Symbols from the Atlas plus chunks from the retriever index, when one is configured."""
        limit = max(1, min(30, int(limit)))
        with self.search_lock:
            symbols = [plain(h) for h in self.a.atlas.search(query, limit=limit)]
            chunks = (
                [
                    {**plain(h), "cite": h.cite()}
                    for h in self.retriever.search(query, limit=limit)
                ]
                if self.retriever is not None
                else []
            )
        return {"symbols": symbols, "chunks": chunks}

    def rules(self) -> dict:
        """The standing rules: active preferences the mind-rules lane's is_rule() marks as rules.
        Read-only — editing stays with kgirl soup. Without that lane, available is False."""
        try:
            from ..mind.rules import is_rule
        except ImportError:
            return {"available": False, "rules": []}
        rules = [
            {"id": f.id, "text": f.text, "scope": f.scope}
            for f in self.a.soup.all(status="active", kind="preference")
            if is_rule(f.text)
        ]
        return {"available": True, "rules": rules}

    def chat_job(self, cid: int, text: str) -> Job:
        mind, lock = self.mind(cid), self.chat_lock(cid)

        def run(emit):
            with lock:
                before = self.store.last(cid)
                reply = mind.chat(
                    cid,
                    text,
                    on_text=lambda d: emit("delta", text=d),
                    on_event=lambda s: emit("status", text=s),
                )
                tools = self.store.turns(
                    cid, since_id=before.id if before else 0, roles=("tool",)
                )
            audit = [e for t in tools for e in _dicts(t.meta.get("audit"))]
            return {
                "text": reply.text,
                "conv_id": reply.conv_id,
                "recalled": reply.recalled,
                "tools": plain(reply.tools),
                "stored": reply.stored,
                "verdict": reply.verdict,
                **answer_meta(self.store.last(cid, "assistant")),
                "audit": audit,
            }

        return self.jobs.start("chat", text[:80], run, heavy=True)

    def task_job(self, mind: Mind, args: dict) -> Job:
        goal = str(args.get("goal", "")).strip()
        if not goal:
            raise ValueError("task needs a goal")

        def run(emit):
            mind.last_task = None
            emit("status", text="sandboxed specialists working the goal")
            with episode(
                getattr(self.a, "bus", None),
                "task",
                getattr(mind, "_conv", 0) or 0,
                "smith",
            ):
                text = mind.call_tool(
                    "task", args, on_event=lambda s: emit("status", text=s)
                )
            if mind.last_task is not None:
                res, root = mind.last_task
                return {**swarm_dict(res, str(root)), "text": text}
            return {"text": text, "winner": None, "files": []}

        return self.jobs.start("task", goal[:80], run, heavy=True)

    def build_job(
        self,
        spec: str,
        candidates: int = 6,
        allow_io: bool = False,
        kind: str = "build",
    ) -> Job:
        if not spec.strip():
            raise ValueError("build needs a spec")

        def run(emit):
            emit("status", text="tests first, several candidates, agreement selection")
            with episode(getattr(self.a, "bus", None), "build", 0, "build"):
                res = (
                    self.ops()
                    .builder(n_impl=max(2, min(8, candidates)), allow_io=allow_io)
                    .build(spec)
                )
            self.ops().last_build = res
            return build_dict(res)

        return self.jobs.start(kind, spec[:80], run, heavy=True)

    def write_job(self, mind: Mind, args: dict) -> Job:
        brief = str(args.get("brief", "")).strip()
        if not brief:
            raise ValueError("write needs a brief")

        def run(emit):
            text = mind.call_tool(
                "write", args, on_event=lambda s: emit("status", text=s)
            )
            body, draft = split_draft_footer(text)
            return {"markdown": body, "draft": draft}

        return self.jobs.start("write", brief[:80], run, heavy=True)

    def drafts(self, conv_id: int | None = None) -> dict:
        """Saved writer drafts, newest first, when the mind keeps them (the voice lane); else available=False."""
        lister = getattr(self.ops(), "drafts", None)
        if not callable(lister):
            return {"available": False, "drafts": []}
        return {
            "available": True,
            "drafts": [
                {"id": i, "conv_id": c, "title": t, "progress": p}
                for i, c, t, p in lister(conv_id)
            ],
        }

    def resume_draft_job(self, draft_id: int) -> Job:
        """Continue draft `draft_id` where it stopped, as a write job (the result carries the draft id)."""
        mind = self.ops()
        if not callable(getattr(mind, "drafts", None)):
            raise ValueError("this build keeps no drafts")

        def run(emit):
            draft, art = mind.write(
                0, "", resume=draft_id, progress=lambda s: emit("status", text=s)
            )
            return {"markdown": draft.markdown(), "draft": art}

        return self.jobs.start("write", f"resume draft #{draft_id}", run, heavy=True)

    def context(self, conv_id: int) -> dict:
        """What the latest prompt of a conversation held (the voice lane's prompt budget), or available=False."""
        mind = self.mind(conv_id)
        report = getattr(mind, "context_report", None)
        last = self.store.last(conv_id, "assistant")
        budget = answer_meta(last)["budget"] if last else None
        if not callable(report):
            return {"available": False, "budget": budget, "report": ""}
        return {"available": True, "budget": budget, "report": report(conv_id)}

    def doctor(self) -> dict:
        """The read-only health checks of `kgirl doctor` (the guard lane), called in-process; available=False
        without that lane. Blocking (a few local probes with short timeouts)."""
        try:
            from ..doctor import collect
        except ImportError:
            return {"available": False, "checks": []}
        return {"available": True, "checks": [plain(c) for c in collect(self.a.home)]}

    def set_verify(self, command: str) -> str | None:
        """The command that proves a swarm's change, for every Mind here (None clears it)."""
        cmd = shlex.split(command) if command.strip() else None
        with self._lock:
            minds = list(self._minds.values()) + ([self._ops] if self._ops else [])
        for m in minds:
            m.verify_cmd = cmd
        self.ops().verify_cmd = cmd
        return shlex.join(cmd) if cmd else None

    def allow(self, command: str) -> list[str]:
        """Let kgirl run `command` in the workspace without asking, for this session. Returns the allowed list."""
        if self.desktop is not None:
            self.desktop.allow(command)
        if self.workspace is None:
            raise ValueError("no workspace attached")
        self.workspace.allow(command)
        return [shlex.join(x) for x in self.workspace.allowed_commands()]

    def open_app(self, app_name: str, uri: str | None = None) -> str:
        if self.desktop is None:
            raise ValueError("desktop workstation tools are disabled")
        return self.desktop.open_app(app_name, uri=uri)

    def media(
        self, action: str = "status", player: str | None = None, uri: str | None = None
    ) -> str:
        if self.desktop is None:
            raise ValueError("desktop workstation tools are disabled")
        return self.desktop.media(action=action, player=player, uri=uri)

    def volume(self, spec: str = "") -> str:
        if self.desktop is None:
            raise ValueError("desktop workstation tools are disabled")
        raw = (spec or "").strip().lower()
        if not raw or raw == "status":
            return self.desktop.volume("status")
        if raw in ("up", "down", "mute", "unmute", "toggle_mute", "toggle"):
            return self.desktop.volume(raw)
        num = raw.rstrip("%")
        return self.desktop.volume("set", float(num))

    def _confirm(
        self,
        question: str,
        detail: str,
        *,
        action_kind: str = "workspace_action",
        target: str = "",
    ) -> bool:
        """The workspace's approval callback: ask the person, without holding the heavy lock while they decide."""
        ws_root = str(self.workspace.root) if self.workspace is not None else ""
        with self.jobs.released_heavy():
            return self.approvals.ask(
                question,
                detail,
                action_kind=action_kind,
                target=target,
                workspace=ws_root,
                provenance=self.provenance,
            )

    def desk_lanes(
        self, project: str | None = None, porter_db: Path | None = None
    ) -> dict[str, Any]:
        """Read-only 4-lane Workspace Desk snapshot (Claude Code, Antigravity, Codex, Qwen Code)."""
        db_path = porter_db or Path(
            os.environ.get("AURIC_PORTER_DB")
            or Path.home() / ".local" / "share" / "auric" / "porter.sqlite"
        )
        canonical_lanes = ("claude-code", "antigravity", "codex", "qwen-code")
        lanes: dict[str, dict[str, Any]] = {
            name: {
                "lane": name,
                "sessions": [],
                "claims": [],
                "active_job_ids": [],
                "commit_sha": None,
            }
            for name in canonical_lanes
        }

        def _bucket(agent: str) -> str:
            low = (agent or "").lower()
            if "claude" in low:
                return "claude-code"
            if "anti" in low or "agy" in low:
                return "antigravity"
            if "codex" in low:
                return "codex"
            if "qwen" in low:
                return "qwen-code"
            return low or "other"

        porter_available = db_path.is_file()
        if porter_available:
            now = datetime.now(timezone.utc)
            ttl_s = float(os.environ.get("AURIC_PORTER_TTL_HOURS", 12)) * 3600
            host = socket.gethostname()
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            try:
                where = " WHERE ended IS NULL" + (" AND project=?" if project else "")
                args = (project,) if project else ()
                for r in con.execute(
                    "SELECT * FROM sessions" + where + " ORDER BY last_seen DESC", args
                ):
                    try:
                        seen = datetime.fromisoformat(r["last_seen"])
                        age = round((now - seen).total_seconds())
                        fresh = age <= ttl_s
                    except (ValueError, TypeError):
                        age = None
                        fresh = False
                    if not fresh:
                        continue
                    claims = [
                        dict(c)
                        for c in con.execute(
                            "SELECT path, intent FROM claims WHERE session=? ORDER BY path",
                            (r["id"],),
                        )
                    ]
                    key = _bucket(str(r["agent"] or ""))
                    if key not in lanes:
                        continue
                    lanes[key]["sessions"].append(
                        {
                            "id": r["id"],
                            "agent": r["agent"],
                            "project": r["project"],
                            "task": r["task"],
                            "age_s": age,
                            "host": r["host"],
                            "local_host": r["host"] == host,
                            "claims": claims,
                        }
                    )
                    lanes[key]["claims"].extend(claims)
            except sqlite3.Error:
                porter_available = False
            finally:
                con.close()

        jobs_list = self.jobs.list(limit=100)
        commits_seen: set[str] = set()
        if (
            self.provenance.get("commit_sha")
            and self.provenance["commit_sha"] != "unknown"
        ):
            commits_seen.add(str(self.provenance["commit_sha"]))
        for j in jobs_list:
            j_commit = (j.get("provenance") or {}).get("commit_sha")
            if j_commit and j_commit != "unknown":
                commits_seen.add(str(j_commit))
            if j.get("status") in ("running", "queued"):
                actor = str(
                    (j.get("origin") or {}).get("actor_name") or j.get("owner") or ""
                )
                key = _bucket(actor)
                if key in lanes:
                    lanes[key]["active_job_ids"].append(j["id"])
                    if j_commit and not lanes[key]["commit_sha"]:
                        lanes[key]["commit_sha"] = j_commit

        return {
            "contract_version": CONTRACT_VERSION,
            "provenance": self.provenance,
            "porter_available": porter_available,
            "porter_db": str(db_path),
            "commit_drift": len(commits_seen) > 1,
            "commits_seen": sorted(commits_seen),
            "pending_approvals": len(self.approvals.pending()),
            "active_jobs": [
                j["id"] for j in jobs_list if j.get("status") in ("running", "queued")
            ],
            "terminal_resolution": resolve_terminal_emulator(),
            "lanes": [lanes[k] for k in canonical_lanes],
        }

    def ask_job(self, question: str, repo: str | None = None) -> Job:
        """A one-shot answer from the indexed repos and memory (`kgirl ask`): no conversation, nothing saved
        to one, no workspace tools. It uses the model, so it waits on the heavy lock like the other jobs."""
        question = question.strip()
        if not question:
            raise ValueError("ask needs a question")

        def run(emit):
            emit("status", text="atlas + memory -> one answer")
            with episode(getattr(self.a, "bus", None), "ask", 0, "chat"):
                ans = self.a.ask(question, repo)
            return {
                "text": ans.text,
                "intent": ans.intent,
                "backend": ans.backend,
                "citations": list(ans.citations),
                "context_tokens": ans.context_tokens,
            }

        return self.jobs.start("ask", question[:80], run, heavy=True)

    def helix_job(
        self,
        task: str,
        budget: int = 4000,
        session: str = "main",
        critic_model: str | None = None,
        critic_host: str | None = None,
        experts: list[str] | None = None,
        lattice: bool = False,
        expect: int | None = None,
    ) -> Job:
        """A HELIX-9 run. The caller vets critic_host (the HTTP layer allows loopback or KGIRL_CRITIC_HOSTS)."""
        task = task.strip()
        if not task:
            raise ValueError("helix run needs a task")

        def run(emit):
            from ..helix.__main__ import render
            from ..helix.harness import Helix, critic_chain
            from ..helix.store import StateStore
            from ..hermes.router import Router

            emit("status", text="experts -> CRITIC -> SYNTHESIST; code keeps the books")
            critic = (
                critic_chain(critic_model, critic_host)
                if critic_model or critic_host
                else None
            )
            with (
                StateStore(self.a.home) as store,
                episode(getattr(self.a, "bus", None), "helix", 0, "chat"),
            ):
                r = Helix(
                    Router.from_env(),
                    store=store,
                    session=session,
                    critic=critic,
                    bus=self.a.bus,
                ).run(task, budget, experts=experts, lattice=lattice, expect=expect)
            return {"result": r, "render": render(r)}

        return self.jobs.start("helix", task[:80], run, heavy=True)

    def subsystem_job(
        self, subsystem: str, action: str, params: dict | None = None
    ) -> Job:
        """Run a bounded, CPU-only, training-safe subsystem action as a durable UI v2 job."""
        sub = str(subsystem or "").strip()
        act = str(action or "").strip() or "status"
        if not sub:
            raise ValueError("subsystem action needs a subsystem name")

        def run(emit):
            return run_subsystem_action(self, sub, act, params=params, emit=emit)

        return self.jobs.start("subsystem", f"{sub}:{act}", run, heavy=False)

    def capabilities(self, code_watch=None) -> dict:
        return capabilities_snapshot(self, code_watch=code_watch)

    def keymap(self) -> list[dict]:
        return list(KEYMAP)

    def repo_map(self, query: str = "", layer: str = "") -> dict:
        return build_repo_map(self, query=query, layer=layer)

    def repo_item(self, rel_path: str) -> dict:
        return inspect_repo_item(self, rel_path)

    def bundled_tools(self) -> list[dict]:
        return _bundled_tools_info()

    def mcp(self):
        with self._lock:
            if self._mcp is None:
                from ..mcp_server import MCPServer

                self._mcp = MCPServer(self.a)
            return self._mcp

    def daemon_bridge_status(self, since_seq: int = 0) -> dict:
        from ..agent_service.daemon import daemon_events, daemon_status

        sock = self.daemon_bridge._socket() if self.daemon_bridge is not None else None
        st = daemon_status(self.a.home, sock_path=sock)
        ev = (
            daemon_events(self.a.home, since_seq=since_seq, limit=100, sock_path=sock)
            if st.get("running")
            else {"seq": 0, "events": []}
        )
        return {
            **st,
            "bridge_enabled": self.daemon_bridge is not None,
            "bridge_cursor": self.daemon_bridge.last_seq
            if self.daemon_bridge is not None
            else 0,
            "events": ev.get("events", []),
        }

    def close(self) -> None:
        if self.daemon_bridge is not None:
            self.daemon_bridge.close()
        try:
            self.a.bus.unsubscribe(self._bus_sub_token)
        except Exception:  # noqa: BLE001
            pass
        # Join in-flight reflections only: end() would force a fresh model reflection per conversation,
        # which is the CLI's /quit behavior, not a server shutdown's.
        with self._lock:
            minds = list(self._minds.values()) + ([self._ops] if self._ops else [])
        for m in minds:
            t = m._reflecting
            if t is not None and t.is_alive():
                t.join(timeout=10)
        self.store.close()
        if getattr(self, "_mcp", None) is not None:
            self._mcp.close()
            self._mcp = None
        if getattr(self, "ledger", None) is not None:
            self.ledger.close()
