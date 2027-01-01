"""Async job handles for kgirl's long tools, so an MCP client never holds a stdio call open for minutes.

    kgirl_job_start(tool="kgirl_build", args={...})  -> job id at once
    kgirl_job_poll(job_id)                           -> queued / running (elapsed, log tail) / done (the result)
    kgirl_job_cancel(job_id)                         -> stops it within seconds
    kgirl_job_list()                                 -> your jobs

Each job runs the same tool function in its own child process (`python -m kgirl.harness.agent_service.jobrun`),
because a model loop in a thread cannot be stopped promptly; cancelling kills the child's process group. At most
`max_heavy` jobs run at once (default 1: one GPU user), the rest wait in order. A job belongs to the caller that
started it: other callers can neither see nor cancel it. Edits a cancelled job already made stay journaled, so
`kgirl_undo` can revert them.

Lifecycle events go on the Hermes Bus as `agent_service.job.start|end|cancel` with job id, tool, caller,
workspace and status, so `kgirl console` / `kgirl ui` can show who is running what.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

JOBABLE = ("kgirl_code", "kgirl_edit", "kgirl_build", "jev_swarm_task")
TERMINAL = ("done", "failed", "cancelled")
KILL_GRACE_S = 3.0


@dataclass
class Job:
    id: str
    tool: str
    caller: str
    workspace: str
    created: float
    session_id: str | None = None
    status: str = "queued"  # queued | running | done | failed | cancelled
    started: float | None = None
    ended: float | None = None
    pid: int | None = None
    error: str = ""
    dir: str = ""
    _proc: Any = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        d = {
            k: getattr(self, k) for k in _PUBLIC
        }  # not asdict(): it would deep-copy the live Popen
        now = time.time()
        d["elapsed_s"] = round(
            ((self.ended or now) - (self.started or now)) if self.started else 0.0, 1
        )
        d["waited_s"] = round((self.started or now) - self.created, 1)
        return d


_PUBLIC = (
    "id",
    "tool",
    "caller",
    "workspace",
    "created",
    "session_id",
    "status",
    "started",
    "ended",
    "pid",
    "error",
)


def default_command(job_dir: Path) -> list[str]:
    return [sys.executable, "-m", "kgirl.harness.agent_service.jobrun", str(job_dir)]


class JobManager:
    def __init__(
        self,
        home: str | os.PathLike,
        *,
        bus=None,
        max_heavy: int = 1,
        command: Callable[[Path], list[str]] = default_command,
        allowed: tuple[str, ...] = JOBABLE,
        ledger_db: Path | None = None,
    ):
        self.home = Path(home)
        self.root = self.home / "agent_service" / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.bus = bus
        self.max_heavy = max(1, int(max_heavy))
        self.command = command
        self.allowed = allowed
        self.ledger_db = (
            Path(ledger_db)
            if ledger_db is not None
            else (self.home / "console_jobs.db")
        )
        self._ledger = None
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="kgirl-jobs"
        )
        self._thread.start()

    # ------------------------------------------------------------------ public API
    def start(self, tool: str, args: dict[str, Any], caller: str) -> dict[str, Any]:
        if tool not in self.allowed:
            raise ValueError(
                f"{tool!r} can't run as a job; jobs run: {', '.join(self.allowed)}"
            )
        args = dict(args or {})
        args.setdefault("caller", caller)
        job = Job(
            id="job_" + secrets.token_hex(5),
            tool=tool,
            caller=caller,
            workspace=str(args.get("workspace") or args.get("repo_path") or ""),
            created=time.time(),
            session_id=str(args.get("_session")) if args.get("_session") else None,
        )
        jdir = self.root / job.id
        jdir.mkdir(parents=True)
        (jdir / "request.json").write_text(
            json.dumps(
                {"tool": tool, "args": args, "home": str(self.home)}, ensure_ascii=False
            )
        )
        job.dir = str(jdir)
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
        self._mirror_ledger("queued", job)
        self._wake.set()
        return {
            "job_id": job.id,
            "status": job.status,
            "queued_behind": self._running_count(),
        }

    def poll(
        self,
        job_id: str,
        caller: str,
        log_tail: int = 1500,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        job = self._own(job_id, caller, session_id)
        out = job.public()
        jdir = Path(job.dir)
        if job.status == "done":
            out["result"] = _read_result(jdir).get("text", "")
        elif job.status == "failed":
            out["error"] = job.error or _read_result(jdir).get("error", "")
        log = jdir / "log.txt"
        if log_tail and log.exists() and job.status != "done":
            out["log_tail"] = log.read_text(errors="replace")[-log_tail:]
        return out

    def cancel(
        self, job_id: str, caller: str, session_id: str | None = None
    ) -> dict[str, Any]:
        job = self._own(job_id, caller, session_id)
        with self._lock:
            if job.status in TERMINAL:
                return job.public()
            proc, was = job._proc, job.status
            job.status = "cancelled"
            job.ended = time.time()
        if was == "running" and proc is not None:
            _kill_group(proc)
        self._emit("cancel", job)
        self._wake.set()
        return job.public()

    def list(self, caller: str, session_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            return [
                self._jobs[j].public()
                for j in self._order
                if self._jobs[j].caller == caller
                and (
                    not self._jobs[j].session_id
                    or self._jobs[j].session_id == session_id
                )
            ]

    def close(self) -> None:
        self._stop = True
        self._wake.set()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=5)  # no launch may start after this point
        with self._lock:
            live = [
                j
                for j in self._jobs.values()
                if j.status == "running" and j._proc is not None
            ]
        for job in live:
            _kill_group(job._proc)
        if self._ledger is not None:
            try:
                self._ledger.close()
            except Exception:  # noqa: BLE001
                pass
            self._ledger = None

    # ------------------------------------------------------------------ internals
    def _mirror_ledger(self, status: str, job: Job, result: Any = None) -> None:
        """Mirror daemon/MCP lifecycle events into the unified console_jobs.db JobLedger."""
        try:
            if self._ledger is None:
                from ..console.store import JobLedger

                self._ledger = JobLedger(self.ledger_db, recover=False)
            prov = None
            try:
                from ..console.core import compute_provenance

                prov = compute_provenance(
                    self.home, code_root=Path(__file__).resolve().parents[4]
                )
            except Exception:  # noqa: BLE001
                prov = {}
            ledger_id = "job_mcp_" + job.id.removeprefix("job_")
            self._ledger.record_external_event(
                ledger_id,
                "mcp",
                f"{job.tool} ({job.caller})",
                status,
                time.time(),
                workspace=job.workspace,
                owner=job.caller,
                provenance=prov,
                origin={
                    "lens": "mcp",
                    "actor_kind": "agent",
                    "actor_name": job.caller,
                    "session_id": job.session_id,
                    "porter_session": None,
                },
                payload=job.public(),
                error=job.error,
                result=result,
                ended=job.ended,
            )
        except Exception:  # noqa: BLE001 - observers must never break a job
            pass

    def _own(self, job_id: str, caller: str, session_id: str | None = None) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if (
            job is None
            or job.caller != caller
            or (job.session_id is not None and job.session_id != session_id)
        ):
            raise KeyError(f"no job {job_id!r} for caller {caller!r}")
        return job

    def _running_count(self) -> int:
        with self._lock:
            return sum(j.status == "running" for j in self._jobs.values())

    def _emit(self, what: str, job: Job) -> None:
        res = (
            _read_result(Path(job.dir))
            if what == "end" and job.status == "done" and job.dir
            else None
        )
        self._mirror_ledger(job.status, job, result=res)
        if self.bus is None:
            return
        try:
            self.bus.publish(
                f"agent_service.job.{what}", job.public(), sender="agent_service"
            )
        except Exception:  # noqa: BLE001 - observers must never break a job
            pass

    def _launch(self, job: Job) -> None:
        jdir = Path(job.dir)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
        with self._lock:
            if (
                job.status != "starting" or self._stop
            ):  # cancelled (or shutting down) before launch
                return
            log = open(jdir / "log.txt", "ab")
            try:
                proc = subprocess.Popen(
                    self.command(jdir),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=env,
                    start_new_session=True,
                )
            except OSError as exc:
                job.status, job.error, job.ended = (
                    "failed",
                    f"could not start: {exc}",
                    time.time(),
                )
                proc = None
            finally:
                log.close()
            if proc is not None:
                job._proc, job.pid, job.status, job.started = (
                    proc,
                    proc.pid,
                    "running",
                    time.time(),
                )
        self._emit("start" if proc is not None else "end", job)

    def _loop(self) -> None:
        while not self._stop:
            self._wake.wait(0.25)
            self._wake.clear()
            finished: list[Job] = []
            with self._lock:
                for job in self._jobs.values():
                    if (
                        job.status == "running"
                        and job._proc is not None
                        and job._proc.poll() is not None
                    ):
                        res = _read_result(Path(job.dir))
                        job.ended = time.time()
                        if res.get("ok"):
                            job.status = "done"
                        else:
                            job.status = "failed"
                            job.error = (
                                res.get("error")
                                or f"exited with code {job._proc.returncode}"
                            )
                        finished.append(job)
                running = sum(j.status == "running" for j in self._jobs.values())
                ready = [
                    self._jobs[j]
                    for j in self._order
                    if self._jobs[j].status == "queued"
                ]
                to_start = ready[: max(0, self.max_heavy - running)]
                for job in to_start:
                    job.status = "starting"
            for job in finished:
                self._emit("end", job)
            for job in to_start:
                self._launch(job)


def _read_result(jdir: Path) -> dict[str, Any]:
    try:
        return json.loads((jdir / "result.json").read_text())
    except (OSError, ValueError):
        return {}


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGTERM the job's whole process group, then SIGKILL after a short grace period."""
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    for sig, wait in ((signal.SIGTERM, KILL_GRACE_S), (signal.SIGKILL, 1.0)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue
