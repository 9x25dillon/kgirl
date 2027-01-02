"""Core autonomous coding agent and workspace gateway service (`CodingService`).

Provides one unified engine backing both MCP tools (used by Claude Code, Antigravity,
Codex, and Qwen Code) and `kgirl agent` CLI commands:

Direct workspace gateway (fast, deterministic, zero-LLM, audited + undoable):
- `read`, `ls`, `grep`, `patch`, `write`, `run`, `diff`, `undo`, `apply`

Autonomous local coding agent (serialized cleanly over the single GPU slot):
- `code`           multi-step local Mind + Workspace coding loop (complete/edit/write/alter/extend/fix)
- `edit_file_spec` spec-first multi-candidate Builder `--edit` with existing + generated tests
- `build_module`   spec-first module / multi-file Builder with optional journaled write
- `swarm_task`     upgraded Jev swarm working on any validated project worktree
- `status`         live service health, GPU gate, active jobs, journal & staged patches
"""

from __future__ import annotations

import json
import os
import secrets
import shlex
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ...access_rules import restricted_path
from ..assistant import Assistant
from ..atlas.secrets import secret_reason
from ..atlas.store import SKIP_DIRS
from ..console.core import gpu_status
from ..llm.gpu import gpu_busy, slots as gpu_slots
from ..mind import Mind
from ..mind.build_spec import atlas_context
from ..mind.mind import episode
from ..mind.workspace import WorkspaceError
from ..util import clip
from .policy import (
    CommandPolicy,
    agent_enabled,
    apply_enabled,
    build_enabled,
    diff_only_mode,
    safe_exec_enabled,
    validate_workspace_root,
)
from .risk_gate import changes_by_path, render as render_risk, risk_flags
from .workspaces import JournalStore, WorkspaceRegistry, unified_diff_text

MAX_SANDBOX_FILE_BYTES = 5 * 1024 * 1024
DIFF_CLIP_CHARS = 24_000


def verify_allowlist() -> list[list[str]]:
    """Verify commands the user allows over MCP: KGIRL_VERIFY_ALLOWLIST, commands separated by ';'."""
    return [shlex.split(c) for c in os.environ.get("KGIRL_VERIFY_ALLOWLIST", "").split(";") if c.strip()]


def verify_refusal(allowed: list[list[str]]) -> str:
    if not allowed:
        return (
            "verify command refused: KGIRL_VERIFY_ALLOWLIST allows no verify command over MCP, and without one "
            "the swarm rejects every unverified DONE; ask the user to allow one (commands separated by ';')"
        )
    choices = ", ".join(json.dumps(shlex.join(c)) for c in allowed)
    return f"verify command is not in KGIRL_VERIFY_ALLOWLIST; pass verify exactly as one of: {choices}"


def _copy_workspace_sandbox(src: Path) -> Path:
    """Create an isolated temp copy of `src` for preview/diff-first autonomous runs."""
    dst = Path(tempfile.mkdtemp(prefix="kgirl-agent-sandbox-"))
    for dirpath, dirnames, filenames in os.walk(src):
        rel_dir = Path(dirpath).relative_to(src)
        dirnames[:] = [
            d for d in dirnames
            if d not in SKIP_DIRS and d != ".git" and not (Path(dirpath) / d).is_symlink()
        ]
        target_dir = dst / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            sp = Path(dirpath) / fn
            if sp.is_symlink() or restricted_path(sp):
                continue
            try:
                if sp.stat().st_size > MAX_SANDBOX_FILE_BYTES:
                    continue
                shutil.copy2(sp, target_dir / fn)
            except OSError:
                continue
    return dst


def _diff_sandbox_changes(src: Path, sandbox: Path, touched_rels: list[str]) -> dict[str, tuple[str | None, str]]:
    """Collect `(orig_text_or_None, new_text)` for every file modified or created inside `sandbox`."""
    files: dict[str, tuple[str | None, str]] = {}
    for rel in sorted(set(touched_rels)):
        s_file = sandbox / rel
        o_file = src / rel
        if restricted_path(s_file) or restricted_path(o_file) or not s_file.is_file():
            continue
        try:
            after = s_file.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        before: str | None = None
        if o_file.is_file():
            try:
                before = o_file.read_bytes().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
        if before != after:
            files[rel] = (before, after)
    return files


class CodingService:
    """Shared stateful coding engine for MCP, Unix-socket daemon, and CLI."""

    def __init__(
        self,
        assistant: Assistant,
        *,
        journal: JournalStore | None = None,
        policy: CommandPolicy | None = None,
        allow_agent: bool | None = None,
        mode: str = "standalone",
    ):
        self.a = assistant
        self.journal = journal or JournalStore(assistant.home / "agent_service" / "journal.db")
        self.policy = policy or CommandPolicy()
        self.registry = WorkspaceRegistry(self.journal, self.policy)
        self._allow_agent = allow_agent
        self.mode = mode
        self.started_at = time.time()
        self._heavy_lock = threading.Lock()
        self._jobs_lock = threading.Lock()
        self._active_jobs: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        if getattr(self, "_jobs", None) is not None:
            self._jobs.close()
        self.journal.close()

    @property
    def jobs(self):
        """Async job handles for the long tools (created on first use: no thread until a job is started)."""
        if getattr(self, "_jobs", None) is None:
            from .jobs import JobManager
            self._jobs = JobManager(self.a.home, bus=getattr(self.a, "bus", None))
        return self._jobs

    def _agent_allowed(self) -> bool:
        return agent_enabled() if self._allow_agent is None else self._allow_agent

    def _require_agent(self, tool_name: str) -> None:
        if not self._agent_allowed():
            raise PermissionError(
                f"{tool_name} over MCP needs KGIRL_MCP_AGENT=1 (enabled by default in ~/.local/bin/kgirl)"
            )

    @contextmanager
    def _track_job(self, kind: str, workspace: str, caller: str, summary: str) -> Iterator[str]:
        job_id = "j_" + secrets.token_hex(4)
        info = {
            "id": job_id,
            "kind": kind,
            "workspace": workspace,
            "caller": caller,
            "summary": clip(summary, 140),
            "started_at": time.time(),
            "state": "queued",
        }
        with self._jobs_lock:
            self._active_jobs[job_id] = info
        self.a.bus.publish("agent_service.heavy.queued", dict(info), sender=caller or "agent_service")
        try:
            with self._heavy_lock:
                with self._jobs_lock:
                    info["state"] = "running"
                self.a.bus.publish("agent_service.heavy.start", dict(info), sender=caller or "agent_service")
                yield job_id
        finally:
            with self._jobs_lock:
                self._active_jobs.pop(job_id, None)
            self.a.bus.publish(
                "agent_service.heavy.end",
                {**info, "state": "done", "ended_at": time.time()},
                sender=caller or "agent_service",
            )

    def _repo_name_for(self, root: Path) -> str | None:
        resolved = root.resolve()
        for r in self.a.atlas.repos():
            try:
                if Path(r["root"]).resolve() == resolved:
                    return r["name"]
            except OSError:
                continue
        # Fall back to matching git repo/folder name when working in a worktree like ~/work/kgirl-agent
        name = resolved.name.lower()
        for r in self.a.atlas.repos():
            if r["name"].lower() == name or name.startswith(r["name"].lower() + "-"):
                return r["name"]
        return None

    def find_symbol(self, workspace: str, name: str, *, limit: int = 40) -> str:
        """Where `name` (func, Class.method, or path::qualname) is defined in this workspace NOW: files changed
        since the last `kgirl index` are re-read from disk (live overlay); unchanged files come from the index."""
        from ..atlas.overlay import LiveOverlay

        resolved = validate_workspace_root(workspace)
        overlays = self.__dict__.setdefault("_overlays", {})
        ov = overlays.get(resolved)
        if ov is None:
            ov = overlays[resolved] = LiveOverlay(self.a.atlas, self._repo_name_for(resolved), resolved)
        stats = ov.refresh()
        hits = ov.lookup(name)
        head = (f"kgirl_find_symbol {name!r} in {resolved} (index repo: {ov.repo or 'none'}; "
                f"{stats['changed']} changed / {stats['deleted']} deleted files read live): {len(hits)} definition(s)")
        if not hits:
            return head
        lines = [head] + [f"- {h.path}:{h.line}-{h.end_line} {h.kind} {h.qualname}{h.signature and ' ' + h.signature}"
                          f"  [{'live' if h.live else 'indexed'}]" for h in hits[:limit]]
        if len(hits) > limit:
            lines.append(f"... {len(hits) - limit} more; narrow with path::name")
        return "\n".join(lines)

    # ------------------------------------------------------------------ direct workspace gateway

    def read(
        self,
        path: str,
        *,
        workspace: str | None = None,
        repo: str | None = None,
        start: int = 1,
        end: int | None = None,
    ) -> str:
        if workspace:
            ws = self.registry.workspace(workspace, write=False)
            return ws.read(path, start, end)
        if repo:
            text = self.a.atlas.read_source(repo, path, start, end or start + 120)
            why = secret_reason(path, text)
            if why:
                raise PermissionError(f"{repo}:{path} looks like it holds a secret ({why}); refused")
            return text
        raise ValueError("kgirl_read requires either `workspace` (project folder) or `repo` (indexed Atlas repo)")

    def ls(self, workspace: str, path: str = ".", depth: int = 2, limit: int = 200) -> str:
        ws = self.registry.workspace(workspace, write=False)
        return ws.ls(path, depth=depth, limit=limit)

    def grep(self, workspace: str, pattern: str, path: str = ".", limit: int = 50) -> str:
        ws = self.registry.workspace(workspace, write=False)
        return ws.grep(pattern, path=path, limit=limit)

    def patch(
        self,
        workspace: str,
        path: str,
        search: str,
        replace: str,
        *,
        caller: str = "mcp",
        porter_session: str | None = None,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> str:
        if not dry_run and not diff_only_mode():
            self._require_agent("kgirl_patch")
        res = self.registry.patch_file(
            workspace,
            path,
            search,
            replace,
            caller=caller,
            porter_session=porter_session,
            session_id=session_id,
            dry_run=dry_run,
        )
        if not res.get("changed"):
            return res.get("message", f"{path}: no change")
        if res.get("applied"):
            return (
                f"patched {res['path']} (change #{res['change_id']}; revert with kgirl_undo)\n\n"
                f"```diff\n{clip(res['diff'], DIFF_CLIP_CHARS).rstrip()}\n```"
            )
        return (
            f"staged patch {res['patch_id']} for {res['path']} (not applied yet; apply with kgirl_apply)\n\n"
            f"```diff\n{clip(res['diff'], DIFF_CLIP_CHARS).rstrip()}\n```"
        )

    def patch_symbol(
        self,
        workspace: str,
        path: str,
        symbol: str,
        replacement: str,
        *,
        caller: str = "mcp",
        porter_session: str | None = None,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> str:
        """Replace one named definition (`func`, `Class.method`, `Outer.Inner.method`) in a Python or JS/TS file."""
        if not dry_run and not diff_only_mode():
            self._require_agent("kgirl_patch_symbol")
        res = self.registry.patch_symbol_file(
            workspace, path, symbol, replacement, caller=caller, porter_session=porter_session,
            session_id=session_id, dry_run=dry_run,
        )
        if not res.get("changed"):
            return res.get("message", f"{path}: no change")
        if res.get("applied"):
            return (
                f"replaced {symbol} in {res['path']} (change #{res['change_id']}; revert with kgirl_undo)\n\n"
                f"```diff\n{clip(res['diff'], DIFF_CLIP_CHARS).rstrip()}\n```"
            )
        return (
            f"staged patch {res['patch_id']} replacing {symbol} in {res['path']} (apply with kgirl_apply)\n\n"
            f"```diff\n{clip(res['diff'], DIFF_CLIP_CHARS).rstrip()}\n```"
        )

    def write(
        self,
        workspace: str,
        path: str,
        content: str,
        *,
        caller: str = "mcp",
        porter_session: str | None = None,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> str:
        if not dry_run and not diff_only_mode():
            self._require_agent("kgirl_write")
        res = self.registry.write_file(
            workspace,
            path,
            content,
            caller=caller,
            porter_session=porter_session,
            session_id=session_id,
            dry_run=dry_run,
        )
        if not res.get("changed"):
            return res.get("message", f"{path}: no change")
        verb = "created" if res.get("created") else "wrote"
        if res.get("applied"):
            return (
                f"{verb} {res['path']} (change #{res['change_id']}; revert with kgirl_undo)\n\n"
                f"```diff\n{clip(res['diff'], DIFF_CLIP_CHARS).rstrip()}\n```"
            )
        return (
            f"staged patch {res['patch_id']} for {res['path']} (not applied yet; apply with kgirl_apply)\n\n"
            f"```diff\n{clip(res['diff'], DIFF_CLIP_CHARS).rstrip()}\n```"
        )

    def run(self, workspace: str, command: str, *, timeout: float = 120.0, caller: str = "mcp") -> str:
        ws = self.registry.workspace(
            workspace,
            write=False,
            caller=caller,
            tool_tag="kgirl_run",
            run_timeout=max(1.0, min(600.0, float(timeout))),
        )
        return ws.run(command)

    def diff(self, workspace: str, since_id: int | None = None) -> str:
        return self.registry.diff_workspace(workspace, since_id=since_id)

    def undo(self, workspace: str, steps: int = 1, *, caller: str = "mcp", porter_session: str | None = None,
             session_id: str | None = None, allow_cross_session: bool = False) -> str:
        self._require_agent("kgirl_undo")
        return self.registry.undo_workspace(workspace, steps=steps, caller=caller, porter_session=porter_session,
                                            session_id=session_id, allow_cross_session=allow_cross_session)

    def apply(self, patch_id: str, *, caller: str = "mcp", porter_session: str | None = None,
              session_id: str | None = None, allow_cross_session: bool = False) -> str:
        self._require_agent("kgirl_apply")
        res = self.registry.apply_patch(patch_id, caller=caller, porter_session=porter_session,
                                        session_id=session_id, allow_cross_session=allow_cross_session)
        if res["conflicts"]:
            return (
                f"patch {patch_id} NOT applied due to conflicts (files changed since staging): "
                + ", ".join(res["conflicts"])
            )
        if not res["applied"]:
            return f"patch {patch_id}: nothing changed"
        ids = ", ".join(f"#{i}" for i in res["change_ids"])
        return (
            f"applied patch {patch_id} to {res['workspace']}: {', '.join(res['applied'])} "
            f"(changes {ids}; revert with kgirl_undo)\n\n"
            f"```diff\n{clip(res['diff'], DIFF_CLIP_CHARS).rstrip()}\n```"
        )

    # ------------------------------------------------------------------ autonomous coding agent

    def code(
        self,
        goal: str,
        workspace: str,
        *,
        files: list[str] | None = None,
        verify: str | None = None,
        apply: bool = True,
        max_steps: int = 12,
        caller: str = "mcp",
        porter_session: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Run kgirl's local autonomous coding agent (`Mind` + `GuardedWorkspace`) on a coding task.

        Can complete, edit, write, alter, read, refactor, extend, and verify code in any language.
        When `apply=True` (and policy isn't diff-only), writes directly with persistent undo journaling
        and Porter claim protection. When `apply=False` (or diff-only), runs inside an isolated temp
        copy and returns a staged `patch_id` + full unified diff.
        """
        goal = (goal or "").strip()
        if not goal:
            raise ValueError("kgirl_code requires a non-empty `goal`")
        direct = bool(apply) and not diff_only_mode()
        if direct:
            self._require_agent("kgirl_code")
        resolved = validate_workspace_root(workspace, write=direct)
        steps_cap = max(2, min(24, int(max_steps)))
        verify_cmd = (verify or "").strip() or None
        if verify_cmd:
            # Fail fast before occupying the GPU if the verifier is disallowed.
            self.policy.parse_and_check(verify_cmd, resolved)

        t0 = time.monotonic()
        with self._track_job("code", str(resolved), caller, goal):
            if direct:
                return self._code_direct(
                    goal, resolved, files=files, verify=verify_cmd, max_steps=steps_cap,
                    caller=caller, porter_session=porter_session, session_id=session_id, t0=t0,
                )
            return self._code_staged(
                goal, resolved, files=files, verify=verify_cmd, max_steps=steps_cap,
                caller=caller, session_id=session_id, t0=t0,
            )

    def _build_code_prompt(
        self,
        goal: str,
        ws,
        files: list[str] | None,
        verify: str | None,
    ) -> str:
        parts = [
            "AUTONOMOUS CODING TASK",
            f"GOAL:\n{goal}",
            (
                "INSTRUCTIONS:\n"
                "- Inspect existing code with `read_file`, `grep`, `ls`, or `search_code` before changing files.\n"
                "- Make the smallest clean, idiomatic edits needed using `edit` (preferred for existing files) "
                "or `write_file` (for new files).\n"
                "- Do not leave placeholders, TODO stubs, or unrelated rewrites.\n"
                "- Keep every edit strictly within this workspace."
            ),
        ]
        if verify:
            parts.append(
                f"VERIFICATION:\nAfter making your edits, run `{verify}` using the `run` tool. "
                "If it fails, read the error, fix the code, and re-run until green or steps run out."
            )
        if files:
            previews: list[str] = []
            for fp in list(files)[:4]:
                try:
                    snippet = ws.read(str(fp), 1, 140)
                    previews.append(f"### {fp}\n{snippet}")
                except Exception as exc:  # noqa: BLE001
                    previews.append(f"### {fp}\n(could not preload: {exc})")
            if previews:
                parts.append("TARGET FILES (preloaded):\n" + "\n\n".join(previews))
        parts.append("End with a short summary listing every file changed and the verification outcome.")
        return "\n\n".join(parts)

    def _run_mind_coding_loop(
        self,
        goal: str,
        ws,
        files: list[str] | None,
        verify: str | None,
        max_steps: int,
    ) -> tuple[str, list[tuple[str, dict]], str]:
        events: list[str] = []
        verify_argv = shlex.split(verify) if verify else None
        if verify_argv and verify_argv not in ws.allowed:
            ws.allowed.append(verify_argv)
        mind = Mind(
            self.a,
            workspace=ws,
            verify_cmd=verify_argv,
            max_steps=max_steps,
            background_reflection=False,
        )
        try:
            conv_id = mind.start(title=f"agent: {clip(goal, 48)}", scope=mind.scope())
            prompt = self._build_code_prompt(goal, ws, files, verify)
            with episode(getattr(self.a, "bus", None), "agent_code", conv_id, "chat"):
                reply = mind.chat(conv_id, prompt, on_event=events.append)
                used_tools = list(reply.tools)
                answer = reply.text
                verify_out = ""
                if verify:
                    ran_verify = any(
                        name == "run" and str(args.get("command") or args.get("cmd") or "").strip() == verify
                        for name, args in used_tools
                    )
                    if ws.journal and not ran_verify:
                        verify_out = ws.run(verify)
                        if "exit=0" not in verify_out.splitlines()[:2]:
                            # One bounded self-repair turn with the exact failure output.
                            repair_prompt = (
                                f"Verification command `{verify}` failed after your edits:\n\n"
                                f"{verify_out}\n\nFix the issue cleanly and re-run `{verify}`."
                            )
                            mind.max_steps = min(6, max_steps)
                            rep2 = mind.chat(conv_id, repair_prompt, on_event=events.append)
                            used_tools.extend(rep2.tools)
                            answer = rep2.text
                            verify_out = ws.run(verify)
                    elif ran_verify:
                        # Capture the final state of verify after all edits.
                        verify_out = ws.run(verify) if ws.journal else ""
                return answer, used_tools, verify_out
        finally:
            mind.store.close()

    def _code_direct(
        self,
        goal: str,
        resolved: Path,
        *,
        files: list[str] | None,
        verify: str | None,
        max_steps: int,
        caller: str,
        porter_session: str | None,
        session_id: str | None = None,
        t0: float,
    ) -> str:
        with self.registry.lock_for(resolved):
            ws = self.registry.workspace(
                resolved,
                write=True,
                caller=caller,
                tool_tag="kgirl_code",
                porter_session=porter_session,
                session_id=session_id,
            )
            verify_before = ws.run(verify) if verify else ""     # baseline for the test-count risk check
            answer, used_tools, verify_out = self._run_mind_coding_loop(goal, ws, files, verify, max_steps)
            diff_text = ws.diff()
            flags = risk_flags(changes_by_path(ws.journal), goal, verify_before, verify_out)
            elapsed = time.monotonic() - t0
            touched = sorted({ch.path for ch in ws.journal})
            ids_str = ", ".join(f"#{i}" for i in ws.change_ids) or "none"
            lines = [
                f"kgirl_code [applied] workspace={resolved} caller={caller} elapsed={elapsed:.1f}s "
                f"tools={len(used_tools)} changes={ids_str}",
                f"files changed: {', '.join(touched) if touched else '(none)'}",
            ]
            if answer:
                lines.append("\nsummary:\n" + answer.strip())
            if verify_out:
                lines.append("\nverification:\n" + verify_out.strip())
            if diff_text:
                lines.append("\n" + render_risk(flags))
                lines.append("\ndiff:\n```diff\n" + clip(diff_text, DIFF_CLIP_CHARS).rstrip() + "\n```")
                lines.append(
                    "note: edits were written directly and journaled. Review the diff before committing; "
                    f"revert with kgirl_undo(workspace={str(resolved)!r}, steps={max(1, len(ws.change_ids))})."
                )
            return "\n".join(lines)

    def _code_staged(
        self,
        goal: str,
        resolved: Path,
        *,
        files: list[str] | None,
        verify: str | None,
        max_steps: int,
        caller: str,
        session_id: str | None = None,
        t0: float,
    ) -> str:
        sandbox = _copy_workspace_sandbox(resolved)
        tmp_journal_dir = Path(tempfile.mkdtemp(prefix="kgirl-agent-j-"))
        try:
            # Keep sandbox journal outside the sandbox workspace so `ls`/`grep` stay clean.
            tmp_journal = JournalStore(tmp_journal_dir / "journal.db")
            try:
                ws = self.registry.workspace(
                    sandbox,
                    write=True,
                    caller=caller,
                    tool_tag="kgirl_code:sandbox",
                    session_id=session_id,
                )
                ws.journal_store = tmp_journal
                verify_before = ws.run(verify) if verify else ""
                answer, used_tools, verify_out = self._run_mind_coding_loop(goal, ws, files, verify, max_steps)
                touched = [ch.path for ch in ws.journal]
            finally:
                tmp_journal.close()
            changed_files = _diff_sandbox_changes(resolved, sandbox, touched)
        finally:
            shutil.rmtree(sandbox, ignore_errors=True)
            shutil.rmtree(tmp_journal_dir, ignore_errors=True)

        elapsed = time.monotonic() - t0
        patch = (
            self.journal.stage_patch(
                str(resolved), changed_files, summary=clip(goal, 180), caller=caller, tool="kgirl_code",
                session_id=session_id,
            )
            if changed_files
            else None
        )
        lines = [
            f"kgirl_code [staged] workspace={resolved} caller={caller} elapsed={elapsed:.1f}s "
            f"tools={len(used_tools)} patch_id={patch.patch_id if patch else 'none'}",
            f"files changed: {', '.join(sorted(changed_files)) if changed_files else '(none)'}",
        ]
        if answer:
            lines.append("\nsummary:\n" + answer.strip())
        if verify_out:
            lines.append("\nverification (in sandbox):\n" + verify_out.strip())
        if patch and patch.diff_text:
            lines.append("\n" + render_risk(risk_flags(changed_files, goal, verify_before, verify_out)))
            lines.append("\ndiff:\n```diff\n" + clip(patch.diff_text, DIFF_CLIP_CHARS).rstrip() + "\n```")
            lines.append(f"apply when reviewed with: kgirl_apply(patch_id={patch.patch_id!r})")
        return "\n".join(lines)

    # ------------------------------------------------------------------ spec-driven Builder edit / build

    def edit_file_spec(
        self,
        spec: str,
        workspace: str,
        path: str,
        *,
        tests: list[str] | None = None,
        apply: bool = True,
        candidates: int = 6,
        suites: int = 3,
        repair_rounds: int = 2,
        budget_s: float | None = None,
        caller: str = "mcp",
        porter_session: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Spec-first multi-candidate edit (`Builder.edit`) on an existing Python file."""
        if not (build_enabled() or self._agent_allowed()):
            raise PermissionError(
                "kgirl_edit over MCP needs KGIRL_MCP_BUILD=1 or KGIRL_MCP_AGENT=1: "
                "it runs generated and existing tests in a sandbox"
            )
        direct = bool(apply) and not diff_only_mode()
        if direct:
            self._require_agent("kgirl_edit")
        resolved = validate_workspace_root(workspace, write=direct)
        ws_ro = self.registry.workspace(resolved, write=False)
        target = ws_ro.resolve(path, write=True)
        if not target.is_file():
            raise FileNotFoundError(f"{path} is not a file in {resolved}")
        rel = ws_ro.rel(target)
        original = target.read_bytes().decode("utf-8")
        why_secret = secret_reason(rel, original)
        if why_secret:
            raise PermissionError(f"{rel} looks like it holds a secret ({why_secret}); refused")
        test_paths = [ws_ro.resolve(str(t)) for t in (tests or []) if str(t).strip()]
        repo_name = self._repo_name_for(resolved)
        scope = repo_name or resolved.name

        with self._track_job("edit", str(resolved), caller, f"{rel}: {clip(spec, 80)}"):
            mind = Mind(self.a, background_reflection=False)
            try:
                builder = mind.builder(
                    n_impl=max(2, min(8, int(candidates))),
                    n_suites=max(1, min(5, int(suites))),
                    repair_rounds=max(0, min(4, int(repair_rounds))),
                )
                with episode(getattr(self.a, "bus", None), "agent_edit", 0, "build"):
                    res = builder.edit(
                        str(spec),
                        target,
                        tests=test_paths or None,
                        scope=scope,
                        budget_s=float(budget_s) if budget_s is not None else None,
                        atlas=self.a.atlas,
                        repo=repo_name,
                    )
            finally:
                mind.store.close()

        if not (res.code and res.diff):
            return res.render()

        if direct:
            applied = self.registry.apply_files(
                resolved,
                {rel: (original, res.code)},
                caller=caller,
                tool="kgirl_edit",
                porter_session=porter_session,
                session_id=session_id,
            )
            if applied["conflicts"]:
                patch = self.journal.stage_patch(
                    str(resolved), {rel: (original, res.code)}, summary=f"kgirl_edit {rel}",
                    caller=caller, tool="kgirl_edit", session_id=session_id,
                )
                return (
                    f"{res.render()}\n\nCONFLICT: {rel} changed during the build; staged as {patch.patch_id}.\n\n"
                    f"```diff\n{clip(res.diff, DIFF_CLIP_CHARS).rstrip()}\n```"
                )
            ids = ", ".join(f"#{i}" for i in applied["change_ids"])
            return (
                f"{res.render()}\n\napplied to {rel} (changes {ids}; revert with kgirl_undo)\n\n"
                f"```diff\n{clip(applied['diff'], DIFF_CLIP_CHARS).rstrip()}\n```"
            )

        patch = self.journal.stage_patch(
            str(resolved), {rel: (original, res.code)}, summary=f"kgirl_edit {rel}", caller=caller, tool="kgirl_edit",
            session_id=session_id,
        )
        return (
            f"{res.render()}\n\nstaged patch {patch.patch_id} (apply with kgirl_apply)\n\n"
            f"```diff\n{clip(res.diff, DIFF_CLIP_CHARS).rstrip()}\n```"
        )

    def build_module(
        self,
        spec: str,
        *,
        candidates: int = 6,
        suites: int = 3,
        repair_rounds: int = 2,
        workspace: str | None = None,
        out_path: str | None = None,
        context: list[str] | None = None,
        repo: str | None = None,
        allow_io: bool = False,
        apply: bool = False,
        caller: str = "mcp",
        porter_session: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Spec-first Python module builder with optional workspace context and journaled write."""
        if not build_enabled():
            raise PermissionError(
                "kgirl_build over MCP needs KGIRL_MCP_BUILD=1: it executes model-written code "
                "(a sandboxed temp dir with rlimits, not a security boundary)"
            )
        direct = bool(apply) and bool(workspace) and bool(out_path) and not diff_only_mode()
        if direct:
            self._require_agent("kgirl_build(apply=true)")

        context_text = ""
        extra_files: dict[str, str] = {}
        resolved_ws = validate_workspace_root(workspace, write=direct) if workspace else None
        if context:
            if repo:
                context_text, extra_files = atlas_context(self.a.atlas, repo, list(context))
            else:
                blocks: list[str] = []
                for p in context:
                    fp = (resolved_ws / p).resolve() if (resolved_ws and not Path(p).is_absolute()) else Path(p).expanduser().resolve()
                    if secret_reason(str(p), "") or restricted_path(fp):
                        raise PermissionError("protected context path")
                    raw = fp.read_text(encoding="utf-8")
                    why = secret_reason(str(fp), raw)
                    if why:
                        raise PermissionError(f"{fp} looks like it holds a secret ({why})")
                    blocks.append(f"# ---- {fp.name} ----\n```python\n{raw[:6000].rstrip()}\n```")
                    if fp.suffix == ".py" and fp.name != "solution.py":
                        extra_files[fp.name] = raw
                if blocks:
                    context_text = "EXISTING REPO CONTEXT:\n" + "\n\n".join(blocks)

        scope = repo or (self._repo_name_for(resolved_ws) if resolved_ws else None) or "*"
        with self._track_job("build", str(resolved_ws or "(sandbox)"), caller, clip(spec, 80)):
            mind = Mind(self.a, background_reflection=False)
            try:
                builder = mind.builder(
                    n_impl=max(2, min(8, int(candidates))),
                    n_suites=max(1, min(5, int(suites))),
                    repair_rounds=max(0, min(4, int(repair_rounds))),
                    allow_io=bool(allow_io),
                )
                with episode(getattr(self.a, "bus", None), "agent_build", 0, "build"):
                    res = builder.build(
                        str(spec),
                        scope=scope,
                        context=context_text,
                        extra_files=extra_files,
                        atlas=self.a.atlas if (repo or resolved_ws) else None,
                        repo=repo,
                    )
                fid = builder.learn(res, accepted=False, scope=scope) if res.code else None
            finally:
                mind.store.close()

        tail = f"\n\nstaged exemplar #{fid} (kgirl soup promote {fid} to let future builds learn from it)" if fid else ""
        write_note = ""
        if res.code and resolved_ws and out_path:
            ws_ro = self.registry.workspace(resolved_ws, write=False)
            target = ws_ro.resolve(out_path, write=True)
            out_files = res.files(target.name)
            file_map: dict[str, tuple[str | None, str]] = {}
            for fname, content in out_files.items():
                dest = target if fname == target.name else target.with_name(fname)
                dest_resolved = ws_ro.resolve(dest, write=True)
                rel = ws_ro.rel(dest_resolved)
                before = dest_resolved.read_bytes().decode("utf-8") if dest_resolved.is_file() else None
                file_map[rel] = (before, content)
            if direct:
                applied = self.registry.apply_files(
                    resolved_ws, file_map, caller=caller, tool="kgirl_build", porter_session=porter_session,
                    session_id=session_id,
                )
                ids = ", ".join(f"#{i}" for i in applied["change_ids"])
                write_note = (
                    f"\n\nwrote to {resolved_ws}: {', '.join(applied['applied'])} "
                    f"(changes {ids}; revert with kgirl_undo)"
                )
            else:
                patch = self.journal.stage_patch(
                    str(resolved_ws), file_map, summary=f"kgirl_build {out_path}", caller=caller, tool="kgirl_build",
                    session_id=session_id,
                )
                write_note = f"\n\nstaged patch {patch.patch_id} for {out_path} (apply with kgirl_apply)"

        return f"{res.render()}{write_note}\n\n```python\n{res.code}```\n\ngenerated tests:\n```python\n{res.tests}```{tail}"

    # ------------------------------------------------------------------ upgraded Jev swarm

    def swarm_task(
        self,
        goal: str,
        repo_path: str,
        *,
        verify: str | list[str] | None = None,
        size: int | None = None,
        apply: bool = False,
        caller: str = "mcp",
        porter_session: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Run a sandboxed Jev swarm; preserves strict MCP allowlist contracts when safe-exec is off."""
        cmd = shlex.split(verify) if isinstance(verify, str) else verify
        allowed = verify_allowlist()
        if cmd:
            if cmd not in allowed:
                if safe_exec_enabled():
                    resolved_check = validate_workspace_root(repo_path, write=False)
                    cmd, _ = self.policy.parse_and_check(
                        verify if isinstance(verify, str) else shlex.join(cmd),
                        resolved_check,
                    )
                else:
                    raise PermissionError(verify_refusal(allowed))

        want_apply = bool(apply)
        resolved = Path(repo_path).expanduser().resolve()
        if want_apply:
            if not apply_enabled():
                raise PermissionError(
                    "apply over MCP needs KGIRL_MCP_APPLY=1 and repo_path set to an indexed repo root"
                )
            if self._agent_allowed():
                resolved = validate_workspace_root(repo_path, write=True)
            else:
                roots = {Path(r["root"]).resolve() for r in self.a.atlas.repos()}
                if resolved not in roots:
                    raise PermissionError(
                        "apply over MCP needs KGIRL_MCP_APPLY=1 and repo_path set to an indexed repo root"
                    )

        sz = int(size) if size is not None else None
        if sz is not None and not 1 <= sz <= 8:
            raise ValueError("size must be 1–8")

        direct_apply = want_apply and not diff_only_mode()
        with self._track_job("swarm", str(resolved), caller, goal):
            # When agent service is enabled, we apply winner edits through WorkspaceRegistry so Porter
            # claim checks and persistent undo journaling cover swarm edits too.
            delegate_apply = direct_apply and not self._agent_allowed()
            res = self.a.task(goal, str(resolved), cmd, size=sz, apply=delegate_apply, origin="mcp")

        rendered = res.render()
        if res.winner and res.winner.edited:
            file_map = {rel: (orig, new) for rel, (orig, new) in res.winner.edited.items()}
            if direct_apply and self._agent_allowed():
                applied = self.registry.apply_files(
                    resolved, file_map, caller=caller, tool="jev_swarm_task", porter_session=porter_session,
                    session_id=session_id,
                )
                if applied["conflicts"]:
                    patch = self.journal.stage_patch(
                        str(resolved), file_map, summary=clip(goal, 180), caller=caller, tool="jev_swarm_task",
                        session_id=session_id,
                    )
                    rendered += (
                        f"\nNOT applied (files changed during swarm): {', '.join(applied['conflicts'])}; "
                        f"staged as {patch.patch_id}"
                    )
                elif applied["applied"]:
                    ids = ", ".join(f"#{i}" for i in applied["change_ids"])
                    rendered += (
                        f"\napplied to {resolved}: {', '.join(applied['applied'])} "
                        f"(changes {ids}; revert with kgirl_undo)"
                    )
            elif not want_apply or diff_only_mode():
                patch = self.journal.stage_patch(
                    str(resolved), file_map, summary=clip(goal, 180), caller=caller, tool="jev_swarm_task",
                    session_id=session_id,
                )
                rendered += f"\nstaged patch {patch.patch_id} (apply with kgirl_apply)"
        return rendered

    # ------------------------------------------------------------------ live service status

    def status(self, *, socket_path: str | None = None, include_gpu: bool = True) -> dict[str, Any]:
        with self._jobs_lock:
            jobs = list(self._active_jobs.values())
        recent = [
            {
                "id": c.id,
                "workspace": c.workspace,
                "path": c.rel_path,
                "caller": c.caller,
                "tool": c.tool,
                "undone": c.undone_at is not None,
            }
            for c in self.journal.recent_changes(limit=10)
        ]
        pending = [
            {
                "patch_id": p.patch_id,
                "workspace": p.workspace,
                "files": sorted(p.files.keys()),
                "caller": p.caller,
                "tool": p.tool,
                "summary": p.summary,
            }
            for p in self.journal.pending_patches(limit=10)
        ]
        out: dict[str, Any] = {
            "mode": self.mode,
            "pid": os.getpid(),
            "uptime_s": round(time.time() - self.started_at, 1),
            "kgirl_home": str(self.a.home),
            "kgirl_code": os.environ.get("KGIRL_CODE", ""),
            "socket": socket_path or "",
            "policy": {
                "mcp_agent": self._agent_allowed(),
                "safe_exec": self.policy.safe_exec,
                "mcp_apply": apply_enabled(),
                "mcp_build": build_enabled(),
                "diff_only": diff_only_mode(),
                "verify_allowlist": [shlex.join(c) for c in verify_allowlist()],
            },
            "gpu_gate": {"busy": gpu_busy(), "slots": gpu_slots()},
            "active_jobs": jobs,
            "recent_changes": recent,
            "pending_patches": pending,
        }
        if include_gpu:
            try:
                out["hardware"] = gpu_status()
            except Exception as exc:  # noqa: BLE001
                out["hardware"] = {"error": str(exc)}
        return out
