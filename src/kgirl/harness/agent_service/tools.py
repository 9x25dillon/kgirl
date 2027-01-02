"""MCP tool schemas, descriptions, and dispatch wrappers for `CodingService`."""

from __future__ import annotations

import json
from typing import Callable

from .engine import CodingService


def _caller(p: dict) -> str:
    return str(p.get("caller") or p.get("_caller") or "mcp")


def mcp_tools(service: CodingService, *, socket_path: str | None = None) -> tuple[
    dict[str, tuple[dict, Callable[[dict], str]]],
    dict[str, str],
]:
    """Return `(tools_map, descriptions_map)` to merge into `MCPServer`."""
    S = lambda props, req: {"type": "object", "properties": props, "required": req}  # noqa: E731
    s = {"type": "string"}
    i = {"type": "integer"}
    n = {"type": "number"}
    b = {"type": "boolean"}
    sa = {"type": "array", "items": s}

    def kgirl_code(p: dict) -> str:
        return service.code(
            str(p["goal"]),
            str(p["workspace"]),
            files=list(p["files"]) if p.get("files") else None,
            verify=p.get("verify"),
            apply=bool(p.get("apply", True)),
            max_steps=int(p.get("max_steps", 12)),
            caller=_caller(p),
            porter_session=p.get("porter_session"),
            session_id=p.get("_session"),
        )

    def kgirl_edit(p: dict) -> str:
        return service.edit_file_spec(
            str(p["spec"]),
            str(p["workspace"]),
            str(p["path"]),
            tests=list(p["tests"]) if p.get("tests") else None,
            apply=bool(p.get("apply", True)),
            candidates=int(p.get("candidates", 6)),
            suites=int(p.get("suites", 3)),
            repair_rounds=int(p.get("repair_rounds", 2)),
            budget_s=p.get("budget_s"),
            caller=_caller(p),
            porter_session=p.get("porter_session"),
            session_id=p.get("_session"),
        )

    def kgirl_build(p: dict) -> str:
        return service.build_module(
            str(p["spec"]),
            candidates=int(p.get("candidates", 6)),
            suites=int(p.get("suites", 3)),
            repair_rounds=int(p.get("repair_rounds", 2)),
            workspace=p.get("workspace"),
            out_path=p.get("out_path"),
            context=list(p["context"]) if p.get("context") else None,
            repo=p.get("repo"),
            allow_io=bool(p.get("allow_io", False)),
            apply=bool(p.get("apply", False)),
            caller=_caller(p),
            porter_session=p.get("porter_session"),
            session_id=p.get("_session"),
        )

    def jev_swarm_task(p: dict) -> str:
        return service.swarm_task(
            str(p["goal"]),
            str(p["repo_path"]),
            verify=p.get("verify"),
            size=p.get("size"),
            apply=bool(p.get("apply", False)),
            caller=_caller(p),
            porter_session=p.get("porter_session"),
            session_id=p.get("_session"),
        )

    def kgirl_read(p: dict) -> str:
        return service.read(
            str(p["path"]),
            workspace=p.get("workspace"),
            repo=p.get("repo"),
            start=int(p.get("start", 1)),
            end=int(p["end"]) if p.get("end") is not None else None,
        )

    def kgirl_ls(p: dict) -> str:
        return service.ls(
            str(p["workspace"]),
            path=str(p.get("path", ".")),
            depth=int(p.get("depth", 2)),
            limit=int(p.get("limit", 200)),
        )

    def kgirl_grep(p: dict) -> str:
        return service.grep(
            str(p["workspace"]),
            str(p["pattern"]),
            path=str(p.get("path", ".")),
            limit=int(p.get("limit", 50)),
        )

    def kgirl_patch(p: dict) -> str:
        return service.patch(
            str(p["workspace"]),
            str(p["path"]),
            str(p["search"]),
            str(p.get("replace", "")),
            caller=_caller(p),
            porter_session=p.get("porter_session"),
            session_id=p.get("_session"),
            dry_run=bool(p.get("dry_run", False)),
        )

    def kgirl_find_symbol(p: dict) -> str:
        return service.find_symbol(str(p["workspace"]), str(p["name"]), limit=int(p.get("limit", 40)))

    def kgirl_job_start(p: dict) -> str:
        args = p.get("args") or {}
        if isinstance(args, str):
            args = json.loads(args)
        args = dict(args)
        if p.get("_session"):
            args["_session"] = p["_session"]
        return json.dumps(service.jobs.start(str(p["tool"]), args, _caller(p)), indent=2)

    def kgirl_job_poll(p: dict) -> str:
        return json.dumps(service.jobs.poll(str(p["job_id"]), _caller(p), session_id=p.get("_session")), indent=2)

    def kgirl_job_cancel(p: dict) -> str:
        return json.dumps(service.jobs.cancel(str(p["job_id"]), _caller(p), session_id=p.get("_session")), indent=2)

    def kgirl_job_list(p: dict) -> str:
        return json.dumps(service.jobs.list(_caller(p), session_id=p.get("_session")), indent=2)

    def kgirl_patch_symbol(p: dict) -> str:
        return service.patch_symbol(
            str(p["workspace"]),
            str(p["path"]),
            str(p["symbol"]),
            str(p["replacement"]),
            caller=_caller(p),
            porter_session=p.get("porter_session"),
            session_id=p.get("_session"),
            dry_run=bool(p.get("dry_run", False)),
        )

    def kgirl_write(p: dict) -> str:
        return service.write(
            str(p["workspace"]),
            str(p["path"]),
            str(p["content"]),
            caller=_caller(p),
            porter_session=p.get("porter_session"),
            session_id=p.get("_session"),
            dry_run=bool(p.get("dry_run", False)),
        )

    def kgirl_run(p: dict) -> str:
        return service.run(
            str(p["workspace"]),
            str(p["command"]),
            timeout=float(p.get("timeout", 120.0)),
            caller=_caller(p),
        )

    def kgirl_diff(p: dict) -> str:
        return service.diff(
            str(p["workspace"]),
            since_id=int(p["since_id"]) if p.get("since_id") is not None else None,
        )

    def kgirl_undo(p: dict) -> str:
        return service.undo(
            str(p["workspace"]),
            steps=int(p.get("steps", 1)),
            caller=_caller(p),
            porter_session=p.get("porter_session"),
            session_id=p.get("_session"),
            allow_cross_session=bool(p.get("allow_cross_session", False)),
        )

    def kgirl_apply(p: dict) -> str:
        return service.apply(
            str(p["patch_id"]),
            caller=_caller(p),
            porter_session=p.get("porter_session"),
            session_id=p.get("_session"),
            allow_cross_session=bool(p.get("allow_cross_session", False)),
        )

    def kgirl_service_status(p: dict) -> str:
        st = service.status(socket_path=socket_path, include_gpu=bool(p.get("include_gpu", True)))
        return json.dumps(st, indent=2, ensure_ascii=False, default=str)

    tools = {
        "kgirl_code": (
            S(
                {
                    "goal": s,
                    "workspace": s,
                    "files": sa,
                    "verify": s,
                    "apply": b,
                    "max_steps": i,
                    "caller": s,
                    "porter_session": s,
                },
                ["goal", "workspace"],
            ),
            kgirl_code,
        ),
        "kgirl_edit": (
            S(
                {
                    "spec": s,
                    "workspace": s,
                    "path": s,
                    "tests": sa,
                    "apply": b,
                    "candidates": i,
                    "suites": i,
                    "repair_rounds": i,
                    "budget_s": n,
                    "caller": s,
                    "porter_session": s,
                },
                ["spec", "workspace", "path"],
            ),
            kgirl_edit,
        ),
        "kgirl_build": (
            S(
                {
                    "spec": s,
                    "candidates": i,
                    "suites": i,
                    "repair_rounds": i,
                    "workspace": s,
                    "out_path": s,
                    "context": sa,
                    "repo": s,
                    "allow_io": b,
                    "apply": b,
                    "caller": s,
                    "porter_session": s,
                },
                ["spec"],
            ),
            kgirl_build,
        ),
        "jev_swarm_task": (
            S(
                {
                    "goal": s,
                    "repo_path": s,
                    "verify": s,
                    "size": i,
                    "apply": b,
                    "caller": s,
                    "porter_session": s,
                },
                ["goal", "repo_path"],
            ),
            jev_swarm_task,
        ),
        "kgirl_read": (
            S({"path": s, "workspace": s, "repo": s, "start": i, "end": i}, ["path"]),
            kgirl_read,
        ),
        "kgirl_ls": (
            S({"workspace": s, "path": s, "depth": i, "limit": i}, ["workspace"]),
            kgirl_ls,
        ),
        "kgirl_grep": (
            S({"workspace": s, "pattern": s, "path": s, "limit": i}, ["workspace", "pattern"]),
            kgirl_grep,
        ),
        "kgirl_patch": (
            S(
                {
                    "workspace": s,
                    "path": s,
                    "search": s,
                    "replace": s,
                    "dry_run": b,
                    "caller": s,
                    "porter_session": s,
                },
                ["workspace", "path", "search"],
            ),
            kgirl_patch,
        ),
        "kgirl_find_symbol": (S({"workspace": s, "name": s, "limit": i}, ["workspace", "name"]), kgirl_find_symbol),
        "kgirl_job_start": (
            S({"tool": s, "args": {"type": "object"}, "caller": s}, ["tool", "args"]),
            kgirl_job_start,
        ),
        "kgirl_job_poll": (S({"job_id": s, "caller": s}, ["job_id"]), kgirl_job_poll),
        "kgirl_job_cancel": (S({"job_id": s, "caller": s}, ["job_id"]), kgirl_job_cancel),
        "kgirl_job_list": (S({"caller": s}, []), kgirl_job_list),
        "kgirl_patch_symbol": (
            S(
                {
                    "workspace": s,
                    "path": s,
                    "symbol": s,
                    "replacement": s,
                    "dry_run": b,
                    "caller": s,
                    "porter_session": s,
                },
                ["workspace", "path", "symbol", "replacement"],
            ),
            kgirl_patch_symbol,
        ),
        "kgirl_write": (
            S(
                {
                    "workspace": s,
                    "path": s,
                    "content": s,
                    "dry_run": b,
                    "caller": s,
                    "porter_session": s,
                },
                ["workspace", "path", "content"],
            ),
            kgirl_write,
        ),
        "kgirl_run": (
            S({"workspace": s, "command": s, "timeout": n, "caller": s}, ["workspace", "command"]),
            kgirl_run,
        ),
        "kgirl_diff": (
            S({"workspace": s, "since_id": i}, ["workspace"]),
            kgirl_diff,
        ),
        "kgirl_undo": (
            S({"workspace": s, "steps": i, "caller": s, "porter_session": s, "allow_cross_session": b}, ["workspace"]),
            kgirl_undo,
        ),
        "kgirl_apply": (
            S({"patch_id": s, "caller": s, "porter_session": s, "allow_cross_session": b}, ["patch_id"]),
            kgirl_apply,
        ),
        "kgirl_service_status": (
            S({"include_gpu": b}, []),
            kgirl_service_status,
        ),
    }

    descriptions = {
        "kgirl_code": (
            "PRIMARY AUTONOMOUS CODING AGENT: delegate completing, editing, writing, altering, refactoring, "
            "or extending code in any language inside `workspace` to kgirl's local Mind+Workspace agent. "
            "Reads target `files`, edits safely (Porter claim checks + secret shield + undo journal), "
            "optionally runs `verify` and self-repairs, and returns the full unified diff. Set apply=false "
            "to preview in an isolated sandbox and receive a staged patch_id."
        ),
        "kgirl_edit": (
            "Spec-first multi-candidate Python file editor (`Builder.edit`): generates independent spec test "
            "suites, samples candidate diffs, runs existing + spec tests in a sandbox, selects by dual "
            "agreement, repairs, and applies (with undo journal) or stages a patch_id."
        ),
        "kgirl_build": (
            "Turn a precise spec into a tested Python module (or multi-file package) with local models: "
            "independent test suites first, sampled implementations, agreement selection, and repair. "
            "Pass workspace + out_path + apply=true to write directly (undoable) or apply=false to stage. "
            "Needs KGIRL_MCP_BUILD=1."
        ),
        "jev_swarm_task": (
            "Run a swarm of sandboxed Jev agents on a coding goal in any project workspace/worktree; returns "
            "the verified diff and stages a patch_id (or applies directly with undo journaling when apply=true "
            "and KGIRL_MCP_APPLY=1). Requires local Ollama models."
        ),
        "kgirl_read": (
            "Read numbered source lines of a file in any project `workspace` (or indexed Atlas `repo`), with "
            "secret shielding and safe path boundaries."
        ),
        "kgirl_ls": "List files and directories inside a project `workspace` (skipping .git and build junk).",
        "kgirl_grep": "Search file contents (regex or literal) inside a project `workspace` with secret shielding.",
        "kgirl_patch": (
            "Apply a unique SEARCH/REPLACE edit to a file inside `workspace` with secret shielding, Porter "
            "file-claim checks, and persistent undo journaling. Returns the full unified diff (or stages a "
            "patch_id when dry_run=true)."
        ),
        "kgirl_find_symbol": (
            "Where a function / class / method (`name`, `Class.method` or `path::name`) is defined in a `workspace` "
            "right now, including uncommitted edits: files changed since the last `kgirl index` are read live, the "
            "rest come from the Atlas index. Each hit is path:line-end, kind, qualname, [live|indexed]."
        ),
        "kgirl_job_start": (
            "Start a long kgirl tool (kgirl_build, jev_swarm_task, kgirl_code, kgirl_edit) as a background job and "
            "return its job_id at once, instead of holding this call open for minutes. `args` are that tool's "
            "usual arguments. One heavy job runs at a time; others queue."
        ),
        "kgirl_job_poll": "Status of your job: queued / running (elapsed, log tail) / done (the tool's full result).",
        "kgirl_job_cancel": "Stop your running or queued job within seconds; edits it already made stay undoable.",
        "kgirl_job_list": "Your jobs (this caller's only), oldest first.",
        "kgirl_patch_symbol": (
            "Replace one named definition in a Python or JS/TS file inside `workspace`: `symbol` is `func`, "
            "`Class.method` or `Outer.Inner.method`; `replacement` is its complete new text (decorators / export "
            "included), re-indented for you. No search text to match. Refuses missing or ambiguous names and "
            "results that no longer parse. Same secret shielding, Porter checks and undo journal as kgirl_patch."
        ),
        "kgirl_write": (
            "Create a new file or replace a file inside `workspace` with secret shielding, Porter file-claim "
            "checks, and persistent undo journaling. Returns the full unified diff (or stages patch_id when dry_run=true)."
        ),
        "kgirl_run": (
            "Run an allowlisted or safe dev/test/lint/build/read-only-git command inside `workspace` "
            "(no shell injection, scrubbed env, bounded output, audit logged)."
        ),
        "kgirl_diff": "Show the unified diff of all active (un-undone) edits kgirl made inside `workspace`.",
        "kgirl_undo": "Safely revert the last N journaled edits kgirl made inside `workspace`.",
        "kgirl_apply": "Apply a staged `patch_id` (from dry_run or apply=false) with conflict check and undo journal.",
        "kgirl_service_status": (
            "Inspect kgirl's live coding service: daemon vs standalone mode, GPU slot queue, active jobs, "
            "policy flags, hardware status, recent journaled changes, and pending staged patches."
        ),
    }
    return tools, descriptions
