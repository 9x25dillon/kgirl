"""Shared keymap, truthful capability context, whole-repo integration map, and subsystem runner (UI v2 Phases A, F, G, H).

Design invariants:
- Reports unavailable features and optional dependencies honestly from live runtime probes.
- Never loads model weights, never mutates Git, never interrupts training, and has zero network imports.
- All repo file inspection is strictly confined inside the repo root and screened by `secret_reason`.
- All scientific/model subsystem actions are bounded, deterministic (ChaosRNG where needed), CPU-only,
  and run through the durable UI v2 job pipeline so results can be inspected, copied, and downloaded.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from ..atlas.secrets import secret_reason
from .store import CLIPPING_AUDIT, JOB_RESULT_SHAPES, SCHEMA_VERSION, json_safe

# --------------------------------------------------------------------------- Phase F: Single Shared Keymap Registry

KEYMAP: list[dict[str, Any]] = [
    {
        "id": "palette",
        "keys": ["Ctrl+K"],
        "scope": "web",
        "in_editor": True,
        "in_modal": False,
        "description": "Command line: jump to a view, run any tool, or ask",
    },
    {
        "id": "decks",
        "keys": ["Alt+0", "Alt+1 … 6"],
        "scope": "web",
        "in_editor": True,
        "in_modal": False,
        "description": "Go to the Atrium, or to a deck; press again for the next view in that deck",
    },
    {
        "id": "help",
        "keys": ["?", "F1"],
        "scope": "global",
        "in_editor": False,
        "in_modal": False,
        "description": "Open keyboard shortcuts and UI v2 help overlay",
    },
    {
        "id": "focus_search",
        "keys": ["Ctrl+F"],
        "scope": "global",
        "in_editor": False,
        "in_modal": False,
        "description": "Focus code / repo search (outside text inputs)",
    },
    {
        "id": "focus_chat",
        "keys": ["Ctrl+L"],
        "scope": "global",
        "in_editor": False,
        "in_modal": False,
        "description": "Focus the chat prompt (outside text inputs)",
    },
    {
        "id": "compose",
        "keys": ["Ctrl+O"],
        "scope": "global",
        "in_editor": True,
        "in_modal": False,
        "description": "Open multi-line compose / expand chat composer (outside modals)",
    },
    {
        "id": "new_chat",
        "keys": ["Ctrl+N"],
        "scope": "global",
        "in_editor": False,
        "in_modal": False,
        "description": "Start a new conversation when no approval or chat job blocks it",
    },
    {
        "id": "refresh",
        "keys": ["Ctrl+R"],
        "scope": "global",
        "in_editor": False,
        "in_modal": False,
        "description": "Refresh the current view without duplicating active requests",
    },
    {
        "id": "copy",
        "keys": ["Ctrl+Y"],
        "scope": "global",
        "in_editor": False,
        "in_modal": True,
        "description": "Copy selected text, else open job output, else latest answer",
    },
    {
        "id": "jobs_drawer",
        "keys": ["Ctrl+J"],
        "scope": "global",
        "in_editor": False,
        "in_modal": False,
        "description": "Toggle the Jobs Navigator drawer (web) / list jobs (TUI: /jobs)",
    },
    {
        "id": "close_overlay",
        "keys": ["Escape"],
        "scope": "overlay",
        "in_editor": True,
        "in_modal": True,
        "description": "Close topmost non-approval overlay (web never hides approval dialogs)",
    },
    {
        "id": "quit",
        "keys": ["Ctrl+Q"],
        "scope": "tui",
        "in_editor": True,
        "in_modal": False,
        "description": "Quit TUI (asks for confirmation if a job is currently running)",
    },
]


def repo_root() -> Path:
    """Resolve the repository root containing `src/kgirl` and `tools/`."""
    return Path(__file__).resolve().parents[4]


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _bundled_tools_info() -> list[dict[str, Any]]:
    tools_dir = repo_root() / "tools"
    specs = (
        (
            "pocket",
            "pocket/kgirl-pocket",
            "kgirl pocket <cmd>",
            "Pixel/Termux USB mini-brain node and off-site vault backup (writes pocket.json)",
        ),
        (
            "rescue",
            "rescue/scripts/rescue.py",
            "kgirl rescue <cmd>",
            "Cross-product stale-work scanner, markdown recorder, and Git plumbing snapshotter",
        ),
        (
            "web",
            "web/deploy.sh",
            "sh tools/web/deploy.sh",
            "OpenWrt R7800 search UI and desktop kgirl-lanchat CGI proxy deployer",
        ),
        (
            "helix_kernel",
            "helix_kernel/helix_kernel.py",
            "python3 tools/helix_kernel/run_tests.py",
            "Standalone zero-dependency HELIX-9 durable state kernel and failure taxonomy",
        ),
    )
    return [
        {
            "name": name,
            "entry": str(tools_dir / rel),
            "exists": (tools_dir / rel).is_file(),
            "usage": usage,
            "summary": summary,
        }
        for name, rel, usage, summary in specs
    ]


def dependency_inventory(
    console: Any, gpu_info: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Honest runtime probe of stdlib, optional Python packages, hardware, and external tools."""
    root = repo_root()
    gpu_info = gpu_info if gpu_info is not None else {}
    ollama_info = gpu_info.get("ollama") or {}
    ollama_ok = (
        isinstance(ollama_info, dict)
        and "models" in ollama_info
        and not ollama_info.get("error")
    )
    torch_spec = _module_available("torch")
    gpu_present = gpu_info.get("gpu") is not None
    holo_db = (
        console.a.home / "holo.db"
    )  # holo.store.DB_NAME: the store sits at $KGIRL_HOME/holo.db
    helix_db = console.a.home / "helix.db"
    porter_db = Path(
        os.environ.get("AURIC_PORTER_DB")
        or Path.home() / ".local" / "share" / "auric" / "porter.sqlite"
    )
    chunks_db = os.environ.get("KGIRL_CHUNKS_DB") or str(
        console.a.home / "chunks" / "all" / "all-repos.db"
    )
    matrix_path = os.environ.get("KGIRL_MATRIX") or str(
        console.a.home / "chunks" / "all" / "all-repos.kgvm"
    )

    return [
        {
            "name": "python_stdlib",
            "tier": "core",
            "available": True,
            "detail": f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        },
        {
            "name": "sqlite_fts5",
            "tier": "core",
            "available": True,
            "detail": "SQLite WAL + FTS5 enabled for Atlas, Soup, Conversations, and JobLedger",
        },
        {
            "name": "numpy",
            "tier": "scientific",
            "available": _module_available("numpy"),
            "detail": "Required for IWME, Resonance, Vessel, EoS-MoE, Neutronics, Matrix projection",
        },
        {
            "name": "textual",
            "tier": "ui",
            "available": _module_available("textual"),
            "detail": "Powers `kgirl ui` interactive terminal interface",
        },
        {
            "name": "torch",
            "tier": "model",
            "available": torch_spec,
            "detail": "Installed (not loaded during probe)"
            if torch_spec
            else "Not installed in active Python",
        },
        {
            "name": "nvidia_gpu",
            "tier": "hardware",
            "available": gpu_present,
            "detail": (
                f"{gpu_info['gpu'].get('temperature', 0):.0f} C · "
                f"{gpu_info['gpu'].get('memory_used', 0):.0f}/{gpu_info['gpu'].get('memory_total', 0):.0f} MiB"
                if gpu_present
                else "nvidia-smi unavailable or no active CUDA device"
            ),
        },
        {
            "name": "ollama_local",
            "tier": "llm",
            "available": ollama_ok,
            "detail": (
                f"{len(ollama_info.get('models') or [])} model(s) loaded on 127.0.0.1:11434"
                if ollama_ok
                else str(ollama_info.get("error") or "Ollama loopback unreachable")
            ),
        },
        {
            "name": "julia",
            "tier": "scientific",
            "available": shutil.which("julia") is not None,
            "detail": shutil.which("julia") or "julia binary not on PATH",
        },
        {
            "name": "playwright",
            "tier": "optional",
            "available": _module_available("playwright"),
            "detail": "Browser verification backend for Jev"
            if _module_available("playwright")
            else "Not installed",
        },
        {
            "name": "chunks_retriever",
            "tier": "index",
            "available": console.retriever is not None,
            "detail": chunks_db
            if Path(chunks_db).is_file()
            else "Chunk DB not built (`kgirl chunks`)",
        },
        {
            "name": "matrix_kgvm",
            "tier": "index",
            "available": Path(matrix_path).is_file(),
            "detail": matrix_path
            if Path(matrix_path).is_file()
            else "KGVM vector matrix not built",
        },
        {
            "name": "holo_store",
            "tier": "memory",
            "available": holo_db.is_file(),
            "detail": str(holo_db)
            if holo_db.is_file()
            else "Not built yet (`kgirl holo build`)",
        },
        {
            "name": "helix_store",
            "tier": "reasoning",
            "available": helix_db.is_file(),
            "detail": str(helix_db)
            if helix_db.is_file()
            else "Created on first Helix run or ingest",
        },
        {
            "name": "bundled_pocket",
            "tier": "tool",
            "available": (root / "tools/pocket/kgirl-pocket").is_file(),
            "detail": "tools/pocket/kgirl-pocket (CLI: `kgirl pocket`)",
        },
        {
            "name": "bundled_rescue",
            "tier": "tool",
            "available": (root / "tools/rescue/scripts/rescue.py").is_file(),
            "detail": "tools/rescue/scripts/rescue.py (CLI: `kgirl rescue`, wired to Console)",
        },
        {
            "name": "bundled_web",
            "tier": "tool",
            "available": (root / "tools/web/deploy.sh").is_file(),
            "detail": "tools/web/deploy.sh + R7800 uhttpd CGI search/chat UI",
        },
        {
            "name": "bundled_helix_kernel",
            "tier": "tool",
            "available": (root / "tools/helix_kernel/helix_kernel.py").is_file(),
            "detail": "tools/helix_kernel/helix_kernel.py (standalone reference kernel)",
        },
        {
            "name": "desktop_controller",
            "tier": "workstation",
            "available": console.desktop is not None,
            "detail": (
                "Enabled (full_exec user-level, secret-shielded)"
                if (
                    console.desktop is not None
                    and getattr(console.desktop, "full_exec", False)
                )
                else (
                    "Enabled (approval-gated)"
                    if console.desktop is not None
                    else "Disabled (KGIRL_NO_DESKTOP=1)"
                )
            ),
        },
        {
            "name": "porter_ledger",
            "tier": "coordination",
            "available": porter_db.is_file(),
            "detail": str(porter_db)
            if porter_db.is_file()
            else "No porter.sqlite found",
        },
    ]


def build_capability_records(
    console: Any,
    *,
    provenance: dict[str, Any],
    daemon_running: bool,
    mcp_count: int,
    evidence_records: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build honest 4-state kgirl.capability/v1 records bound to current HEAD commit_sha.

    Strict rule: `verified` is emitted ONLY when an executed behavioral check (level L1/L2/L3,
    never import-only or --help) passed at the exact current `commit_sha`.
    """
    head_sha = str(provenance.get("commit_sha") or "unknown")
    ev_map = evidence_records or {}

    def _classify(
        cap_id: str,
        *,
        available: bool,
        unavailable_reason: str = "",
        load_error: str = "",
        owner_gate: str = "open",
    ) -> tuple[str, str, dict[str, Any]]:
        if owner_gate in ("hold", "sealed"):
            return (
                "unavailable",
                f"Blocked by owner {owner_gate.upper()} gate.",
                {
                    "level": "none",
                    "verified_at": None,
                    "verified_commit": None,
                    "command_or_ref": None,
                },
            )
        if load_error:
            return (
                "broken",
                load_error,
                {
                    "level": "none",
                    "verified_at": None,
                    "verified_commit": None,
                    "command_or_ref": None,
                },
            )
        if not available:
            return (
                "unavailable",
                unavailable_reason or "Dependency or runtime surface unavailable.",
                {
                    "level": "none",
                    "verified_at": None,
                    "verified_commit": None,
                    "command_or_ref": None,
                },
            )
        rec = ev_map.get(cap_id)
        if rec:
            rec_commit = str(rec.get("verified_commit") or "")
            rec_level = str(rec.get("level") or "none")
            passed = bool(rec.get("passed"))
            if (
                rec_level in ("L1", "L2", "L3")
                and rec_commit
                and rec_commit == head_sha
            ):
                if passed:
                    return (
                        "verified",
                        str(
                            rec.get("reason")
                            or f"Passed {rec_level} check at {head_sha[:7]}."
                        ),
                        {
                            "level": rec_level,
                            "verified_at": rec.get("verified_at"),
                            "verified_commit": rec_commit,
                            "command_or_ref": rec.get("command_or_ref"),
                        },
                    )
                return (
                    "broken",
                    str(rec.get("reason") or f"Check failed at {head_sha[:7]}."),
                    {
                        "level": rec_level,
                        "verified_at": rec.get("verified_at"),
                        "verified_commit": rec_commit,
                        "command_or_ref": rec.get("command_or_ref"),
                    },
                )
            if rec_level in ("import", "help", "L0"):
                return (
                    "untested",
                    "loads only — no behavioral check executed at current commit.",
                    {
                        "level": rec_level,
                        "verified_at": rec.get("verified_at"),
                        "verified_commit": rec_commit or None,
                        "command_or_ref": rec.get("command_or_ref"),
                    },
                )
            return (
                "untested",
                f"Evidence commit {rec_commit[:7] or 'none'} does not match HEAD {head_sha[:7]}.",
                {
                    "level": rec_level,
                    "verified_at": rec.get("verified_at"),
                    "verified_commit": rec_commit or None,
                    "command_or_ref": rec.get("command_or_ref"),
                },
            )
        return (
            "untested",
            "loads only — no behavioral check recorded for current commit.",
            {
                "level": "none",
                "verified_at": None,
                "verified_commit": None,
                "command_or_ref": None,
            },
        )

    specs = [
        (
            "console.desk",
            "Workspace Desk",
            "ui",
            True,
            "",
            "open",
            False,
            True,
            ["desk"],
            "kgirl.harness.console",
        ),
        (
            "console.tui",
            "Textual TUI",
            "ui",
            _module_available("textual"),
            "textual not installed",
            "open",
            False,
            True,
            ["tui"],
            "kgirl.harness.ui",
        ),
        (
            "harness.mcp",
            "MCP Server",
            "harness",
            mcp_count > 0,
            "no MCP tools registered",
            "open",
            True,
            True,
            ["mcp", "desk"],
            "kgirl.harness.mcp_server",
        ),
        (
            "harness.daemon",
            "Unix-socket Daemon",
            "harness",
            daemon_running,
            "agent.sock not running",
            "open",
            False,
            True,
            ["desk", "cli", "mcp"],
            "kgirl.harness.agent_service.daemon",
        ),
        (
            "harness.voice",
            "Offline Voice Helper",
            "ui",
            False,
            "voice helper not active / C2 pending",
            "open",
            True,
            True,
            ["desk", "ambient"],
            "kgirl.harness.voice",
        ),
        (
            "dual.autopilot",
            "Dual-Mind Autopilot",
            "dual",
            _module_available("torch"),
            "torch unavailable in this environment",
            "hold",
            True,
            True,
            ["desk", "cli"],
            "kgirl.dual.autopilot",
        ),
        (
            "harness.desktop",
            "DesktopController",
            "tool",
            getattr(console, "desktop", None) is not None,
            "desktop tools disabled",
            "open",
            True,
            False,
            ["desk", "ambient"],
            "kgirl.harness.mind.desktop",
        ),
    ]
    out: list[dict[str, Any]] = []
    for (
        cap_id,
        label,
        layer,
        avail,
        unavail_msg,
        gate,
        req_app,
        rev,
        surfs,
        src_mod,
    ) in specs:
        status, reason, evidence = _classify(
            cap_id, available=avail, unavailable_reason=unavail_msg, owner_gate=gate
        )
        out.append(
            {
                "schema_version": "kgirl.capability/v1",
                "id": cap_id,
                "label": label,
                "layer": layer,
                "status": status,
                "status_reason": reason,
                "evidence": evidence,
                "owner_gate": gate,
                "requires_approval": req_app,
                "reversible": rev,
                "dependencies": [],
                "surfaces": surfs,
                "source_module": src_mod,
                "provenance": provenance,
            }
        )
    return out


def capabilities_snapshot(
    console: Any,
    code_watch: Any = None,
    gpu_info: dict[str, Any] | None = None,
    evidence_records: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate the truthful Phase G Capability & Freedom Context + Phase A inventories."""
    from .core import compute_provenance, gpu_status

    gpu = gpu_info if gpu_info is not None else gpu_status()
    prov = getattr(console, "provenance", None) or compute_provenance(console.a.home)
    ws = console.workspace
    routes: dict[str, Any] = {}
    for role in ("chat", "build", "scout", "smith", "jev"):
        try:
            chain = console.a.router.chains.get(role) or []
            picked = console.a.router.pick(role)
            routes[role] = {
                "active": getattr(picked, "model", None)
                or (type(picked).__name__ if picked else None),
                "available": picked is not None,
                "chain": [
                    getattr(b, "model", None) or getattr(b, "name", type(b).__name__)
                    for b in chain
                ],
            }
        except Exception:  # noqa: BLE001
            routes[role] = {"active": None, "available": False, "chain": []}

    mcp_count = 0
    try:
        rep = console.mcp().handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        mcp_count = len((rep.get("result") or {}).get("tools") or [])
    except Exception:  # noqa: BLE001
        mcp_count = 0

    daemon_st: dict[str, Any] = {"running": False}
    try:
        daemon_st = console.daemon_bridge_status(since_seq=0)
    except Exception:  # noqa: BLE001
        daemon_st = {"running": False}

    jobs_list = console.jobs.list()
    running_jobs = [j for j in jobs_list if j.get("status") == "running"]
    code_st = (
        code_watch.status()
        if code_watch is not None
        else {"available": False, "changed": False}
    )
    root = repo_root()

    # Check read-only TA-ULS training artifact state without touching any GPU process.
    tauls_gate_path = root / "runs" / "tauls" / "stage2" / "gate_report.json"
    tauls_status = {
        "training_safe_mode": True,
        "note": "UI v2 subsystem actions are CPU-only and never pause, kill, reload, or compete with CUDA training.",
        "stage2_gate_report_present": tauls_gate_path.is_file(),
    }

    docs = []
    for rel in (
        "docs/harness/UI_UPGRADE_EXECUTION_PLAN.md",
        "docs/harness/CONSOLE.md",
        "docs/harness/UI.md",
        "docs/efl/README.md",
        "docs/efl/EFL_v2_Rewritten.tex",
        "tools/README.md",
        "docs/branch-review/ARCHIVED_BRANCHES_2026-12-05.md",
        "HANDOFF.md",
        "README.md",
    ):
        p = root / rel
        if p.is_file():
            docs.append({"path": rel, "bytes": p.stat().st_size})

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": time.time(),
        "repo_root": str(root),
        "home": str(console.a.home),
        "provenance": prov,
        "contract_capabilities": build_capability_records(
            console,
            provenance=prov,
            daemon_running=bool(daemon_st.get("running")),
            mcp_count=mcp_count,
            evidence_records=evidence_records
            if evidence_records is not None
            else getattr(console, "capability_evidence", None),
        ),
        "workspace": {
            "attached": ws is not None,
            "root": str(ws.root) if ws else None,
            "auto_edit": bool(ws.auto_edit) if ws else False,
            "allowed_commands": [str(x) for x in (ws.allowed_commands() if ws else [])],
        },
        "code": code_st,
        "permissions": {
            "can_read": [
                "Atlas indexed repositories, symbol outlines, source ranges, blast radius, and coupling",
                "Conversations, Soup memory fragments & ledger, Helix state chains, Holo provenance store",
                "Durable local console job ledger (complete unclipped outputs and events)",
                "Read-only status probes: GPU/Ollama loopback, Doctor checks, Porter lanes, Pocket state files, Rescue scan",
                "Path-confined, secret-shielded repository map & documentation files",
            ],
            "can_write": [
                (
                    f"Attached workspace ({ws.root}) through guarded workspace edits "
                    + (
                        "(auto-edit ON, still undoable)"
                        if ws.auto_edit
                        else "(approval required per edit)"
                    )
                )
                if ws
                else "No workspace attached (code editing is disabled until launched with a workspace)",
                "Local Soup memory (MCP/model notes stay staged until you explicitly promote them)",
                "Local durable job ledger ($KGIRL_HOME/console_jobs.db) and conversation history",
            ],
            "can_run": [
                "Commands explicitly allowlisted for the workspace or approved interactively via modal",
                "Read-only and bounded CPU-only subsystem actions from the Whole-Repo Integration Map",
                "Sandboxed Jev specialist tasks and Builder candidate tests (verified diffs still require explicit Apply)",
            ],
            "reversible": [
                "Workspace edits (undoable via /undo or the Console undo button)",
                "Staged Soup memory fragments (promote or retire anytime)",
                "Local rescue snapshots (created via Git plumbing on refs/heads/rescue/* without touching HEAD)",
                "UI state, job drawer cleanup, and dismissible notifications",
            ],
            "not_automatic": [
                "git commit, git push, git merge, git rebase, or destructive git resets",
                "kgirl index --refresh or full chunk matrix rebuilds unless you explicitly trigger them",
                "Package installations, sudo commands, cloud writes, or credential/wallet access",
                "Deleting your original copies, worktrees, or active training checkpoints",
            ],
        },
        "surfaces": [
            {
                "name": "Web Console",
                "available": True,
                "detail": "Localhost HTTP + SSE (127.0.0.1, token-guarded)",
            },
            {
                "name": "Textual TUI",
                "available": _module_available("textual"),
                "detail": "`kgirl ui` (shares Console, Hub, and JobLedger)",
            },
            {
                "name": "CLI",
                "available": True,
                "detail": "`kgirl ...` (including `kgirl pocket`, `kgirl rescue`, `kgirl tools`)",
            },
            {
                "name": "MCP Server",
                "available": mcp_count > 0,
                "detail": f"{mcp_count} tools exposed via JSON-RPC stdio",
            },
            {
                "name": "Unix-socket Daemon",
                "available": bool(daemon_st.get("running")),
                "detail": "Running ($KGIRL_HOME/agent.sock)"
                if daemon_st.get("running")
                else "Stopped (start with `kgirl daemon start`)",
            },
        ],
        "routes": routes,
        "dependencies": dependency_inventory(console, gpu_info=gpu),
        "bundled_tools": _bundled_tools_info(),
        "hardware": {
            **gpu,
            "active_jobs": len(running_jobs),
            "total_jobs_tracked": len(jobs_list),
            "tauls": tauls_status,
        },
        "inventories": {
            "job_result_shapes": JOB_RESULT_SHAPES,
            "clipping_audit": CLIPPING_AUDIT,
        },
        "docs": docs,
    }


# --------------------------------------------------------------------------- Phase H: Whole-Repo Integration Map


def _count_files(path: Path, limit: int = 500) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return 1
    n = 0
    for p in path.rglob("*"):
        if "__pycache__" in p.parts or ".git" in p.parts:
            continue
        if p.is_file():
            n += 1
            if n >= limit:
                return n
    return n


REPO_ITEMS: list[dict[str, Any]] = [
    # ---- Layer 1: Production Harness ----
    {
        "id": "harness_assistant",
        "name": "Assistant (Atlas + Soup + Hermes + Jev)",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/assistant.py",
        "ui_view": "chat",
        "cli_hint": "kgirl ask '...'",
        "summary": "Top-level orchestrator combining structural Atlas search, Soup memory, Hermes routing, and Jev swarms.",
        "actions": [],
    },
    {
        "id": "harness_atlas",
        "name": "Atlas Structural Index & Retrieval",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/atlas",
        "ui_view": "atlas",
        "cli_hint": "kgirl search / card / blast / coupling",
        "summary": "AST symbol index, source reader, blast radius, cross-repo coupling, KGVM hybrid chunks, and secret filtering.",
        "actions": [
            {
                "id": "coupling",
                "label": "Cross-repo coupling",
                "description": "Rank indexed repos by coupling into kgirl",
            },
            {
                "id": "card",
                "label": "Architecture card",
                "description": "Generate Atlas architecture card for kgirl",
            },
        ],
    },
    {
        "id": "harness_soup",
        "name": "Soup Memory & Curation",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/soup",
        "ui_view": "memory",
        "cli_hint": "kgirl soup recall / stats / curate",
        "summary": "Persistent memory fragments with utility/support bounds, staged promotion, curation ledger, and QINCRS gate.",
        "actions": [],
    },
    {
        "id": "harness_hermes",
        "name": "Hermes Event Bus & Router",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/hermes",
        "ui_view": "vitals",
        "cli_hint": "kgirl route / trace",
        "summary": "Typed event bus, correlation envelopes, role routing (chat/build/scout/smith/jev), and backend fallbacks.",
        "actions": [],
    },
    {
        "id": "harness_jev",
        "name": "Jev Specialist Swarm",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/jev",
        "ui_view": "specialists",
        "cli_hint": "kgirl task '...' --repo .",
        "summary": "Multi-agent sandboxed coding specialists with verifier allowlists, risk gates, and trajectory promotion.",
        "actions": [],
    },
    {
        "id": "harness_mind",
        "name": "Mind, Builder & Writer",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/mind",
        "ui_view": "forge",
        "cli_hint": "kgirl chat / build / write",
        "summary": "Conversation memory, prompt budgeting, standing rules checks, multi-candidate Builder, drafts, and workspace gateway.",
        "actions": [],
    },
    {
        "id": "harness_console_ui",
        "name": "Console (Web) & Textual TUI (UI v2)",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/console",
        "ui_view": "capabilities",
        "cli_hint": "kgirl console | kgirl ui",
        "summary": "Shared Console/Hub, durable SQLite JobLedger, localhost HTTP+SSE API, Web Console, and Textual TUI.",
        "actions": [],
    },
    {
        "id": "harness_agent_service",
        "name": "Guarded Workspace Service & Daemon",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/agent_service",
        "ui_view": "services",
        "cli_hint": "kgirl daemon status | kgirl agent status",
        "summary": "Shared Unix-socket coding daemon, undo journal, policy engine, atomic apply transactions, and async jobs.",
        "actions": [],
    },
    {
        "id": "harness_helix",
        "name": "HELIX-9 Budgeted Reasoning",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/helix",
        "ui_view": "helix",
        "cli_hint": "kgirl helix run / state / audit",
        "summary": "Token-budgeted experts -> CRITIC -> SYNTHESIST orchestration with versioned STATE chains and transcript audit.",
        "actions": [],
    },
    {
        "id": "harness_holo",
        "name": "Holo Provenance Matrix Store",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/holo",
        "ui_view": "holo",
        "cli_hint": "kgirl holo status / build / query / verify",
        "summary": "Overlapping region matrix databases with cryptographic provenance chains and KGVM coarse-to-fine inference.",
        "actions": [],
    },
    {
        "id": "harness_nexus",
        "name": "Nexus Cockpit & Self-Learning",
        "layer": "harness",
        "classification": "production",
        "path": "src/kgirl/harness/nexus.py",
        "ui_view": "nexus",
        "cli_hint": "kgirl nexus status / reason / learn / trajectories / checkpoint",
        "summary": "Unified convenience cockpit: System-1/2 intuitive briefing, trajectory continuity, and monotone learning gates.",
        "actions": [
            {
                "id": "status",
                "label": "Nexus status",
                "description": "Collect full Nexus cockpit snapshot",
            },
            {
                "id": "trajectories",
                "label": "Audit trajectories",
                "description": "Inspect Soup, chat, journal, and life trajectories",
            },
            {
                "id": "learn_preview",
                "label": "Preview self-learning",
                "description": "Dry-run every learning gate; changes nothing",
            },
            {
                "id": "learn",
                "label": "Run self-learning",
                "description": "Run the monotone gates and keep what passes; changes memory",
            },
            {
                "id": "checkpoint",
                "label": "Checkpoint stores",
                "description": "Snapshot the trajectory databases under KGIRL_HOME",
            },
        ],
    },
    # ---- Layer 2: Scientific & Model Subsystems ----
    {
        "id": "ecse",
        "name": "ECSE Invariant Safety Harness",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/ecse",
        "ui_view": "repo",
        "cli_hint": "python3 -m unittest discover -s tests/ecse",
        "summary": "GenesisDial presets with non-interpolated SafetyFloor, sparse MWN coherence, Lempo bonds, Aegis compiler & CommitGate.",
        "actions": [
            {
                "id": "status",
                "label": "Dial & safety floor",
                "description": "Inspect GenesisDial presets (0/5/10) and SafetyFloor bounds",
            },
            {
                "id": "ac8_demo",
                "label": "Run AC-8 safety trace",
                "description": "Run deterministic in-memory ECSE AC-8 scenario and CommitGate trace",
            },
        ],
    },
    {
        "id": "eos_moe",
        "name": "SEQUENCE-MoE & CRT Prime Matrix Store",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/eos_moe",
        "ui_view": "repo",
        "cli_hint": "python3 -m kgirl.eos_moe build --help",
        "summary": "Tier-A Retrieval-MoE router, deterministic 256-record dyadic corpus, CRT prime-addressed MatrixDB store, and G0-G4 gates.",
        "actions": [
            {
                "id": "corpus_stats",
                "label": "Corpus & CRT summary",
                "description": "Build 64-record dyadic sample and report CRT prime store schema",
            },
        ],
    },
    {
        "id": "guild",
        "name": "Guild Multi-Agent Corroboration & DeltaLinear",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/guild",
        "ui_view": "repo",
        "cli_hint": "python3 -m kgirl.guild --help",
        "summary": "Specialist lanes, calibration, corroboration, session DeltaLinear weights (permanent weights byte-identical), and journal.",
        "actions": [
            {
                "id": "status",
                "label": "Contracts & lanes",
                "description": "Inspect registered Guild lanes, stages, and contract definitions",
            },
        ],
    },
    {
        "id": "tauls",
        "name": "TA-ULS Model, Trainer & Guards",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/tauls",
        "ui_view": "repo",
        "cli_hint": "python3 -m kgirl.tauls --help",
        "summary": "TA-ULS architecture, training loop, CoherenceGuard, KFP fluctuation guard, ThermalGuard, morphing, and HP search. Read-only here.",
        "safety_note": "Read-only inspection only; never starts, pauses, or competes with CUDA training.",
        "actions": [
            {
                "id": "status",
                "label": "Configs & Stage-2 report",
                "description": "Inspect TA-ULS guard defaults and latest Stage-2 gate report (read-only)",
            },
        ],
    },
    {
        "id": "temper",
        "name": "TEMPER Exact-Power Planner & Swap Gate",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/temper",
        "ui_view": "repo",
        "cli_hint": "python3 -m kgirl.temper plan --delta 0.05",
        "summary": "Exact McNemar power planner, leak-free Stage-2 evaluation suite, and hardened model-swap gate.",
        "actions": [
            {
                "id": "plan",
                "label": "Exact-power table",
                "description": "Compute exact vs Connor sample sizes across delta = 0.05, 0.08, 0.10",
            },
        ],
    },
    {
        "id": "efl",
        "name": "Emergent Fractal Law (EFL v2.0) & Trajectory Registry",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/efl",
        "ui_view": "repo",
        "cli_hint": "kgirl efl verify|closure|coherence|trajectories",
        "summary": "Repaired EFL v2.0 mathematical core (Hutchinson W_1, local 3-scale + 4-cell closure, regularized wake PDEs, Kuramoto coherence) and public-safe cross-trajectory registry.",
        "actions": [
            {
                "id": "verify",
                "label": "Verify EFL v2.0 (E01-E12)",
                "description": "Run all 12 deterministic CPU-only L0 EFL verification checks",
            },
            {
                "id": "trajectories",
                "label": "Cross-trajectory registry",
                "description": "Inspect verified research trajectories, shared invariants, and documented dead ends",
            },
            {
                "id": "coherence",
                "label": "Kuramoto coherence demo",
                "description": "Compare Kuramoto & spectral coherence on identical, orthogonal, and antipodal ensembles",
            },
        ],
    },
    {
        "id": "iwme",
        "name": "IWME Verification Bench & IRT",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/iwme",
        "ui_view": "repo",
        "cli_hint": "python3 -m kgirl.iwme verify --fast",
        "summary": "Information-theoretic persistence verification suite (59 fast checks), IRT curves, attention, and cascade models.",
        "actions": [
            {
                "id": "verify_fast",
                "label": "Verify (--fast)",
                "description": "Run fast CPU IWME verification checks (~4s)",
            },
        ],
    },
    {
        "id": "life",
        "name": "Algorithmic Life Equation",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/life",
        "ui_view": "vitals",
        "cli_hint": "python3 -m kgirl.life steady --energy 0.5",
        "summary": "Closed-form steady states (F*, O*, E_crit), early-warning indicators, perturbation/ablation axes, and replica stagger.",
        "actions": [
            {
                "id": "steady",
                "label": "Steady state (E=0.5)",
                "description": "Compute closed-form F*, O*, and E_crit at energy=0.5",
            },
        ],
    },
    {
        "id": "vessel",
        "name": "Vessel Geometric Invariance & Soulpack",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/vessel",
        "ui_view": "repo",
        "cli_hint": "python3 -m kgirl.vessel invariance",
        "summary": "Geometric invariance signatures (linear CKA), hash-chained MatrixDB ledger, autopilot RSI levels, and CarryOn soulpack export.",
        "actions": [
            {
                "id": "status",
                "label": "Vessel DB status",
                "description": "Inspect $KGIRL_HOME/vessel/matrix.db status (read-only)",
            },
            {
                "id": "invariance",
                "label": "Quick invariance check",
                "description": "Verify geometric invariance on a small CPU ReferenceLM",
            },
        ],
    },
    {
        "id": "nihiline",
        "name": "Nihiline c-BPE-ECL Calibration Lab",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/nihiline",
        "ui_view": "repo",
        "cli_hint": "python3 -m kgirl.nihiline scar",
        "summary": "Electrochemiluminescence log-linear calibration curves, scar boundaries, protocol simulator, and amplification chains.",
        "actions": [
            {
                "id": "scar",
                "label": "Scar & amplification report",
                "description": "Compute CEA/AFP scar report and amplification chain summary",
            },
        ],
    },
    {
        "id": "resonance",
        "name": "Resonance (MF-DFA, H0 Topology, PLL, Spiking)",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/resonance",
        "ui_view": "repo",
        "cli_hint": "python3 -c 'import kgirl.resonance'",
        "summary": "Validated RVSE v2.1 core: DFA/MF-DFA fractal scaling, exact H0 persistent homology, digital PLL, and CFAR resonator bank.",
        "actions": [
            {
                "id": "analyze",
                "label": "Run deterministic demo",
                "description": "Analyze a ChaosRNG signal with DFA, R/S, and H0 persistent homology",
            },
        ],
    },
    {
        "id": "evolve",
        "name": "Evolve (ChaosRNG & MAP-Elites)",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/evolve",
        "ui_view": "repo",
        "cli_hint": "python3 -m kgirl.evolve assay|fuel|life",
        "summary": "Deterministic chaotic PRNG (ChaosRNG — house standard across kgirl) and MAP-Elites Pareto assay/fuel/life evolution.",
        "actions": [
            {
                "id": "chaos_check",
                "label": "ChaosRNG verification",
                "description": "Run 10,000-sample ChaosRNG distribution and seed-repeatability check",
            },
        ],
    },
    {
        "id": "neutronics",
        "name": "Neutronics Lattice-Physics Surrogate",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/neutronics",
        "ui_view": "repo",
        "cli_hint": "python3 -m kgirl.neutronics --help",
        "summary": "NuRea PWR fuel-rod enrichment dataset and cross-validated lattice-physics surrogate.",
        "actions": [
            {
                "id": "status",
                "label": "Feature sets & targets",
                "description": "Inspect NuRea surrogate feature sets, targets, and CV seeds",
            },
        ],
    },
    {
        "id": "data_analyzer",
        "name": "Data Analyzer Package",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/kgirl/data_analyzer",
        "ui_view": "repo",
        "cli_hint": "python3 -m kgirl.data_analyzer --help",
        "summary": "Restored multi-module analyzer covering anomaly detection, correlation, patterns, statistics, and time series.",
        "actions": [
            {
                "id": "status",
                "label": "Inspect analyzer config",
                "description": "Show Data Analyzer configuration and available analysis modules",
            },
        ],
    },
    {
        "id": "julia_services",
        "name": "Julia Services & Bridges",
        "layer": "subsystems",
        "classification": "capability-module",
        "path": "src/julia",
        "ui_view": "repo",
        "cli_hint": "julia --compiled-modules=no src/julia/server.jl",
        "summary": "Julia HTTP server, TA-ULS bridge, NuRea backend, quantum memory, and vibrational lattice scripts.",
        "actions": [
            {
                "id": "status",
                "label": "Julia probe & scripts",
                "description": "Check Julia availability on PATH and list src/julia/*.jl services",
            },
        ],
    },
    {
        "id": "advanced_embedding_pipeline",
        "name": "Advanced Embedding Pipeline",
        "layer": "subsystems",
        "classification": "separate-project",
        "path": "advanced_embedding_pipeline",
        "ui_view": "repo",
        "cli_hint": "inspect files under advanced_embedding_pipeline/",
        "summary": "Separate embedding pipeline package housed in the repository root.",
        "actions": [],
    },
    {
        "id": "newthought_model",
        "name": "NewThought Model Project",
        "layer": "subsystems",
        "classification": "separate-project",
        "path": "newthought_model",
        "ui_view": "repo",
        "cli_hint": "inspect files under newthought_model/",
        "summary": "Separate neural architecture/model experiment package in the repository root.",
        "actions": [],
    },
    # ---- Layer 3: Bundled Standalone Tools ----
    {
        "id": "tool_pocket",
        "name": "Pocket (Pixel USB Node & Vault Backup)",
        "layer": "tools",
        "classification": "bundled-tool",
        "path": "tools/pocket",
        "ui_view": "pocket",
        "cli_hint": "kgirl pocket status|watch|up|down|backup|drill|bench",
        "summary": "Bundled Pixel/Termux USB mini-brain controller & encrypted off-site vault backup; writes $KGIRL_HOME/pocket.json.",
        "actions": [
            {
                "id": "pocket_status",
                "label": "Read-only pocket state",
                "description": "Read pocket.json and local state files (never invokes adb)",
            },
        ],
    },
    {
        "id": "tool_rescue",
        "name": "Rescue (Cross-Product Stale-Work Recovery)",
        "layer": "tools",
        "classification": "bundled-tool",
        "path": "tools/rescue",
        "ui_view": "rescue",
        "cli_hint": "kgirl rescue scan --platform all",
        "summary": "Bundled cross-CLI stale-work scanner, markdown recorder, and non-destructive Git plumbing snapshotter.",
        "actions": [
            {
                "id": "rescue_scan",
                "label": "Run read-only scan",
                "description": "Run `tools/rescue/scripts/rescue.py scan --json`",
            },
        ],
    },
    {
        "id": "tool_web",
        "name": "kgirl-web (R7800 Router UI & LAN Chat Proxy)",
        "layer": "tools",
        "classification": "bundled-tool",
        "path": "tools/web",
        "ui_view": "repo",
        "cli_hint": "sh tools/web/deploy.sh",
        "summary": "OpenWrt R7800 uhttpd CGI search UI over the router chunk index + desktop kgirl-lanchat proxy.",
        "actions": [
            {
                "id": "list",
                "label": "Bundled tools status",
                "description": "Verify all bundled tool entrypoints under tools/",
            },
        ],
    },
    {
        "id": "tool_helix_kernel",
        "name": "helix_kernel (Standalone Reference Kernel)",
        "layer": "tools",
        "classification": "bundled-tool",
        "path": "tools/helix_kernel",
        "ui_view": "helix",
        "cli_hint": "python3 tools/helix_kernel/run_tests.py",
        "summary": "Zero-dependency HELIX-9 DurableStore, axis clamping, and offline transcript failure taxonomy reference.",
        "actions": [
            {
                "id": "helix_kernel_audit",
                "label": "Run 20-check self-audit",
                "description": "Execute tools/helix_kernel/run_tests.py offline",
            },
        ],
    },
    {
        "id": "tool_acceptance",
        "name": "Sealed Matrix Certifier & P1 Benchmark Fixtures",
        "layer": "tools",
        "classification": "bundled-tool",
        "path": "tools",
        "ui_view": "repo",
        "cli_hint": "python3 tools/certify_matrix.py --help",
        "summary": "Leaf-based sealed acceptance matrix certifier (`certify_matrix.py`) and Tier-S P1 benchmark authoring/exec fixtures.",
        "actions": [],
    },
    # ---- Layer 4: Repository Support, Research & Archival ----
    {
        "id": "support_scripts",
        "name": "Scripts (Smoke, Stage-2, Router, Hooks)",
        "layer": "support",
        "classification": "support",
        "path": "scripts",
        "ui_view": "repo",
        "cli_hint": "python3 scripts/smoke/check_all.py",
        "summary": "Operational scripts: offline smoke suite, Stage-2 SFT & swap drivers, pre-push privacy scan, and router build.",
        "actions": [],
    },
    {
        "id": "support_tests",
        "name": "Test Suites (14+ Regression Suites)",
        "layer": "support",
        "classification": "support",
        "path": "tests",
        "ui_view": "repo",
        "cli_hint": "python3 -m unittest discover -s tests/harness",
        "summary": "Unit and integration suites across harness, console, UI, EFL, ECSE, EoS-MoE, Guild, TA-ULS, TEMPER, IWME, Life, Vessel, Nihiline, Resonance, and P1.",
        "actions": [],
    },
    {
        "id": "support_docs",
        "name": "Documentation, Plans & Archived Branches",
        "layer": "support",
        "classification": "support",
        "path": "docs",
        "ui_view": "capabilities",
        "cli_hint": "docs/harness/UI_UPGRADE_EXECUTION_PLAN.md",
        "summary": "Architecture docs, UI/Console contracts, handoffs, and the 2026-12-05 archived branch review guide.",
        "actions": [],
    },
    {
        "id": "support_frontend",
        "name": "frontend/ (Separate TypeScript/React Artifacts)",
        "layer": "support",
        "classification": "separate-project",
        "path": "frontend",
        "ui_view": "repo",
        "cli_hint": "separate React artifacts — NOT the kgirl console",
        "summary": "Standalone TypeScript/React mockups/artifacts; kept separate from the active kgirl console in src/kgirl/harness/console/static/.",
        "actions": [],
    },
    {
        "id": "support_legacy",
        "name": "legacy/ (Quarantined Archival Code)",
        "layer": "support",
        "classification": "archival",
        "path": "legacy",
        "ui_view": "repo",
        "cli_hint": "KGIRL_INDEX_LEGACY=1 to include in Atlas",
        "summary": "Phase-0 quarantined pre-reorganization modules and legacy tests; still importable via kgirl.__path__ but excluded from default Atlas index.",
        "actions": [],
    },
    {
        "id": "support_research",
        "name": "research/, configs/, data/, examples/",
        "layer": "support",
        "classification": "experiment",
        "path": "research",
        "ui_view": "repo",
        "cli_hint": "inspect research/ & configs/",
        "summary": "Experimental notebooks, manuscripts, originals, configurations, fixtures, and examples (not enabled chat capabilities).",
        "actions": [],
    },
    {
        "id": "support_runs",
        "name": "runs/ & outputs/ (Generated Artifacts)",
        "layer": "support",
        "classification": "generated",
        "path": "runs",
        "ui_view": "repo",
        "cli_hint": "git-ignored experiment outputs & checkpoints",
        "summary": "Git-ignored local experiment runs, TA-ULS checkpoints, Stage-2 gate reports, and generated outputs.",
        "actions": [],
    },
]


def repo_map(console: Any, query: str = "", layer: str = "") -> dict[str, Any]:
    """Return the searchable, classified Whole-Repo Integration Map."""
    root = repo_root()
    q = (query or "").strip().lower()
    want_layer = (layer or "").strip().lower()
    items: list[dict[str, Any]] = []
    for spec in REPO_ITEMS:
        if want_layer and spec["layer"] != want_layer:
            continue
        haystack = " ".join(
            [
                spec["id"],
                spec["name"],
                spec["layer"],
                spec["classification"],
                spec["path"],
                spec["summary"],
                spec.get("cli_hint", ""),
                " ".join(
                    a["label"] + " " + a["description"]
                    for a in spec.get("actions") or []
                ),
            ]
        ).lower()
        if q and not all(tok in haystack for tok in q.split()):
            continue
        target = root / spec["path"]
        items.append(
            {
                **spec,
                "exists": target.exists(),
                "file_count": _count_files(target),
            }
        )

    indexed_repos = [dict(r) for r in console.a.atlas.repos()]
    layer_counts: dict[str, int] = {}
    for s in REPO_ITEMS:
        layer_counts[s["layer"]] = layer_counts.get(s["layer"], 0) + 1

    return {
        "repo_root": str(root),
        "total": len(items),
        "layer_counts": layer_counts,
        "indexed_repos": indexed_repos,
        "items": items,
    }


_FORBIDDEN_INSPECT_PARTS = frozenset({".git", ".ssh", ".gnupg", "private"})
_FORBIDDEN_INSPECT_EXTS = frozenset(
    {
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".gguf",
        ".pem",
        ".key",
        ".p12",
        ".jks",
        ".gpg",
    }
)


def inspect_repo_item(console: Any, rel_path: str) -> dict[str, Any]:
    """Lazy, strictly path-confined, secret-shielded inspector for any file or folder in the repo."""
    root = repo_root().resolve()
    clean = (rel_path or "").strip().lstrip("/")
    if not clean:
        target = root
        rel_norm = ""
    else:
        target = (root / clean).resolve()
        if not target.is_relative_to(root):
            raise PermissionError("path escapes repository root")
        rel_norm = target.relative_to(root).as_posix()
        parts_lower = {p.lower() for p in target.relative_to(root).parts}
        if (
            parts_lower & _FORBIDDEN_INSPECT_PARTS
            or any(p.startswith(".env") and p != ".env.example" for p in parts_lower)
            or any("wallet" in p or "tithe" in p for p in parts_lower)
        ):
            raise PermissionError(
                f"path {rel_norm!r} is protected and cannot be opened here"
            )

    if not target.exists():
        raise ValueError(f"not found in repository: {rel_norm or '.'}")

    if target.is_dir():
        entries: list[dict[str, Any]] = []
        for child in sorted(
            target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
        ):
            if child.name in (
                ".git",
                "__pycache__",
                ".pytest_cache",
                ".venv",
                "node_modules",
            ):
                continue
            crel = child.relative_to(root).as_posix()
            entries.append(
                {
                    "name": child.name,
                    "path": crel,
                    "kind": "dir" if child.is_dir() else "file",
                    "bytes": child.stat().st_size if child.is_file() else None,
                }
            )
            if len(entries) >= 200:
                break
        readme_text = ""
        readme_path = target / "README.md"
        if readme_path.is_file():
            raw = readme_path.read_text(encoding="utf-8", errors="replace")[:16000]
            if not secret_reason(readme_path.relative_to(root).as_posix(), raw):
                readme_text = raw
        return {
            "kind": "dir",
            "path": rel_norm or ".",
            "entries": entries,
            "readme": readme_text,
        }

    if target.suffix.lower() in _FORBIDDEN_INSPECT_EXTS:
        raise PermissionError(
            f"refusing to read binary/protected file type: {target.suffix}"
        )

    max_bytes = 256 * 1024
    raw_bytes = target.read_bytes()
    truncated = len(raw_bytes) > max_bytes
    text = raw_bytes[:max_bytes].decode("utf-8", errors="replace")
    why = secret_reason(rel_norm, text)
    if why:
        raise PermissionError(f"{rel_norm} looks like it holds a secret ({why})")

    outline: list[dict[str, Any]] = []
    try:
        for repo in console.a.atlas.repos():
            if Path(repo["root"]).resolve() == root or repo["name"] == "kgirl":
                rows = console.a.atlas.outline(repo["name"], rel_norm)
                if rows:
                    outline = [dict(r) for r in rows[:100]]
                    break
    except Exception:  # noqa: BLE001
        outline = []

    return {
        "kind": "file",
        "path": rel_norm,
        "bytes": len(raw_bytes),
        "truncated": truncated,
        "omitted_bytes": max(0, len(raw_bytes) - max_bytes),
        "text": text,
        "outline": outline,
    }


# --------------------------------------------------------------------------- Live Training-Safe Subsystem Runner


def _bounded_int(value: Any, *, default: int, low: int, high: int) -> int:
    """Parse a UI/API integer while keeping a subsystem action within its CPU budget."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(low, min(high, parsed))


def _bounded_float(value: Any, *, default: float, low: float, high: float) -> float:
    """Parse a UI/API float while keeping downstream scientific formulas well-defined."""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return max(low, min(high, parsed))


def run_subsystem_action(
    console: Any,
    subsystem: str,
    action: str,
    params: dict[str, Any] | None = None,
    emit: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Run a real, bounded, CPU-only, training-safe subsystem action and return a structured result."""
    sub = (subsystem or "").strip().lower()
    act = (action or "").strip().lower()
    p = dict(params or {})
    say = emit or (lambda *a, **k: None)
    root = repo_root()

    # Map repo-map item ids cleanly to canonical subsystem names
    alias = {
        "harness_atlas": "atlas",
        "harness_nexus": "nexus",
        "tool_pocket": "tools",
        "tool_rescue": "tools",
        "tool_web": "tools",
        "tool_helix_kernel": "tools",
        "julia_services": "julia",
    }
    sub = alias.get(sub, sub)

    if sub == "nexus":
        from ..nexus import Nexus

        nx = Nexus(console.a)
        if act == "trajectories":
            say("status", text="auditing Soup, chats, journal, and life trajectories")
            summary = json_safe(nx.inspect_trajectories())
            return {
                "subsystem": sub,
                "action": act,
                "ok": True,
                "data": summary,
                "render": json.dumps(summary, indent=2),
            }
        if act == "reason":
            goal = str(p.get("goal") or "").strip()
            if not goal:
                raise ValueError("nexus/reason requires params.goal")
            say(
                "status",
                text=f"running Nexus System-1/2 intuitive reasoning for: {goal[:80]}",
            )
            ws = str(console.workspace.root) if console.workspace is not None else None
            plan = nx.reason(goal, workspace=ws, repo=p.get("repo") or None)
            return {
                "subsystem": sub,
                "action": act,
                "ok": True,
                "data": json_safe(plan.to_dict()),
                "render": plan.render(),
            }
        if act in ("learn_preview", "learn"):
            if act == "learn":
                confirm = getattr(console, "_confirm", None)
                if not callable(confirm):
                    raise PermissionError(
                        "nexus/learn requires interactive user approval (use learn_preview for dry run)"
                    )
                if not confirm(
                    "Run Nexus self-learning?",
                    "Runs monotone gates offline and may update local memory.",
                ):
                    raise PermissionError("the user declined to run nexus/learn")
            say(
                "status",
                text="running the monotone Improve, Enhance, Upgrade gates"
                + (" (dry run)" if act == "learn_preview" else ""),
            )
            rep = nx.learn(dry_run=act == "learn_preview", offline=True)
            return {
                "subsystem": sub,
                "action": act,
                "ok": True,
                "data": json_safe(rep.to_dict()),
                "render": rep.render(),
            }
        if act == "checkpoint":
            say("status", text="snapshotting the local trajectory stores")
            snap = json_safe(nx.checkpoint_trajectories())
            return {
                "subsystem": sub,
                "action": act,
                "ok": True,
                "data": snap,
                "render": json.dumps(snap, indent=2),
            }
        say("status", text="collecting Nexus cockpit status")
        st = json_safe(nx.status())
        rendered = (
            nx.render_status(st)
            if callable(getattr(nx, "render_status", None))
            else json.dumps(st, indent=2)
        )
        return {
            "subsystem": sub,
            "action": act or "status",
            "ok": True,
            "data": st,
            "render": rendered,
        }

    if sub == "ecse":
        if act == "ac8_demo":
            from ...ecse.harness import run_ac8_trace

            say(
                "status",
                text="running deterministic in-memory ECSE AC-8 invariant trace",
            )
            trace = json_safe(run_ac8_trace())
            return {
                "subsystem": sub,
                "action": act,
                "ok": True,
                "data": trace,
                "render": json.dumps(trace, indent=2),
            }
        from ...ecse import GenesisDial, SafetyFloor

        say("status", text="inspecting ECSE GenesisDial presets and SafetyFloor")
        presets = {}
        for lvl in (0.0, 5.0, 10.0):
            d = GenesisDial(lvl)
            presets[str(lvl)] = json_safe(d.params)
        floor = json_safe(SafetyFloor())
        data = {"presets": presets, "safety_floor": floor}
        return {
            "subsystem": sub,
            "action": act or "status",
            "ok": True,
            "data": data,
            "render": json.dumps(data, indent=2),
        }

    if sub == "eos_moe":
        from ...eos_moe.corpus import build_expanded_corpus
        from ...eos_moe import constants as eos_const

        say(
            "status",
            text="building deterministic 64-record SEQUENCE-MoE dyadic corpus sample",
        )
        count = _bounded_int(p.get("count"), default=64, low=1, high=256)
        recs = build_expanded_corpus(target_count=count, seed=0.4123)
        domains: dict[str, int] = {}
        for r in recs:
            dom = str(r.get("domain") or r.get("kind") or "unknown")
            domains[dom] = domains.get(dom, 0) + 1
        consts = {
            k: json_safe(getattr(eos_const, k)) for k in dir(eos_const) if k.isupper()
        }
        data = {"sample_records": len(recs), "domains": domains, "constants": consts}
        return {
            "subsystem": sub,
            "action": act or "corpus_stats",
            "ok": True,
            "data": data,
            "render": json.dumps(data, indent=2),
        }

    if sub == "guild":
        from ...guild import contracts

        say("status", text="inspecting Guild lanes, stages, and contract invariants")
        data = {
            "lanes": json_safe(contracts.LANES),
            "stages": json_safe(contracts.STAGES),
            "delta_linear_rule": "Session deltas leave permanent weights byte-identical; loaders use weights_only=True.",
        }
        return {
            "subsystem": sub,
            "action": act or "status",
            "ok": True,
            "data": data,
            "render": json.dumps(data, indent=2),
        }

    if sub == "tauls":
        import ast

        say(
            "status",
            text="reading TA-ULS guard defaults and Stage-2 report (read-only, zero-torch, training-safe)",
        )

        def _class_defaults(path: Path, cls_name: str) -> dict[str, Any]:
            out: dict[str, Any] = {}
            if not path.is_file():
                return out
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == cls_name:
                    for item in node.body:
                        if (
                            isinstance(item, ast.AnnAssign)
                            and isinstance(item.target, ast.Name)
                            and item.value is not None
                        ):
                            try:
                                out[item.target.id] = ast.literal_eval(item.value)
                            except (ValueError, SyntaxError):
                                out[item.target.id] = ast.unparse(item.value)
            return out

        tc_defaults = _class_defaults(root / "src/kgirl/tauls/train.py", "TrainConfig")
        mc_defaults = _class_defaults(root / "src/kgirl/tauls/model.py", "TAULSConfig")
        gate_path = root / "runs" / "tauls" / "stage2" / "gate_report.json"
        gate_report = None
        if gate_path.is_file():
            try:
                gate_report = json.loads(gate_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                gate_report = {"error": "unreadable gate_report.json"}
        data = {
            "read_only": True,
            "torch_loaded": False,
            "guards": {
                k: tc_defaults.get(k)
                for k in (
                    "guard",
                    "guard_beta",
                    "guard_warmup",
                    "guard_max_skips",
                    "kfp_guard",
                    "kfp_guard_max",
                    "thermal_guard",
                    "thermal_pause_c",
                    "thermal_abort_c",
                    "thermal_check_every",
                )
                if k in tc_defaults
            },
            "default_model_config": mc_defaults,
            "stage2_gate_report": json_safe(gate_report),
        }
        return {
            "subsystem": sub,
            "action": act or "status",
            "ok": True,
            "data": data,
            "render": json.dumps(data, indent=2),
        }

    if sub == "temper":
        from ...temper.gate import connor_items, required_items

        say("status", text="computing TEMPER exact McNemar vs Connor sample-size table")
        disc = _bounded_float(p.get("discordance"), default=0.20, low=0.001, high=0.999)
        rows = []
        for delta in (0.10, 0.08, 0.05):
            rows.append(
                {
                    "delta": delta,
                    "discordance": disc,
                    "exact_items": required_items(delta, discordance=disc, exact=True),
                    "connor_items": connor_items(delta, discordance=disc),
                }
            )
        lines = [
            "delta | discordance | exact_items | connor_items",
            "------|-------------|-------------|-------------",
        ]
        for r in rows:
            lines.append(
                f"{r['delta']:<5.2f} | {r['discordance']:<11.2f} | {r['exact_items']:<11d} | {r['connor_items']}"
            )
        return {
            "subsystem": sub,
            "action": act or "plan",
            "ok": True,
            "data": {"rows": rows},
            "render": "\n".join(lines),
        }

    if sub == "efl":
        if act == "trajectories":
            from ...efl.trajectories import (
                DEAD_ENDS,
                INVARIANTS,
                TRAJECTORIES,
                format_registry,
                query_trajectories,
            )

            query = str(p.get("query") or "").strip()
            say(
                "status",
                text=f"querying EFL cross-trajectory registry ({query or 'all'})",
            )
            records = query_trajectories(query) if query else list(TRAJECTORIES)
            data = {
                "query": query,
                "count": len(records),
                "trajectories": [r.to_dict() for r in records],
                "invariants": list(INVARIANTS),
                "dead_ends": list(DEAD_ENDS),
            }
            return {
                "subsystem": sub,
                "action": act,
                "ok": True,
                "data": json_safe(data),
                "render": format_registry(records),
            }
        if act == "coherence":
            import numpy as np
            from ...efl.coherence import kuramoto_coherence, spectral_coherence

            say(
                "status",
                text="evaluating EFL v2.0 Kuramoto and spectral coherence cases",
            )
            eye = np.eye(4)
            cases = {
                "identical": np.tile(eye[0], (4, 1)),
                "orthogonal": eye,
                "antipodal": np.array([eye[0], -eye[0]]),
            }
            rows = {}
            lines = ["EFL v2.0 Coherence Check (L0):"]
            for label, mat in cases.items():
                kc = float(kuramoto_coherence(mat))
                sc = float(spectral_coherence(mat))
                rows[label] = {"kuramoto": round(kc, 6), "spectral": round(sc, 6)}
                lines.append(f"  {label:<10} : kuramoto={kc:.4f}  spectral={sc:.4f}")
            return {
                "subsystem": sub,
                "action": act,
                "ok": True,
                "data": rows,
                "render": "\n".join(lines),
            }
        from ...efl.verify import render as render_efl, run_all

        say("status", text="running all 12 EFL v2.0 L0 verification checks (E01-E12)")
        results = run_all()
        passed = sum(1 for r in results if r.passed)
        data = {
            "total": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "checks": [
                {"id": r.id, "claim": r.claim, "passed": r.passed, "detail": r.detail}
                for r in results
            ],
        }
        return {
            "subsystem": sub,
            "action": act or "verify",
            "ok": passed == len(results),
            "data": json_safe(data),
            "render": render_efl(results),
        }

    if sub == "iwme":
        from ...iwme import verify as iv

        say("status", text="running IWME fast verification bench (CPU-only)")
        results = iv.run_all(fast=True)
        passed = sum(
            1 for r in results if getattr(r, "passed", getattr(r, "ok", False))
        )
        rendered = iv.render(results)
        return {
            "subsystem": sub,
            "action": act or "verify_fast",
            "ok": passed == len(results),
            "data": {
                "total": len(results),
                "passed": passed,
                "failed": len(results) - passed,
            },
            "render": rendered,
        }

    if sub == "life":
        from ...life.analysis import LifeParams, critical_energy, steady_state

        energy = float(p.get("energy") or 0.5)
        say(
            "status",
            text=f"computing Algorithmic Life Equation steady state at energy={energy}",
        )
        lp = LifeParams()
        ss = json_safe(steady_state(lp, energy=energy))
        ecrit = float(critical_energy(lp))
        data = {
            "energy": energy,
            "critical_energy": round(ecrit, 6),
            "steady_state": ss,
        }
        return {
            "subsystem": sub,
            "action": act or "steady",
            "ok": True,
            "data": data,
            "render": json.dumps(data, indent=2),
        }

    if sub == "vessel":
        if act == "invariance":
            from ...vessel import corpus as C
            from ...vessel.invariance import verify as vessel_verify
            from ...vessel.substrate import Objective, RefConfig, ReferenceLM

            say(
                "status",
                text="training tiny CPU ReferenceLM and verifying geometric invariance",
            )
            m = ReferenceLM(RefConfig())
            X, y = C.windows(C.prose(0.11, 160), 8)
            for batch in C.batches(X, y, 64, 0.3, 120):
                m.step(batch, Objective(lr=3e-3))
            samples = _bounded_int(p.get("samples"), default=4, low=1, high=16)
            rep = vessel_verify(m, C.probe_set(6, 128, 0.1414), samples=samples)
            return {
                "subsystem": sub,
                "action": act,
                "ok": bool(rep.verified),
                "data": json_safe(rep),
                "render": rep.render(),
            }
        db_path = console.a.home / "vessel" / "matrix.db"
        if not db_path.is_file():
            data = {
                "exists": False,
                "db": str(db_path),
                "hint": "Run `python3 -m kgirl.vessel demo --db ...` to create one.",
            }
            return {
                "subsystem": sub,
                "action": "status",
                "ok": True,
                "data": data,
                "render": json.dumps(data, indent=2),
            }
        from ...vessel.demo import db_status
        from ...vessel.matrixdb import MatrixDB

        say("status", text=f"reading Vessel MatrixDB status at {db_path}")
        with MatrixDB(str(db_path)) as db:
            st = json_safe(db_status(db, None))
        return {
            "subsystem": sub,
            "action": "status",
            "ok": True,
            "data": st,
            "render": json.dumps(st, indent=2),
        }

    if sub == "nihiline":
        from ...nihiline import amplification as amp
        from ...nihiline import calibration as cal

        say("status", text="computing c-BPE-ECL scar report and amplification chains")
        scars = json_safe(cal.scar_report())
        chains = "\n\n".join(amp.chain(m).render() for m in ("CEA", "AFP"))
        rendered = json.dumps(scars, indent=2) + "\n\n" + chains
        return {
            "subsystem": sub,
            "action": act or "scar",
            "ok": True,
            "data": {"scars": scars},
            "render": rendered,
        }

    if sub == "resonance":
        import numpy as np
        from ...evolve.chaos import ChaosRNG
        from ...resonance import dfa, h0, rescaled_range

        say(
            "status",
            text="running deterministic ChaosRNG signal through Resonance (DFA, R/S, H0)",
        )
        rng = ChaosRNG(seed=0.4123)
        series = np.asarray(rng.normal(512), dtype=np.float64)
        walk = np.cumsum(series)
        dfa_alpha = (
            float(dfa(walk)[0])
            if isinstance(dfa(walk), tuple)
            else json_safe(dfa(walk))
        )
        rs_val = json_safe(rescaled_range(series))
        pts = np.asarray(rng.normal((24, 3)), dtype=np.float64)
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        hom = json_safe(h0(dist))
        data = {
            "seed": 0.4123,
            "n": 512,
            "dfa_walk": dfa_alpha,
            "rescaled_range": rs_val,
            "h0_24pts": hom,
        }
        return {
            "subsystem": sub,
            "action": act or "analyze",
            "ok": True,
            "data": data,
            "render": json.dumps(data, indent=2),
        }

    if sub == "evolve":
        import numpy as np
        from ...evolve.chaos import ChaosRNG

        say(
            "status",
            text="verifying ChaosRNG statistics and deterministic seed reproducibility",
        )
        n = _bounded_int(p.get("samples"), default=10000, low=2, high=20000)
        s1 = np.asarray(ChaosRNG(seed=0.4123).uniform(n), dtype=np.float64)
        s2 = np.asarray(ChaosRNG(seed=0.4123).uniform(n), dtype=np.float64)
        lag1 = float(np.corrcoef(s1[:-1], s1[1:])[0, 1])
        data = {
            "seed": 0.4123,
            "samples": n,
            "mean": round(float(s1.mean()), 5),
            "var": round(float(s1.var()), 5),
            "lag1_autocorr": round(lag1, 5),
            "seed_reproducible": bool(np.array_equal(s1, s2)),
        }
        return {
            "subsystem": sub,
            "action": act or "chaos_check",
            "ok": bool(data["seed_reproducible"]),
            "data": data,
            "render": json.dumps(data, indent=2),
        }

    if sub == "neutronics":
        from ...neutronics import surrogate as ns

        say("status", text="inspecting NuRea lattice-physics surrogate configuration")
        data = {
            "feature_sets": json_safe(
                list(ns.FEATURE_SETS.keys())
                if isinstance(ns.FEATURE_SETS, dict)
                else ns.FEATURE_SETS
            ),
            "targets": json_safe(ns.TARGETS),
            "cv_seeds": json_safe(ns.CV_SEEDS),
            "lambdas": json_safe(ns.LAMBDAS),
        }
        return {
            "subsystem": sub,
            "action": act or "status",
            "ok": True,
            "data": data,
            "render": json.dumps(data, indent=2),
        }

    if sub == "data_analyzer":
        from ...data_analyzer import AnalyzerConfig

        say("status", text="inspecting Data Analyzer config and analysis modules")
        analysis_dir = root / "src" / "kgirl" / "data_analyzer" / "analysis"
        mods = (
            sorted(
                f.stem for f in analysis_dir.glob("*.py") if not f.name.startswith("_")
            )
            if analysis_dir.is_dir()
            else []
        )
        cfg = AnalyzerConfig(
            db_path=console.a.home / "analyzer.db",
            cache_dir=console.a.home / "cache" / "analyzer",
        )
        data = {"config": json_safe(cfg), "analysis_modules": mods}
        return {
            "subsystem": sub,
            "action": act or "status",
            "ok": True,
            "data": data,
            "render": json.dumps(data, indent=2),
        }

    if sub == "atlas":
        from ..atlas import architecture_card, coupling, render_card

        if act == "card":
            repo_name = str(p.get("repo") or "kgirl")
            say("status", text=f"building Atlas architecture card for {repo_name}")
            card = architecture_card(console.a.atlas, repo_name)
            return {
                "subsystem": sub,
                "action": act,
                "ok": True,
                "data": json_safe(card),
                "render": render_card(card),
            }
        hub = str(p.get("hub") or "kgirl")
        say("status", text=f"computing Atlas cross-repo coupling for hub={hub}")
        rows = json_safe(coupling(console.a.atlas, hub)[:25])
        return {
            "subsystem": sub,
            "action": act or "coupling",
            "ok": True,
            "data": {"hub": hub, "rows": rows},
            "render": json.dumps(rows, indent=2),
        }

    if sub == "julia":
        say("status", text="probing Julia binary and listing src/julia services")
        jdir = root / "src" / "julia"
        scripts = sorted(f.name for f in jdir.glob("*.jl")) if jdir.is_dir() else []
        jbin = shutil.which("julia")
        data = {
            "julia_installed": jbin is not None,
            "julia_path": jbin,
            "scripts": scripts,
        }
        return {
            "subsystem": sub,
            "action": act or "status",
            "ok": True,
            "data": data,
            "render": json.dumps(data, indent=2),
        }

    if sub == "tools":
        if act == "helix_kernel_audit":
            script = root / "tools" / "helix_kernel" / "run_tests.py"
            if not script.is_file():
                raise ValueError(f"missing {script}")
            say(
                "status",
                text="running bundled tools/helix_kernel/run_tests.py (20 deterministic checks)",
            )
            r = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(script.parent),
                capture_output=True,
                text=True,
                timeout=30,
            )
            out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
            return {
                "subsystem": sub,
                "action": act,
                "ok": r.returncode == 0,
                "data": {"returncode": r.returncode},
                "render": out.strip(),
            }
        if act == "rescue_scan":
            script = root / "tools" / "rescue" / "scripts" / "rescue.py"
            if not script.is_file():
                raise ValueError(f"missing {script}")
            say("status", text="running read-only bundled rescue scan --json")
            r = subprocess.run(
                [sys.executable, str(script), "scan", "--json"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if r.returncode != 0:
                raise RuntimeError((r.stderr or r.stdout).strip()[:400])
            rows = json.loads(r.stdout)
            return {
                "subsystem": sub,
                "action": act,
                "ok": True,
                "data": {"count": len(rows), "sessions": rows},
                "render": json.dumps(rows, indent=2),
            }
        if act == "pocket_status":
            say("status", text="reading local pocket.json and state files (no adb)")
            pjson = console.a.home / "pocket.json"
            sdir = Path.home() / ".local" / "state" / "kgirl-pocket"

            def _rd(fp: Path):
                try:
                    return json.loads(fp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return None

            data = {
                "pocket_json": _rd(pjson),
                "backup": _rd(sdir / "backup.json"),
                "drill": _rd(sdir / "drill.json"),
                "bench": _rd(sdir / "bench.json"),
            }
            return {
                "subsystem": sub,
                "action": act,
                "ok": True,
                "data": data,
                "render": json.dumps(data, indent=2),
            }
        rows = _bundled_tools_info()
        return {
            "subsystem": sub,
            "action": act or "list",
            "ok": True,
            "data": {"tools": rows},
            "render": json.dumps(rows, indent=2),
        }

    raise ValueError(f"unknown subsystem action: {subsystem}/{action}")
