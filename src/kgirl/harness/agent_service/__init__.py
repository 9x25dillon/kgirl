"""Autonomous coding agent and shared workspace service for multi-CLI integration.

Used by Claude Code, Antigravity (`agy`), OpenAI Codex, and Qwen Code via `kgirl mcp`
(backed by the local Unix-socket daemon `kgirl daemon`) as well as `kgirl agent` CLI commands.
"""

from .daemon import (
    DaemonServer,
    daemon_enabled,
    daemon_ping,
    daemon_status,
    default_log_path,
    default_pid_path,
    default_socket_path,
    ensure_daemon,
    serve_stdio_proxy,
    stop_daemon,
)
from .engine import CodingService, verify_allowlist, verify_refusal
from .policy import (
    CommandPolicy,
    agent_enabled,
    apply_enabled,
    build_enabled,
    check_porter_write,
    diff_only_mode,
    safe_exec_enabled,
    validate_workspace_root,
)
from .tools import mcp_tools
from .workspaces import ChangeRecord, GuardedWorkspace, JournalStore, StagedPatch, WorkspaceRegistry

__all__ = [
    "ChangeRecord",
    "CodingService",
    "CommandPolicy",
    "DaemonServer",
    "GuardedWorkspace",
    "JournalStore",
    "StagedPatch",
    "WorkspaceRegistry",
    "agent_enabled",
    "apply_enabled",
    "build_enabled",
    "check_porter_write",
    "daemon_enabled",
    "daemon_ping",
    "daemon_status",
    "default_log_path",
    "default_pid_path",
    "default_socket_path",
    "diff_only_mode",
    "ensure_daemon",
    "mcp_tools",
    "safe_exec_enabled",
    "serve_stdio_proxy",
    "stop_daemon",
    "validate_workspace_root",
    "verify_allowlist",
    "verify_refusal",
]
