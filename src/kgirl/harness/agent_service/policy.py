"""Security policy, path boundaries, Porter claim checks, and command execution guardrails.

Every coding-service operation — whether direct workspace access (`kgirl_read`, `kgirl_patch`,
`kgirl_write`, `kgirl_run`) or an autonomous local agent run (`kgirl_code`, `kgirl_edit`,
`kgirl_build`, `jev_swarm_task`) — passes through this module first.

Fail-closed by default in raw code (preserving existing MCP unit-test guarantees), while
cleanly controlled by explicit environment flags set in the user's launcher (`~/.local/bin/kgirl`):
- `KGIRL_MCP_AGENT=1`       enable direct workspace edits/writes & autonomous coding tools over MCP
- `KGIRL_AGENT_SAFE_EXEC=1` allow non-destructive dev/test/lint/build/read-only-git commands
- `KGIRL_MCP_POLICY=diff`   force diff-first staging (`patch_id` + `kgirl_apply`) instead of direct apply
- `KGIRL_ALLOWED_ROOTS`     optional colon-separated allowlist of workspace parent directories
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
import socket
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ..atlas.secrets import secret_reason
from ..mind.floors import check_action_floors
from ..mind.workspace import allowlisted_commands, has_shell_operator

# System directories that must never be mounted as a coding workspace.
_SYSTEM_FORBIDDEN = (
    "/etc", "/proc", "/sys", "/dev", "/usr", "/bin", "/sbin",
    "/lib", "/lib64", "/boot", "/root", "/run", "/var/run",
)

# Home subdirectories holding credentials, keys, or managed clone caches.
_HOME_FORBIDDEN_REL = (
    ".ssh", ".gnupg", ".aws", ".kube", ".config/gh", ".kgirl/repos",
)

# Home subdirectories that may never be written to through the coding service.
_HOME_NO_WRITE_REL = (
    ".kgirl",
    ".claude",
    ".codex",
    ".gemini",
    ".qwen",
)

# Binaries that are always refused under safe-exec (require explicit KGIRL_VERIFY_ALLOWLIST if ever wanted).
_HARD_DENY_BINS = frozenset({
    "rm", "rmdir", "shred", "unlink",
    "sudo", "su", "doas", "pkexec",
    "dd", "mkfs", "fdisk", "parted", "mount", "umount",
    "chmod", "chown", "chgrp", "chattr",
    "kill", "pkill", "killall",
    "curl", "wget", "http", "aria2c",
    "ssh", "scp", "sftp", "rsync", "nc", "ncat", "netcat", "socat", "telnet", "ftp",
    "gh", "glab", "huggingface-cli", "hf",
    "systemctl", "service", "shutdown", "reboot", "poweroff",
    "pacman", "yay", "paru", "apt", "apt-get", "dpkg", "dnf", "yum", "rpm", "brew",
    "sh", "bash", "zsh", "fish", "dash", "ksh", "csh", "tcsh",
    "eval", "exec", "xargs", "nohup", "crontab", "at",
})

# Safe Python `-m` modules for testing, syntax checks, linting, and read-only diagnostics.
_SAFE_PY_MODULES = frozenset({
    "pytest", "unittest", "py_compile", "compileall", "doctest",
    "ruff", "mypy", "flake8", "black", "isort", "pylint", "pyright", "coverage",
    "json.tool", "ast", "pip",  # pip checked further below (list/show/check only)
})
_SAFE_PIP_SUBS = frozenset({"list", "show", "check", "freeze", "--version", "-V"})

# Safe read-only git subcommands (mutations like commit/push/merge/rebase/reset/clean are blocked).
_SAFE_GIT_SUBS = frozenset({
    "status", "diff", "log", "show", "rev-parse", "ls-files",
    "blame", "grep", "describe", "shortlog", "rev-list", "cat-file",
})
_GIT_BRANCH_WRITE_FLAGS = frozenset({
    "-d", "-D", "-m", "-M", "-c", "-C", "--delete", "--move", "--copy",
    "--set-upstream-to", "-u", "--unset-upstream",
})
_GIT_TAG_WRITE_FLAGS = frozenset({"-a", "-s", "-u", "-f", "-d", "--delete", "--annotate", "--sign", "--force"})

# Safe package/build runner subcommands (no install/publish/deploy).
_SAFE_JS_RUNNER_SUBS = frozenset({"test", "lint", "typecheck", "check", "build", "fmt", "format"})
_BLOCKED_NPM_RUN_TARGETS = frozenset({"publish", "deploy", "release", "prepublish", "postpublish"})
_SAFE_NPX_TOOLS = frozenset({"tsc", "vitest", "jest", "eslint", "prettier", "biome", "tsx", "mocha"})
_SAFE_CARGO_SUBS = frozenset({"test", "check", "clippy", "build", "fmt", "doc", "bench", "metadata", "tree"})
_SAFE_GO_SUBS = frozenset({"test", "vet", "build", "fmt", "list", "doc", "version"})
_SAFE_MAKE_TARGETS = frozenset({"test", "tests", "check", "lint", "build", "fmt", "format", "typecheck", "verify", "all"})
_SAFE_STANDALONE_BINS = frozenset({
    "pytest", "ruff", "mypy", "pyright", "flake8", "black", "isort",
    "eslint", "prettier", "tsc", "vitest", "jest", "mocha", "biome",
    "rg", "grep", "ls", "wc", "head", "tail", "cat", "tree", "file", "stat", "diff",
    "nvidia-smi",
})
_FIND_DANGEROUS_FLAGS = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf", "-fls"})

_SHELL_INJECTION_RE = re.compile(r"`|\$\(|\n|\r")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SAFE_ENV_KEYS = frozenset({
    "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED", "PYTHONWARNINGS",
    "KGIRL_HOME", "KGIRL_CODE", "KGIRL_LIFE", "KGIRL_LOCAL_ONLY", "KGIRL_MIND_CTX",
    "NODE_ENV", "CI", "RUST_BACKTRACE", "RUST_LOG", "GOFLAGS", "FORCE_COLOR", "NO_COLOR",
})


def agent_enabled() -> bool:
    """Whether MCP direct workspace writes & autonomous coding agent calls are enabled."""
    return os.environ.get("KGIRL_MCP_AGENT") == "1"


def safe_exec_enabled() -> bool:
    """Whether non-destructive dev/test/lint/read-only commands are permitted without explicit allowlist."""
    return os.environ.get("KGIRL_AGENT_SAFE_EXEC") == "1"


def diff_only_mode() -> bool:
    """When set to 'diff' / 'diff_only' / 'preview', writes & agent runs stage patches instead of direct-apply."""
    return os.environ.get("KGIRL_MCP_POLICY", "").strip().lower() in ("diff", "diff_only", "preview")


def apply_enabled() -> bool:
    return os.environ.get("KGIRL_MCP_APPLY") == "1"


def build_enabled() -> bool:
    return os.environ.get("KGIRL_MCP_BUILD") == "1"


def _is_same_or_child(path: Path, ancestor: Path) -> bool:
    return path == ancestor or ancestor in path.parents


def validate_workspace_root(root: str | os.PathLike, *, write: bool = False) -> Path:
    """Validate and resolve a project workspace directory.

    Rejects filesystem root, `$HOME` itself, system directories, credential folders,
    and `~/.kgirl/repos/*` (Atlas clone cache). When `write=True`, also blocks agent
    config directories and `~/.kgirl`.
    """
    raw = str(root or "").strip()
    if not raw:
        raise PermissionError("workspace path is required")
    resolved = Path(raw).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(f"workspace directory does not exist: {raw}")
    if resolved == Path(resolved.anchor):
        raise PermissionError("refusing filesystem root as a workspace")
    home = Path.home().resolve()
    if resolved == home:
        raise PermissionError("refusing home directory as a workspace; pass a specific project folder")
    for sys_dir in _SYSTEM_FORBIDDEN:
        if _is_same_or_child(resolved, Path(sys_dir)):
            raise PermissionError(f"refusing system directory as a workspace: {resolved}")
    for rel in _HOME_FORBIDDEN_REL:
        if _is_same_or_child(resolved, (home / rel).resolve()):
            raise PermissionError(f"refusing protected directory as a workspace: {resolved}")
    if write:
        for rel in _HOME_NO_WRITE_REL:
            if _is_same_or_child(resolved, (home / rel).resolve()):
                raise PermissionError(f"refusing writes inside protected directory: {resolved}")
    allow_env = os.environ.get("KGIRL_ALLOWED_ROOTS", "").strip()
    if allow_env:
        allowed = [Path(p.strip()).expanduser().resolve() for p in allow_env.split(":") if p.strip()]
        if allowed and not any(_is_same_or_child(resolved, a) for a in allowed):
            raise PermissionError(
                f"workspace {resolved} is outside KGIRL_ALLOWED_ROOTS ({', '.join(str(a) for a in allowed)})"
            )
    return resolved


# ------------------------------------------------------------------ Porter claim & protect checks

def _porter_db_path() -> Path:
    if os.environ.get("AURIC_PORTER_DB"):
        return Path(os.environ["AURIC_PORTER_DB"]).expanduser()
    base = os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")
    return Path(base) / "auric" / "porter.sqlite"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _session_alive(row: sqlite3.Row, now: datetime, host: str, ttl_s: float = 3600.0) -> bool:
    if row["ended"]:
        return False
    try:
        seen = datetime.fromisoformat(row["last_seen"])
        if seen.tzinfo is None:
            seen = seen.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return False
    if (now - seen).total_seconds() > ttl_s:
        return False
    pid = row["pid"]
    if pid and row["host"] == host:
        return _pid_alive(int(pid))
    return True


def _git_common_dir(root: Path) -> Path | None:
    """Resolve a git checkout/worktree's shared `.git` common directory without spawning git."""
    dot = root / ".git"
    try:
        if dot.is_dir():
            return dot.resolve()
        if dot.is_file():
            line = dot.read_text(encoding="utf-8").strip()
            if line.lower().startswith("gitdir:"):
                gitdir = (root / line.split(":", 1)[1].strip()).resolve()
                commondir_file = gitdir / "commondir"
                if commondir_file.is_file():
                    return (gitdir / commondir_file.read_text(encoding="utf-8").strip()).resolve()
                return gitdir
    except OSError:
        return None
    return None


def _paths_overlap(claimed: str, target_rel: str) -> bool:
    """True when `claimed` (file, dir, or glob) overlaps repo-relative `target_rel`."""
    c = claimed.strip().strip("/")
    t = target_rel.strip().strip("/")
    if not c or not t:
        return False
    if c == "." or c == "*":
        return True
    if any(ch in c for ch in "*?["):
        return fnmatch.fnmatch(t, c) or fnmatch.fnmatch(Path(t).name, c)
    return t == c or t.startswith(c + "/") or c.startswith(t + "/")


def porter_fail_closed_enabled() -> bool:
    """Return whether missing or unreadable Porter state must deny shared writes."""
    return os.environ.get("KGIRL_PORTER_FAIL_CLOSED") == "1"


def _porter_unavailable(db_path: Path, reason: str, fail_closed: bool) -> str | None:
    if not fail_closed:
        return None
    return f"Porter fail-closed: cannot verify shared-write claims ({reason}: {db_path})"


def check_porter_write(
    workspace_root: Path,
    rel_path: str,
    caller_session: str | None = None,
    *,
    fail_closed: bool | None = None,
) -> str | None:
    """Check Porter's SQLite ledger before editing rel_path.

    Returns None for a permitted write, or a reason string for a denied write.
    By default, missing, unreadable, or corrupt Porter state remains advisory and
    returns None, preserving live-session behavior before the P2 cutover.
    When fail_closed is true (or KGIRL_PORTER_FAIL_CLOSED=1), those same
    failures deny the write. In that mode KGIRL_IGNORE_PORTER=1 is ignored.
    """
    fail_closed = porter_fail_closed_enabled() if fail_closed is None else fail_closed
    if os.environ.get("KGIRL_IGNORE_PORTER") == "1" and not fail_closed:
        return None
    db_path = _porter_db_path()
    try:
        if not db_path.is_file():
            return _porter_unavailable(db_path, "database is missing", fail_closed)
    except OSError as exc:
        return _porter_unavailable(db_path, f"database is unreadable ({type(exc).__name__})", fail_closed)

    ws_resolved = workspace_root.resolve()
    ws_str = str(ws_resolved)
    ws_common = _git_common_dir(ws_resolved)
    host = socket.gethostname()
    now = datetime.now(timezone.utc)
    raw_ttl = os.environ.get("AURIC_PORTER_TTL", "3600") or "3600"
    try:
        ttl_s = float(raw_ttl)
    except ValueError:
        if fail_closed:
            return _porter_unavailable(db_path, "invalid AURIC_PORTER_TTL", fail_closed)
        ttl_s = 3600.0
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        try:
            directives = conn.execute(
                "SELECT project, text, paths FROM directives WHERE kind='protect' AND retired IS NULL"
            ).fetchall()
        except sqlite3.Error:
            if fail_closed:
                raise
            directives = []
        for directive in directives:
            proj = directive["project"]
            if proj != "*" and not _same_project(ws_str, ws_common, proj):
                continue
            try:
                patterns = json.loads(directive["paths"] or "[]")
                if not isinstance(patterns, list):
                    raise ValueError("directive paths must be a JSON list")
            except (TypeError, ValueError):
                if fail_closed:
                    raise
                continue
            for pat in patterns:
                if _paths_overlap(str(pat), rel_path):
                    return f"blocked by Porter protect directive ({pat!r}): {directive['text']}"

        rows = conn.execute(
            "SELECT c.session, c.project, c.path, c.intent, s.host, s.pid, s.last_seen, s.ended "
            "FROM claims c JOIN sessions s ON s.id = c.session WHERE s.ended IS NULL"
        ).fetchall()
        for row in rows:
            if caller_session and row["session"] == caller_session:
                continue
            if not _session_alive(row, now, host, ttl_s=ttl_s):
                continue
            if not _same_project(ws_str, ws_common, row["project"]):
                continue
            if _paths_overlap(row["path"], rel_path):
                # Never print the holder's session id: it is the bypass token for caller_session.
                return (
                    f"Porter claim conflict: another live session holds {row['path']!r} "
                    f"(intent: {row['intent']}). Coordinate via porter_message, or edit a different file."
                )
    except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
        return _porter_unavailable(db_path, f"database query failed ({type(exc).__name__})", fail_closed)
    finally:
        if conn is not None:
            conn.close()
    return None


def _same_project(ws_str: str, ws_common: Path | None, porter_project: str) -> bool:
    if not porter_project or porter_project == "*":
        return False
    try:
        proj_path = Path(porter_project).resolve()
    except OSError:
        return porter_project == ws_str
    if str(proj_path) == ws_str:
        return True
    if ws_common is not None:
        proj_common = _git_common_dir(proj_path)
        if proj_common is not None and proj_common == ws_common:
            return True
    return False


# ------------------------------------------------------------------ Command execution policy

def _unwrap_safe_env(argv: list[str]) -> tuple[dict[str, str], list[str]]:
    """Peel leading `KEY=VALUE` env overrides when safe (e.g., `PYTHONPATH=src pytest -q`)."""
    extra_env: dict[str, str] = {}
    idx = 0
    while idx < len(argv) and _ENV_ASSIGN_RE.match(argv[idx]):
        k, _, v = argv[idx].partition("=")
        if k not in _SAFE_ENV_KEYS:
            raise PermissionError(f"command refused: environment override {k!r} is not in safe env allowlist")
        extra_env[k] = v
        idx += 1
    return extra_env, argv[idx:]


_DOTENV = re.compile(r"^\.env(\.(?!example$|sample$|template$|dist$)[\w.-]+)?$")


def _token_looks_secret(token: str, workspace_root: Path) -> str | None:
    """Catch obvious attempts to read credential/wallet/env files via inspection commands."""
    t = token.strip()
    if not t or t.startswith("-"):
        return None
    low = t.lower()
    if any(bad in low for bad in ("/.ssh", ".ssh/", "id_rsa", "id_ed25519", "main wallet", ".gnupg", ".aws/credentials")):
        return f"argument references protected secret path {t!r}"
    if _DOTENV.match(Path(low).name):   # Atlas's name rules don't flag .env; an inspection command must not read it
        return f"argument {t!r} is a dotenv file"
    # Check filename/path heuristics from Atlas secret detector.
    why = secret_reason(t, "")
    if why:
        return f"argument {t!r} looks like a secret file ({why})"
    try:
        p = Path(t).expanduser()
        if p.is_absolute():
            rp = p.resolve()
            home = Path.home().resolve()
            for rel in _HOME_FORBIDDEN_REL:
                if _is_same_or_child(rp, (home / rel).resolve()):
                    return f"argument {t!r} points inside protected directory {rel}"
    except OSError:
        pass
    return None


def _is_python_bin(bin_name: str, raw_cmd: str) -> bool:
    if bin_name in ("python", "python3") or re.fullmatch(r"python3\.\d+", bin_name):
        return True
    # Allow venv python inside ~/.kgirl/venv or workspace .venv/venv
    if raw_cmd.endswith(("/python", "/python3")):
        return True
    return False


class CommandPolicy:
    """Decides command execution and Porter shared-write behavior for a workspace.

    fail_closed=True (or KGIRL_PORTER_FAIL_CLOSED=1 when the flag is omitted)
    denies a shared write whenever Porter state cannot be verified. The default
    remains advisory when the environment flag is unset, preserving existing
    live-session behavior until the P2 cutover.
    """

    def __init__(
        self,
        *,
        allow_safe_exec: bool | None = None,
        extra_allowed: list[list[str]] | None = None,
        fail_closed: bool | None = None,
    ):
        self._allow_safe_exec = allow_safe_exec
        self.extra_allowed = [list(c) for c in (extra_allowed or [])]
        self._fail_closed = fail_closed

    @property
    def fail_closed(self) -> bool:
        if self._fail_closed is None:
            return porter_fail_closed_enabled()
        return bool(self._fail_closed) or porter_fail_closed_enabled()

    def check_porter_write(
        self,
        workspace_root: Path,
        rel_path: str,
        caller_session: str | None = None,
    ) -> str | None:
        """Apply this policy's fail-closed setting to a Porter write check."""
        return check_porter_write(
            workspace_root,
            rel_path,
            caller_session=caller_session,
            fail_closed=self.fail_closed,
        )

    @property
    def safe_exec(self) -> bool:
        return safe_exec_enabled() if self._allow_safe_exec is None else self._allow_safe_exec

    def allowlisted(self) -> list[list[str]]:
        return [*self.extra_allowed, *allowlisted_commands()]

    def parse_and_check(self, command: str, workspace_root: Path) -> tuple[list[str], dict[str, str]]:
        """Validate `command` for `workspace_root`; returns `(argv, extra_env)` or raises `PermissionError`."""
        exact = (command or "").strip()
        if not exact:
            raise ValueError("command is empty")
        if _SHELL_INJECTION_RE.search(exact) or has_shell_operator(exact):
            raise PermissionError(
                "command refused: shell operators (|, &, ;, <, >, backticks, $(...)) are not allowed. "
                "Run a single direct command instead."
            )
        try:
            raw_argv = shlex.split(exact)
        except ValueError as exc:
            raise ValueError(f"cannot parse command: {exc}") from exc
        if not raw_argv:
            raise ValueError("command is empty")

        # An explicit allowlist entry cannot waive the owner's hard restrictions.
        why = check_action_floors(raw_argv, exact, root=workspace_root)
        if why:
            raise PermissionError(f"command refused: {why}")
        allowed = self.allowlisted()
        if raw_argv in allowed:
            return raw_argv, {}

        extra_env, argv = _unwrap_safe_env(raw_argv)
        if not argv:
            raise ValueError("command is missing a program after environment variables")
        if argv in allowed:
            return argv, extra_env

        if not self.safe_exec:
            choices = ", ".join(json.dumps(shlex.join(c)) for c in allowed) or "none configured"
            raise PermissionError(
                f"command `{shlex.join(argv)}` is not in KGIRL_VERIFY_ALLOWLIST (allowed: {choices}) "
                f"and safe-exec is off (set KGIRL_AGENT_SAFE_EXEC=1 to allow safe dev/test commands)."
            )

        # 2. Check secret-path references in arguments.
        for tok in argv[1:]:
            why = _token_looks_secret(tok, workspace_root)
            if why:
                raise PermissionError(f"command refused: {why}")

        # 3. Evaluate safe-exec rules.
        self._check_safe_argv(argv, workspace_root)
        return argv, extra_env

    def _check_safe_argv(self, argv: list[str], workspace_root: Path) -> None:
        raw_bin = argv[0]
        bin_name = Path(raw_bin).name
        args = argv[1:]

        if bin_name in _HARD_DENY_BINS:
            raise PermissionError(
                f"command `{bin_name}` is blocked by kgirl's safety policy (destructive, privileged, "
                f"network, or shell wrapper). Ask the user to run it directly."
            )

        # Python / pytest / scripts
        if _is_python_bin(bin_name, raw_bin):
            self._check_python(args, workspace_root)
            return

        # Git (strictly read-only subcommands)
        if bin_name == "git":
            self._check_git(args)
            return

        # JS/TS package runners
        if bin_name in ("npm", "pnpm", "yarn", "bun"):
            self._check_js_runner(bin_name, args)
            return

        if bin_name == "npx":
            if not args or args[0] not in _SAFE_NPX_TOOLS:
                raise PermissionError(
                    f"`npx` is limited to safe local tools ({', '.join(sorted(_SAFE_NPX_TOOLS))}); "
                    f"got {args[0] if args else '(none)'!r}"
                )
            return

        if bin_name == "node":
            self._check_node(args, workspace_root)
            return

        if bin_name == "cargo":
            if not args or args[0] not in _SAFE_CARGO_SUBS:
                raise PermissionError(f"`cargo` only allows: {', '.join(sorted(_SAFE_CARGO_SUBS))}")
            return

        if bin_name == "go":
            if not args or args[0] not in _SAFE_GO_SUBS:
                raise PermissionError(f"`go` only allows: {', '.join(sorted(_SAFE_GO_SUBS))}")
            return

        if bin_name == "make":
            targets = [a for a in args if not a.startswith("-") and "=" not in a]
            if not targets or any(t not in _SAFE_MAKE_TARGETS for t in targets):
                raise PermissionError(
                    f"`make` only allows safe dev targets ({', '.join(sorted(_SAFE_MAKE_TARGETS))})"
                )
            return

        if bin_name == "find":
            bad = _FIND_DANGEROUS_FLAGS.intersection(args)
            if bad:
                raise PermissionError(f"`find` refused flag(s): {', '.join(sorted(bad))}")
            return

        if bin_name == "ollama":
            if not args or args[0] not in ("ps", "list", "show", "--version"):
                raise PermissionError("`ollama` under safe-exec is read-only (`ps`, `list`, `show`)")
            return

        if bin_name == "julia":
            self._check_julia(args, workspace_root)
            return

        if bin_name == "kgirl":
            if not args or args[0] in ("index", "chunks"):
                raise PermissionError("`kgirl index` and `kgirl chunks` require explicit user approval")
            return

        if bin_name in _SAFE_STANDALONE_BINS:
            return

        raise PermissionError(
            f"command `{bin_name}` is not in kgirl's safe-exec dev allowlist. "
            f"Add it to KGIRL_VERIFY_ALLOWLIST if the user wants to permit it."
        )

    def _check_python(self, args: list[str], workspace_root: Path) -> None:
        if not args:
            raise PermissionError("bare `python` (interactive REPL) is refused")
        # Skip harmless interpreter flags like -u, -B, -W ...
        i = 0
        while i < len(args) and args[i].startswith("-") and args[i] not in ("-m", "-c"):
            if args[i] in ("-W", "-X") and i + 1 < len(args):
                i += 2
            else:
                i += 1
        if i >= len(args):
            raise PermissionError("python command has no module or script")
        tok = args[i]
        if tok == "-c":
            raise PermissionError(
                "`python -c` inline execution is refused under safe-exec; run a workspace test/script "
                "or add the exact command to KGIRL_VERIFY_ALLOWLIST"
            )
        if tok == "-m":
            if i + 1 >= len(args):
                raise PermissionError("`python -m` requires a module name")
            mod = args[i + 1]
            rest = args[i + 2:]
            if mod == "pip":
                if not rest or rest[0] not in _SAFE_PIP_SUBS:
                    raise PermissionError("`python -m pip` is read-only under safe-exec (`list`, `show`, `check`)")
                return
            if mod in _SAFE_PY_MODULES or mod.startswith("kgirl."):
                if mod == "kgirl.harness" and rest and rest[0] in ("index", "chunks"):
                    raise PermissionError("`kgirl index` and `kgirl chunks` require explicit user approval")
                return
            raise PermissionError(
                f"`python -m {mod}` is not in the safe module list; allowed modules include "
                f"{', '.join(sorted(_SAFE_PY_MODULES))}"
            )
        # Running a workspace Python script: must resolve inside workspace_root and end in .py
        script = (workspace_root / tok).resolve() if not Path(tok).is_absolute() else Path(tok).resolve()
        if not _is_same_or_child(script, workspace_root.resolve()):
            raise PermissionError(f"python script {tok!r} must live inside the workspace {workspace_root}")
        if script.suffix != ".py":
            raise PermissionError(f"refusing non-.py script {tok!r}")

    def _check_git(self, args: list[str]) -> None:
        # Skip leading read-only git global flags like -C <dir>, --no-pager
        i = 0
        while i < len(args) and args[i].startswith("-"):
            if args[i] in ("-C", "-c", "--git-dir", "--work-tree") and i + 1 < len(args):
                i += 2
            else:
                i += 1
        if i >= len(args):
            raise PermissionError("git command is missing a subcommand")
        sub = args[i]
        rest = args[i + 1:]
        if sub in _SAFE_GIT_SUBS:
            return
        if sub == "branch":
            if _GIT_BRANCH_WRITE_FLAGS.intersection(rest) or any(not a.startswith("-") for a in rest):
                raise PermissionError("`git branch` is read-only under safe-exec (listing only)")
            return
        if sub == "tag":
            if _GIT_TAG_WRITE_FLAGS.intersection(rest):
                raise PermissionError("`git tag` is read-only under safe-exec (listing only)")
            return
        if sub == "worktree":
            if rest and rest[0] == "list":
                return
            raise PermissionError("`git worktree` only permits `list` under safe-exec")
        raise PermissionError(
            f"`git {sub}` is blocked under safe-exec (mutating git commands require explicit user approval)"
        )

    def _check_js_runner(self, runner: str, args: list[str]) -> None:
        if not args:
            raise PermissionError(f"`{runner}` requires a subcommand")
        sub = args[0]
        if sub in _SAFE_JS_RUNNER_SUBS:
            return
        if sub == "run" and len(args) >= 2 and args[1] not in _BLOCKED_NPM_RUN_TARGETS:
            return
        raise PermissionError(
            f"`{runner} {sub}` is not allowed under safe-exec (allowed: test, run <script>, lint, typecheck, build)"
        )

    def _check_node(self, args: list[str], workspace_root: Path) -> None:
        if not args or any(a in ("-e", "--eval", "-p", "--print") for a in args):
            raise PermissionError("`node -e/--eval` is refused under safe-exec; run a workspace script file")
        scripts = [a for a in args if not a.startswith("-")]
        if not scripts:
            raise PermissionError("`node` requires a script file inside the workspace")
        script = (workspace_root / scripts[0]).resolve() if not Path(scripts[0]).is_absolute() else Path(scripts[0]).resolve()
        if not _is_same_or_child(script, workspace_root.resolve()):
            raise PermissionError(f"node script {scripts[0]!r} must live inside the workspace {workspace_root}")

    def _check_julia(self, args: list[str], workspace_root: Path) -> None:
        if any(a in ("-e", "--eval") for a in args):
            raise PermissionError("`julia -e` is refused under safe-exec; run a workspace .jl script")
        scripts = [a for a in args if not a.startswith("-")]
        if not scripts:
            raise PermissionError("`julia` requires a .jl script inside the workspace")
        script = (workspace_root / scripts[0]).resolve() if not Path(scripts[0]).is_absolute() else Path(scripts[0]).resolve()
        if not _is_same_or_child(script, workspace_root.resolve()) or script.suffix != ".jl":
            raise PermissionError(f"julia script {scripts[0]!r} must be a .jl file inside {workspace_root}")
