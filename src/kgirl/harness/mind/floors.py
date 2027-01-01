"""Shared hard safety floors for both `Workspace.run` and `DesktopController` (C1).

Strict ordering invariant everywhere:
    floors -> full_exec -> tier gate

`full_exec=True`, `--full-exec`, `/exec full`, and `KGIRL_USER_EXEC=1` never bypass these floors.
Also separates `redact_for_log()` (for logs, persistence, and notifications) from approval-gate echoes,
which must show the exact unredacted command/diff structure (after floor checks have already denied secrets).
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

from ...access_rules import command_denial, restricted_name
from ..atlas.secrets import secret_reason

PROTECTED_HOME_REL: tuple[str, ...] = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".config/gh",
    ".kgirl/repos",
)

ALWAYS_HARD_DENY_BINS: frozenset[str] = frozenset(
    {
        "sudo",
        "su",
        "doas",
        "pkexec",
        "mkfs",
        "fdisk",
        "parted",
        "dd",
        "shutdown",
        "reboot",
        "poweroff",
    }
)

_DOTENV_NAME = re.compile(r"^\.env(?:\..+)?$", re.IGNORECASE)
_SHELL_SPLIT_RE = re.compile(r"(?:&&|\|\||;|\||\n)")
_URL_USERINFO_RE = re.compile(
    r"(https?|postgres(?:ql)?|mysql|redis|amqp|ftp|ssh)://([^/@\s:]+:[^/@\s]+)@",
    re.IGNORECASE,
)
_LOG_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{24,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bASIA[0-9A-Z]{16}\b"),
)


def _is_same_or_child(path: Path, parent: Path) -> bool:
    return path == parent or path.is_relative_to(parent)


def check_protected_path(raw: str) -> str | None:
    """Return a plain-English refusal if `raw` references a secret file or protected directory."""
    cleaned = (raw or "").strip().strip("'\"")
    if not cleaned:
        return None
    sec = secret_reason(cleaned, "") or ("protected credential path" if restricted_name(cleaned) else None)
    if sec:
        return sec
    name = Path(cleaned).name
    if _DOTENV_NAME.match(name):
        return "dotenv file"
    try:
        resolved = Path(cleaned).expanduser().resolve()
        if restricted_name(str(resolved)):
            return "protected credential path"
        home = Path.home().resolve()
        for rel in PROTECTED_HOME_REL:
            if _is_same_or_child(resolved, (home / rel).resolve()):
                return f"protected directory ~/{rel}"
    except OSError:
        pass
    return None


def _check_segment_floors(seg_argv: list[str]) -> str | None:
    if not seg_argv:
        return None
    prog = Path(seg_argv[0]).name.lower()
    if prog in ALWAYS_HARD_DENY_BINS:
        return f"`{prog}` requires direct manual execution by the user in their own terminal"
    if prog == "rm":
        flags = "".join(
            a[1:] for a in seg_argv[1:] if a.startswith("-") and not a.startswith("--")
        )
        longs = {a for a in seg_argv[1:] if a.startswith("--")}
        if (
            "r" in flags
            or "R" in flags
            or "f" in flags
            or "--recursive" in longs
            or "--force" in longs
        ):
            return "`rm -r` / `rm -f` is blocked; ask the user before deleting files"
    if prog == "kill" and any(a in ("-9", "-KILL", "-SIGKILL") for a in seg_argv[1:]):
        return "`kill -9` is blocked by safety rules"
    for tok in seg_argv[1:]:
        if not tok.startswith("-"):
            prot = check_protected_path(tok)
            if prot:
                return f"path {tok!r} is protected ({prot})"
    return None


def check_action_floors(argv: list[str], raw_command: str, *, root: Path | None = None) -> str | None:
    """Enforce hard secret, protected-path, and dangerous-binary floors BEFORE `full_exec`."""
    if not argv:
        return "command is empty"
    raw = (raw_command or "").strip()
    sec_inline = secret_reason("command", raw)
    if sec_inline:
        return f"command contains {sec_inline}"
    # Check both the top-level argv and every shell-operator-separated segment so chains cannot bypass floors.
    err = command_denial(argv, root) or _check_segment_floors(argv)
    if err:
        return err
    for part in _SHELL_SPLIT_RE.split(raw):
        piece = part.strip()
        if not piece:
            continue
        try:
            seg_argv = shlex.split(piece)
        except ValueError:
            seg_argv = piece.split()
        err = command_denial(seg_argv, root) or _check_segment_floors(seg_argv)
        if err:
            return err
    return None


def redact_for_log(text: str) -> str:
    """Redact literal secret tokens and URL userinfo for logs, persistence, and notifications ONLY.

    Do NOT reuse this helper for pre-approval UI echoes (which show exact commands/diffs after
    floors have already rejected secret-bearing commands).
    """
    if not text:
        return text
    out = _URL_USERINFO_RE.sub(r"\1://<redacted>@", text)
    for pat in _LOG_TOKEN_PATTERNS:
        out = pat.sub("<redacted-token>", out)
    return out
