"""Desktop action policy router (C2 only — NO mic ownership, NO voice state machine).

Mic ownership, Unix socket IPC, and the `OFF -> ARMED -> LISTENING -> TRANSCRIBING -> GATE`
state machine belong in C3. This module is purely the tiered decision router, allowlist,
real Tier C delay-launch countdown timer, and approval-echo vs log-redaction split.

Ordering invariant (enforced everywhere):
    floors -> full_exec -> tier gate

Allowlist (owner-reviewed 2027-01-01):
- Tier C (approved apps + approved folders ONLY):
    apps: firefox, code, telegram, slack, spotify
    folders: ~/Documents, ~/Desktop, ~/Downloads
- Tier B (echo + click/spoken-yes gate):
    terminal (runtime-resolved via $TERMINAL -> xdg-terminal-exec -> installed default; stays Tier B)
    socials (open-only): twitter, x, discord, twitch, youtube, reddit
    mastodon (UNSET; no mastodon.social / *.mastodon.social entries anywhere)
    any non-allowlisted app/folder/URL or non-secret fs_read
- Tier A (non-voice approval ONLY):
    host_run, shell, fs_write, fs_edit, git_op
    spoken "yes" -> rejected, logs `tierA_voice_yes_rejected`, returns `next_mic_state="OFF"`
- Refused before confirmation:
    hard floors (`check_action_floors`), secret tokens, `.env` / `.env.*`, protected paths,
    and all social posting/messaging verbs.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .floors import check_action_floors, check_protected_path, redact_for_log

DEFAULT_UNDO_MS = 1500
DEFAULT_POST_LAUNCH_MS = 1000
TERMINAL_CANDIDATES: tuple[str, ...] = (
    "alacritty",
    "konsole",
    "kitty",
    "wezterm",
    "gnome-terminal",
    "xfce4-terminal",
    "foot",
    "xterm",
)

# Tier C: explicitly approved apps + folders ONLY (NO terminal, NO mastodon, NO socials).
TIER_C_APPS: dict[str, str] = {
    "firefox": "firefox",
    "code": "code",
    "telegram": "telegram-desktop",
    "slack": "slack",
    "spotify": "spotify",
}
TIER_C_FOLDERS: dict[str, str] = {
    "documents": str(Path.home() / "Documents"),
    "desktop": str(Path.home() / "Desktop"),
    "downloads": str(Path.home() / "Downloads"),
}

# Tier B open-only socials (moved out of Tier C pending separate approval).
TIER_B_SOCIALS: dict[str, str] = {
    "twitter": "https://x.com",
    "x": "https://x.com",
    "discord": "https://discord.com/app",
    "twitch": "https://www.twitch.tv",
    "youtube": "https://www.youtube.com",
    "reddit": "https://www.reddit.com",
}

_POSTING_VERBS: tuple[str, ...] = (
    "post to",
    "post on",
    "tweet ",
    "send a dm",
    "send dm",
    "send message",
    "message ",
    "reply to",
    "comment on",
    "publish to",
    "publish on",
    "toot ",
)


def resolve_terminal_emulator() -> dict[str, Any]:
    """Resolve terminal at runtime: $TERMINAL -> xdg-terminal-exec -> installed default."""
    env_term = (os.environ.get("TERMINAL") or "").strip() or None
    env_bin = shutil.which(env_term) if env_term else None
    xdg_term = shutil.which("xdg-terminal-exec")
    installed = [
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
    elif installed:
        resolved = installed[0]["path"]
        source = "installed_default"
    else:
        resolved = None
        source = "none"
    return {
        "env_terminal": env_term,
        "xdg_terminal_exec": xdg_term,
        "installed_candidates": installed,
        "resolved": resolved,
        "source": source,
    }


@dataclass
class PolicyDecision:
    tier: str  # "refused" | "C" | "B" | "A"
    action_kind: str
    heard_text: str
    resolved_target: str
    command_or_diff: str
    allowed: bool
    reason: str
    undo_ms: int = 0
    post_launch_ms: int = 0
    requires_non_voice_approval: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


def format_approval_echo(decision: PolicyDecision) -> dict[str, str]:
    """Pre-approval UI echo: exact heard sentence and exact command/diff structure.

    Split from `redact_for_log()`: secret-bearing Tier A commands are denied at the floor
    BEFORE ever reaching this function, never redacted-and-proceeded.
    """
    return {
        "heard_text": decision.heard_text,
        "resolved_target": decision.resolved_target,
        "command_or_diff": decision.command_or_diff,
        "tier": decision.tier,
    }


def classify_desktop_action(
    heard_text: str,
    *,
    action_kind: str | None = None,
    target: str | None = None,
    raw_command: str = "",
    full_exec: bool = False,
    undo_ms: int = DEFAULT_UNDO_MS,
    post_launch_ms: int = DEFAULT_POST_LAUNCH_MS,
) -> PolicyDecision:
    """Classify an action with strict ordering: floors -> full_exec -> tier gate."""
    heard = (heard_text or "").strip()
    low = heard.lower()
    act = (action_kind or "").strip().lower()
    tgt = (target or "").strip()

    # 0. Social posting/messaging is explicitly out of scope (open-only).
    if act in (
        "post",
        "tweet",
        "message",
        "send_message",
        "dm",
        "reply",
        "comment",
        "publish",
        "toot",
    ) or any(v in low + " " for v in _POSTING_VERBS):
        return PolicyDecision(
            tier="refused",
            action_kind=act or "social_post",
            heard_text=heard,
            resolved_target=tgt or heard,
            command_or_diff=raw_command or tgt or heard,
            allowed=False,
            reason="social posting and messaging are out of scope (open-only)",
        )

    # Infer action kind & command if omitted.
    inferred_cmd = raw_command
    if (
        not act
        and not inferred_cmd
        and any(low.startswith(p) for p in ("run ", "sudo ", "rm "))
    ):
        inferred_cmd = re.sub(r"^run\s+", "", heard, flags=re.IGNORECASE)
        act = "host_run"
        tgt = tgt or inferred_cmd
    elif not act and low.startswith(("read ", "open file ", "cat ")):
        act = "fs_read"
        tgt = (
            tgt
            or re.sub(
                r"^(?:read|open file|cat)\s+", "", heard, flags=re.IGNORECASE
            ).strip()
        )
    elif not act and low.startswith(("write ", "edit ")):
        act = "fs_edit"
        tgt = (
            tgt or re.sub(r"^(?:write|edit)\s+", "", heard, flags=re.IGNORECASE).strip()
        )
    elif not act and low.startswith("git "):
        act = "git_op"
        inferred_cmd = heard
        tgt = tgt or heard

    # 1. HARD FLOORS FIRST (always BEFORE `full_exec` and BEFORE any tier gate!).
    if inferred_cmd or act in ("host_run", "shell", "git_op"):
        cmd_text = inferred_cmd or tgt or heard
        try:
            argv = shlex.split(cmd_text)
        except ValueError:
            argv = cmd_text.split()
        floor_why = check_action_floors(argv, cmd_text)
        if floor_why:
            return PolicyDecision(
                tier="refused",
                action_kind=act or "host_run",
                heard_text=heard,
                resolved_target=tgt or cmd_text,
                command_or_diff=redact_for_log(cmd_text),
                allowed=False,
                reason=floor_why,
            )
    else:
        for candidate in (tgt, heard):
            prot = check_protected_path(candidate)
            if prot:
                return PolicyDecision(
                    tier="refused",
                    action_kind=act or "blocked",
                    heard_text=heard,
                    resolved_target=tgt or candidate,
                    command_or_diff=redact_for_log(tgt or candidate),
                    allowed=False,
                    reason=f"path is protected ({prot})",
                )

    # 2. Tier A (non-voice approval ONLY; `full_exec` recorded as metadata, never bypasses Tier A voice ban).
    if act in ("host_run", "shell", "fs_write", "fs_edit", "git_op"):
        cmd_exact = inferred_cmd or tgt or heard
        return PolicyDecision(
            tier="A",
            action_kind=act,
            heard_text=heard,
            resolved_target=tgt or cmd_exact,
            command_or_diff=cmd_exact,
            allowed=True,
            reason="Tier A requires non-voice approval; spoken 'yes' is rejected and logged",
            requires_non_voice_approval=True,
            meta={"full_exec": bool(full_exec)},
        )

    # Extract open target name.
    name = tgt
    if not name:
        m = re.match(r"^(?:open|launch|start|show)\s+(.+)$", low)
        name = m.group(1).strip() if m else low
    name_low = name.strip().lower().rstrip(".!?")

    # 3. Tier B: file reads, runtime-resolved terminal, mastodon (unset), and all socials.
    if act == "fs_read":
        return PolicyDecision(
            tier="B",
            action_kind="fs_read",
            heard_text=heard,
            resolved_target=tgt or name,
            command_or_diff=tgt or name,
            allowed=True,
            reason="Tier B file read: echo heard sentence and target; click or spoken 'yes'",
        )

    if name_low == "terminal":
        term = resolve_terminal_emulator()
        return PolicyDecision(
            tier="B",
            action_kind="open_app",
            heard_text=heard,
            resolved_target=term["resolved"] or "terminal (unresolved)",
            command_or_diff=term["resolved"] or "terminal",
            allowed=True,
            reason="terminal stays Tier B until owner approves the resolved binary",
            meta={"resolved_terminal": term},
        )

    if "mastodon" in name_low:
        return PolicyDecision(
            tier="B",
            action_kind="open_url",
            heard_text=heard,
            resolved_target=tgt or "mastodon (instance URL unset)",
            command_or_diff=tgt or name,
            allowed=True,
            reason="Mastodon is outside Tier C (no instance URL configured); Tier B echo + click/yes",
        )

    if name_low in TIER_B_SOCIALS:
        url = TIER_B_SOCIALS[name_low]
        return PolicyDecision(
            tier="B",
            action_kind="open_url",
            heard_text=heard,
            resolved_target=url,
            command_or_diff=url,
            allowed=True,
            reason="socials moved to Tier B (echo + click/yes)",
        )

    # 4. Tier C: approved apps + folders ONLY (delay-launch with Cancel).
    if act in ("", "open_app") and name_low in TIER_C_APPS:
        app_bin = TIER_C_APPS[name_low]
        return PolicyDecision(
            tier="C",
            action_kind="open_app",
            heard_text=heard,
            resolved_target=app_bin,
            command_or_diff=app_bin,
            allowed=True,
            reason="Tier C allowlisted app: delay-launch countdown with Cancel",
            undo_ms=int(undo_ms),
            post_launch_ms=int(post_launch_ms),
        )

    folder_key = name_low.removeprefix("~/").removeprefix("my ")
    if act in ("", "folder.open", "open_folder") and folder_key in TIER_C_FOLDERS:
        folder_path = TIER_C_FOLDERS[folder_key]
        return PolicyDecision(
            tier="C",
            action_kind="folder.open",
            heard_text=heard,
            resolved_target=folder_path,
            command_or_diff=folder_path,
            allowed=True,
            reason="Tier C allowlisted folder: delay-launch countdown with Cancel",
            undo_ms=int(undo_ms),
            post_launch_ms=int(post_launch_ms),
        )

    return PolicyDecision(
        tier="B",
        action_kind=act
        or ("open_url" if name_low.startswith(("http://", "https://")) else "open_app"),
        heard_text=heard,
        resolved_target=tgt or name,
        command_or_diff=tgt or name,
        allowed=True,
        reason="Tier B non-allowlisted target: echo heard sentence and target; click or spoken 'yes'",
    )


class DesktopPolicyRouter:
    """Enforces Tier C real delay-launch, Tier B confirm, Tier A voice-yes rejection, and log redaction.

    Contains NO mic ownership and NO mic state machine (both live in C3).
    """

    def __init__(
        self,
        *,
        undo_ms: int = DEFAULT_UNDO_MS,
        post_launch_ms: int = DEFAULT_POST_LAUNCH_MS,
        launcher: Callable[[PolicyDecision], Any] | None = None,
        audit_cb: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.undo_ms = max(0, int(undo_ms))
        self.post_launch_ms = max(0, int(post_launch_ms))
        self.launcher = launcher or (
            lambda d: {"launched": True, "target": d.resolved_target}
        )
        self.audit_cb = audit_cb
        self.audit_log: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._pending: dict[str, Any] | None = None
        self._timer: threading.Timer | None = None

    def _log(
        self, event: str, decision: PolicyDecision, extra: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        # Log/persistence path ALWAYS redacts secret-like tokens; approval echo does not.
        entry = {
            "event": event,
            "ts": time.time(),
            "tier": decision.tier,
            "action_kind": decision.action_kind,
            "heard_text": redact_for_log(decision.heard_text),
            "resolved_target": redact_for_log(decision.resolved_target),
            **(extra or {}),
        }
        with self._lock:
            self.audit_log.append(entry)
        if self.audit_cb is not None:
            self.audit_cb(entry)
        return entry

    def evaluate(
        self,
        heard_text: str,
        *,
        action_kind: str | None = None,
        target: str | None = None,
        raw_command: str = "",
        full_exec: bool = False,
    ) -> PolicyDecision:
        return classify_desktop_action(
            heard_text,
            action_kind=action_kind,
            target=target,
            raw_command=raw_command,
            full_exec=full_exec,
            undo_ms=self.undo_ms,
            post_launch_ms=self.post_launch_ms,
        )

    def schedule_tier_c(
        self,
        decision: PolicyDecision,
        *,
        on_done: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Do NOT launch yet; start real cancellable countdown toast and launch on timeout only."""
        if decision.tier != "C" or not decision.allowed:
            raise ValueError("schedule_tier_c accepts allowed Tier C decisions only")
        if decision.action_kind not in ("open_app", "open_url", "folder.open"):
            raise ValueError(
                "Tier C delay-launch applies to open_app, open_url, folder.open only"
            )
        with self._lock:
            self._cancel_locked(via="superseded")
            state = {"cancelled": False}
            self._pending = {"decision": decision, "state": state}

            def _launch_on_timeout() -> None:
                with self._lock:
                    cur = self._pending
                    if cur is None or cur["state"]["cancelled"]:
                        return
                    self._pending = None
                    self._timer = None
                res = self.launcher(decision)
                ev = self._log("tierC_launched", decision, {"result": res})
                if on_done is not None:
                    on_done("tierC_launched", ev)

            timer = threading.Timer(decision.undo_ms / 1000.0, _launch_on_timeout)
            timer.daemon = True
            self._timer = timer
            timer.start()
        return {
            "status": "countdown",
            "heard_text": decision.heard_text,
            "resolved_target": decision.resolved_target,
            "undo_ms": decision.undo_ms,
            "post_launch_ms": decision.post_launch_ms,
            "cancel_allowed": True,
        }

    def _cancel_locked(self, *, via: str) -> dict[str, Any] | None:
        cur = self._pending
        timer = self._timer
        if cur is None:
            return None
        cur["state"]["cancelled"] = True
        if timer is not None:
            timer.cancel()
        self._pending = None
        self._timer = None
        dec: PolicyDecision = cur["decision"]
        entry = {
            "event": "tierC_cancelled",
            "ts": time.time(),
            "tier": dec.tier,
            "action_kind": dec.action_kind,
            "heard_text": redact_for_log(dec.heard_text),
            "resolved_target": redact_for_log(dec.resolved_target),
            "via": via,
        }
        self.audit_log.append(entry)
        return entry

    def cancel_tier_c(self, *, via: str = "click") -> dict[str, Any] | None:
        with self._lock:
            entry = self._cancel_locked(via=via)
        if entry is not None and self.audit_cb is not None:
            self.audit_cb(entry)
        return entry

    def has_pending_tier_c(self) -> bool:
        with self._lock:
            return self._pending is not None

    def handle_reply(
        self,
        decision: PolicyDecision,
        reply: str,
        *,
        channel: str,  # "click" | "typed" | "esc" | "voice"
    ) -> dict[str, Any]:
        word = (reply or "").strip().lower()
        if decision.tier == "refused":
            ev = self._log("floor_refused", decision, {"channel": channel})
            return {"accepted": False, "next_mic_state": "OFF", "event": ev}

        if decision.tier == "C":
            if channel == "esc" or word in ("cancel", "abort", "stop", "no"):
                ev = self.cancel_tier_c(via=channel)
                return {
                    "accepted": False,
                    "skipped_delay": False,
                    "next_mic_state": "OFF",
                    "event": ev,
                }
            if channel == "voice" and word in ("yes", "yeah", "yep", "ok"):
                ev = self._log(
                    "tierC_spoken_yes_no_skip", decision, {"channel": channel}
                )
                return {
                    "accepted": False,
                    "skipped_delay": False,
                    "next_mic_state": "ARMED",
                    "event": ev,
                }
            return {
                "accepted": False,
                "skipped_delay": False,
                "next_mic_state": "ARMED",
            }

        if decision.tier == "B":
            if word in ("yes", "approve", "allow", "ok"):
                res = self.launcher(decision)
                ev = self._log(
                    "tierB_approved", decision, {"channel": channel, "result": res}
                )
                return {
                    "accepted": True,
                    "next_mic_state": "ARMED",
                    "result": res,
                    "event": ev,
                }
            ev = self._log("tierB_denied", decision, {"channel": channel})
            return {"accepted": False, "next_mic_state": "OFF", "event": ev}

        # Tier A: non-voice approval ONLY.
        if channel == "voice":
            ev = self._log(
                "tierA_voice_yes_rejected",
                decision,
                {"channel": "voice", "reply": word},
            )
            return {
                "accepted": False,
                "next_mic_state": "OFF",
                "reason": "Tier A rejects voice approval; logged tierA_voice_yes_rejected and signaled mic OFF",
                "event": ev,
            }
        if word in ("yes", "approve", "allow"):
            res = self.launcher(decision)
            ev = self._log(
                "tierA_approved", decision, {"channel": channel, "result": res}
            )
            return {
                "accepted": True,
                "next_mic_state": "OFF",
                "result": res,
                "event": ev,
            }
        ev = self._log("tierA_denied", decision, {"channel": channel})
        return {"accepted": False, "next_mic_state": "OFF", "event": ev}
