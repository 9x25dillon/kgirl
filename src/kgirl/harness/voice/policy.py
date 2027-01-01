"""Thin voice policy adapter delegating to `kgirl.harness.mind.desktop_policy`.

Single source of truth (owner-approved 2027-01-01):
- Tier C (approved apps + approved folders ONLY; delay-launch countdown with Cancel):
    apps: firefox, code, telegram, slack, spotify
    folders: ~/Documents, ~/Desktop, ~/Downloads
- Tier B (echo + click/spoken-yes gate):
    terminal (runtime-resolved via $TERMINAL -> xdg-terminal-exec -> installed default)
    socials (open-only): twitter, x, discord, twitch, youtube, reddit
    mastodon (UNSET; no invented domain)
    any non-allowlisted app/folder/URL or non-secret fs_read
- Tier A (non-voice approval ONLY):
    host_run, shell, fs_write, fs_edit, git_op
    spoken "yes" -> rejected, logs `tierA_voice_yes_rejected`, returns `next_state="OFF"` / `next_mic_state="OFF"`
- Hard floors (`floors.check_action_floors`, secrets, `.env*`, protected paths) and
  social posting/messaging verbs are refused before confirmation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..console.core import compute_action_digest
from ..mind.desktop_policy import (
    DEFAULT_POST_LAUNCH_MS,
    DEFAULT_UNDO_MS,
    TIER_B_SOCIALS,
    TIER_C_APPS,
    TIER_C_FOLDERS,
    DesktopPolicyRouter,
    PolicyDecision,
    classify_desktop_action,
)
from ..mind.desktop_policy import format_approval_echo as _format_policy_echo

# Compatibility views derived directly from desktop_policy (never duplicated).
ALLOWLIST: dict[str, dict[str, str]] = {
    "apps": dict(TIER_C_APPS),
    "socials": {},
    "folders": dict(TIER_C_FOLDERS),
}
UNCONFIRMED_APPS: tuple[str, ...] = ("terminal",)
UNSET_SOCIALS: dict[str, str | None] = {"mastodon": None}


@dataclass
class VoiceDecision:
    tier: str  # "refused" | "C" | "B" | "A"
    action_kind: str
    heard_text: str
    resolved_target: str
    allowed: bool
    reason: str
    transcript_preview: bool = True
    undo_ms: int = 0
    post_launch_ms: int = 0
    requires_non_voice_approval: bool = False
    focus_existing_window: bool = False
    open_in_new_tab: bool = False
    action_digest_sha256: str = ""
    command_or_diff: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_policy_decision(
        cls,
        pd: PolicyDecision,
        *,
        workspace: str = "",
        commit_sha: str = "unknown",
    ) -> VoiceDecision:
        meta = dict(pd.meta)
        ws = workspace or str(meta.get("workspace", ""))
        sha = (
            commit_sha
            if commit_sha != "unknown"
            else str(meta.get("commit_sha", "unknown"))
        )
        digest = ""
        if pd.tier == "A":
            payload = pd.command_or_diff or pd.resolved_target or pd.heard_text
            digest = compute_action_digest(
                pd.action_kind,
                pd.resolved_target or payload,
                payload,
                ws,
                sha,
            )
            if ws:
                meta["workspace"] = ws
            if sha != "unknown":
                meta["commit_sha"] = sha
        return cls(
            tier=pd.tier,
            action_kind=pd.action_kind,
            heard_text=pd.heard_text,
            resolved_target=pd.resolved_target,
            allowed=pd.allowed,
            reason=pd.reason,
            transcript_preview=True,
            undo_ms=pd.undo_ms,
            post_launch_ms=pd.post_launch_ms,
            requires_non_voice_approval=pd.requires_non_voice_approval,
            focus_existing_window=(pd.tier == "C" and pd.action_kind == "open_app"),
            open_in_new_tab=(
                pd.action_kind == "open_url"
                and pd.resolved_target in TIER_B_SOCIALS.values()
            ),
            action_digest_sha256=digest,
            command_or_diff=pd.command_or_diff,
            meta=meta,
        )

    def to_policy_decision(self) -> PolicyDecision:
        return PolicyDecision(
            tier=self.tier,
            action_kind=self.action_kind,
            heard_text=self.heard_text,
            resolved_target=self.resolved_target,
            command_or_diff=self.command_or_diff or self.resolved_target,
            allowed=self.allowed,
            reason=self.reason,
            undo_ms=self.undo_ms,
            post_launch_ms=self.post_launch_ms,
            requires_non_voice_approval=self.requires_non_voice_approval,
            meta=dict(self.meta),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "action_kind": self.action_kind,
            "heard_text": self.heard_text,
            "resolved_target": self.resolved_target,
            "allowed": self.allowed,
            "reason": self.reason,
            "transcript_preview": True,
            "undo_ms": self.undo_ms,
            "post_launch_ms": self.post_launch_ms,
            "requires_non_voice_approval": self.requires_non_voice_approval,
            "focus_existing_window": self.focus_existing_window,
            "open_in_new_tab": self.open_in_new_tab,
            "action_digest_sha256": self.action_digest_sha256,
            "command_or_diff": self.command_or_diff,
            "meta": dict(self.meta),
        }


def format_approval_echo(decision: VoiceDecision) -> dict[str, str]:
    """Delegate pre-approval UI echo to `desktop_policy.format_approval_echo`."""
    return _format_policy_echo(decision.to_policy_decision())


def classify_voice_intent(
    heard_text: str,
    *,
    action_kind: str | None = None,
    target: str | None = None,
    raw_command: str = "",
    workspace: str = "",
    commit_sha: str = "unknown",
    undo_ms: int = DEFAULT_UNDO_MS,
    post_launch_ms: int = DEFAULT_POST_LAUNCH_MS,
) -> VoiceDecision:
    """Classify a voice utterance via `desktop_policy.classify_desktop_action`."""
    pd = classify_desktop_action(
        heard_text,
        action_kind=action_kind,
        target=target,
        raw_command=raw_command,
        undo_ms=undo_ms,
        post_launch_ms=post_launch_ms,
    )
    return VoiceDecision.from_policy_decision(
        pd,
        workspace=workspace,
        commit_sha=commit_sha,
    )


class VoicePolicy:
    """Compatibility facade delegating all enforcement and audit logging to `DesktopPolicyRouter`."""

    def __init__(
        self,
        *,
        undo_ms: int = DEFAULT_UNDO_MS,
        post_launch_ms: int = DEFAULT_POST_LAUNCH_MS,
        launcher: Callable[[VoiceDecision], dict[str, Any]] | None = None,
        audit_cb: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.launcher = launcher or (
            lambda d: {"launched": True, "target": d.resolved_target}
        )
        self.audit_cb = audit_cb
        self._router = DesktopPolicyRouter(
            undo_ms=undo_ms,
            post_launch_ms=post_launch_ms,
            launcher=lambda pd: self.launcher(VoiceDecision.from_policy_decision(pd)),
            audit_cb=audit_cb,
        )
        self.undo_ms = self._router.undo_ms
        self.post_launch_ms = self._router.post_launch_ms
        self.audit_log = self._router.audit_log

    def evaluate(
        self,
        heard_text: str,
        *,
        action_kind: str | None = None,
        target: str | None = None,
        raw_command: str = "",
        workspace: str = "",
        commit_sha: str = "unknown",
    ) -> VoiceDecision:
        return classify_voice_intent(
            heard_text,
            action_kind=action_kind,
            target=target,
            raw_command=raw_command,
            workspace=workspace,
            commit_sha=commit_sha,
            undo_ms=self.undo_ms,
            post_launch_ms=self.post_launch_ms,
        )

    def schedule_tier_c(
        self,
        decision: VoiceDecision,
        *,
        on_done: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Start the cancellable delay-launch countdown via `DesktopPolicyRouter`."""
        res = self._router.schedule_tier_c(
            decision.to_policy_decision(),
            on_done=on_done,
        )
        return {
            **res,
            "transcript_preview": True,
        }

    def cancel_tier_c(
        self, *, via: str = "click", reason: str = ""
    ) -> dict[str, Any] | None:
        """Cancel a pending Tier C countdown via `DesktopPolicyRouter`."""
        del reason  # kept for legacy signature compatibility
        return self._router.cancel_tier_c(via=via)

    def has_pending_tier_c(self) -> bool:
        return self._router.has_pending_tier_c()

    def handle_reply(
        self,
        decision: VoiceDecision,
        reply: str,
        *,
        channel: str,  # "voice" | "click" | "typed" | "esc"
    ) -> dict[str, Any]:
        """Delegate confirmation rules to `DesktopPolicyRouter` and expose `next_state`."""
        res = self._router.handle_reply(
            decision.to_policy_decision(),
            reply,
            channel=channel,
        )
        return {
            **res,
            "next_state": res.get("next_mic_state", "OFF"),
        }
