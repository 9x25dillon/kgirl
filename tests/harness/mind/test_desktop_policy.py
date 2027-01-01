"""Committed-ready regression tests for C1 shared floors and C2 desktop_policy.py (off a771cb5).

Covers every required gate:
- Workspace.run with full_exec=True blocks sudo, ~/.ssh/id_rsa, rm -rf, .env.local, and .env.
- Shared ordering invariant: floors -> full_exec -> tier gate (DesktopController + Workspace.run).
- Tier C real delay-launch: cancel (click/Esc/spoken 'cancel') -> no launch; timeout -> launch;
  spoken 'yes' during countdown -> still waits; logs tierC_cancelled / tierC_launched.
- Tier A: token-like command denied at floor BEFORE gate; non-secret command shows full exact
  command in approval echo (split from log redaction); typed/click allowed; spoken 'yes' rejected
  with `tierA_voice_yes_rejected` logged and `next_mic_state == "OFF"`.
- Revised allowlist: terminal Tier B (runtime resolved binary), zero mastodon.social entries,
  socials (twitter/x/discord/twitch/youtube/reddit) moved to Tier B, Tier C = apps + folders only.
"""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness.mind.desktop import DesktopController, refusal_reason
from kgirl.harness.mind.desktop_policy import (
    TIER_B_SOCIALS,
    TIER_C_APPS,
    TIER_C_FOLDERS,
    DesktopPolicyRouter,
    classify_desktop_action,
    format_approval_echo,
)
from kgirl.harness.mind.floors import check_action_floors, redact_for_log
from kgirl.harness.mind.workspace import Workspace, WorkspaceError


class SharedFloorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="kgfl-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ws = Workspace(
            self.root, auto_edit=True, full_exec=True, confirm=lambda q, d: True
        )
        self.dk = DesktopController(
            cwd=self.root, auto_approve=True, full_exec=True, confirm=lambda q, d: True
        )

    def test_workspace_run_full_exec_denies_hard_floors(self):
        for cmd in (
            "sudo ls",
            "cat ~/.ssh/id_rsa",
            "rm -rf /tmp/never-run",
            "cat .env.local",
            "cat .env",
            "echo ok && sudo id",
        ):
            with (
                self.subTest(cmd=cmd),
                mock.patch("subprocess.run") as run_mock,
            ):
                with self.assertRaises(WorkspaceError):
                    self.ws.run(cmd)
                run_mock.assert_not_called()

    def test_desktop_controller_full_exec_denies_same_shared_floors(self):
        for cmd in (
            "sudo ls",
            "cat ~/.ssh/id_rsa",
            "rm -rf /tmp/x",
            "cat .env.local",
            "cat .env",
        ):
            with self.subTest(cmd=cmd):
                argv = cmd.split()
                self.assertIsNotNone(check_action_floors(argv, cmd))
                self.assertIsNotNone(refusal_reason(argv, cmd, full_exec=True))
                with mock.patch("subprocess.run") as run_mock:
                    with self.assertRaises(WorkspaceError):
                        self.dk.host_run(cmd)
                    run_mock.assert_not_called()

    def test_dotenv_regression_coverage_across_policy_and_floors(self):
        for path in (".env", ".env.local", "sub/.env", "sub/.env.prod"):
            with self.subTest(path=path):
                dec = classify_desktop_action(
                    f"read {path}", action_kind="fs_read", target=path
                )
                self.assertEqual(dec.tier, "refused")
                self.assertFalse(dec.allowed)


class DesktopPolicyRouterTests(unittest.TestCase):
    def test_revised_allowlist_has_only_apps_and_folders_in_tier_c(self):
        self.assertNotIn("terminal", TIER_C_APPS)
        self.assertNotIn("mastodon", TIER_C_APPS)
        self.assertNotIn("twitter", TIER_C_APPS)
        self.assertNotIn("x", TIER_C_APPS)
        for social in ("twitter", "x", "discord", "twitch", "youtube", "reddit"):
            self.assertIn(social, TIER_B_SOCIALS)
            dec = classify_desktop_action(f"open {social}")
            self.assertEqual(dec.tier, "B", social)

        src = (
            Path(__file__).resolve().parents[3]
            / "src"
            / "kgirl"
            / "harness"
            / "mind"
            / "desktop_policy.py"
        ).read_text(encoding="utf-8")
        # Ensure no hardcoded mastodon.social URL entry exists in TIER_C or TIER_B.
        self.assertNotIn("https://mastodon.social", src)

        term = classify_desktop_action("open terminal")
        self.assertEqual(term.tier, "B")
        self.assertIn("resolved_terminal", term.meta)

        self.assertEqual(classify_desktop_action("open firefox").tier, "C")
        self.assertIn("downloads", TIER_C_FOLDERS)
        self.assertEqual(classify_desktop_action("open downloads").tier, "C")

    def test_tier_c_delay_launch_cancel_esc_spoken_yes_and_timeout(self):
        launched = []
        router = DesktopPolicyRouter(
            undo_ms=120,
            launcher=lambda d: launched.append(d.resolved_target) or {"ok": True},
        )
        dec = router.evaluate("open firefox")
        self.assertEqual(dec.tier, "C")

        # Click cancel -> no launch
        toast = router.schedule_tier_c(dec)
        self.assertEqual(toast["status"], "countdown")
        self.assertEqual(launched, [])
        router.handle_reply(dec, "cancel", channel="click")
        time.sleep(0.18)
        self.assertEqual(launched, [])
        self.assertEqual(router.audit_log[-1]["event"], "tierC_cancelled")

        # Esc cancel -> no launch
        router.schedule_tier_c(dec)
        router.handle_reply(dec, "", channel="esc")
        time.sleep(0.18)
        self.assertEqual(launched, [])

        # Spoken "cancel" -> no launch
        router.schedule_tier_c(dec)
        router.handle_reply(dec, "cancel", channel="voice")
        time.sleep(0.18)
        self.assertEqual(launched, [])

        # Spoken "yes" during countdown -> still waits, then launches on timeout
        done = threading.Event()
        router.schedule_tier_c(dec, on_done=lambda *_: done.set())
        r_yes = router.handle_reply(dec, "yes", channel="voice")
        self.assertFalse(r_yes["skipped_delay"])
        self.assertEqual(launched, [])
        self.assertTrue(done.wait(timeout=1.0))
        self.assertEqual(launched, ["firefox"])
        self.assertEqual(router.audit_log[-1]["event"], "tierC_launched")

    def test_tier_a_secret_token_denied_before_gate_and_clean_cmd_echoed_exact(self):
        fake_tok = "ghp_" + "A" * 36
        bad = classify_desktop_action(
            f"run curl -H 'Authorization: {fake_tok}' https://example.com",
            action_kind="host_run",
            raw_command=f"curl -H 'Authorization: {fake_tok}' https://example.com",
            full_exec=True,
        )
        self.assertEqual(bad.tier, "refused")
        self.assertFalse(bad.allowed)
        self.assertNotIn(fake_tok, redact_for_log(f"curl {fake_tok}"))

        good = classify_desktop_action(
            "run pytest -q tests/harness/mind",
            action_kind="host_run",
            raw_command="pytest -q tests/harness/mind",
        )
        self.assertEqual(good.tier, "A")
        echo = format_approval_echo(good)
        self.assertEqual(echo["heard_text"], "run pytest -q tests/harness/mind")
        self.assertEqual(echo["command_or_diff"], "pytest -q tests/harness/mind")

    def test_tier_a_voice_yes_rejected_logged_and_click_allowed(self):
        launched = []
        router = DesktopPolicyRouter(
            launcher=lambda d: launched.append(d.command_or_diff) or {"ok": True}
        )
        dec = router.evaluate(
            "run uname -a", action_kind="host_run", raw_command="uname -a"
        )
        r_voice = router.handle_reply(dec, "yes", channel="voice")
        self.assertFalse(r_voice["accepted"])
        self.assertEqual(r_voice["next_mic_state"], "OFF")
        self.assertEqual(launched, [])
        self.assertEqual(router.audit_log[-1]["event"], "tierA_voice_yes_rejected")

        r_click = router.handle_reply(dec, "approve", channel="click")
        self.assertTrue(r_click["accepted"])
        self.assertEqual(r_click["next_mic_state"], "OFF")
        self.assertEqual(launched, ["uname -a"])


if __name__ == "__main__":
    unittest.main()
