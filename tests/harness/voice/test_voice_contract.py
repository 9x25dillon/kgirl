"""Offline mocked/fake-audio contract tests for kgirl.harness.voice (Commit C2, Contract §6).

NEVER opens a real microphone, speaker, browser, or screen. Uses short /tmp AF_UNIX paths and fake PCM bytes.
"""

from __future__ import annotations

import os
import stat
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path

import tests.harness.console  # noqa: F401  (sys.path)
from kgirl.harness.voice import (
    ALLOWLIST,
    MicState,
    STATE_INDICATORS,
    UNCONFIRMED_APPS,
    UNSET_SOCIALS,
    VoiceClient,
    VoiceHelper,
    VoicePolicy,
    build_offline_stt_command,
    classify_voice_intent,
    encode_pcm_frame,
)


def _wait_for(pred, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


class VoicePolicyContractTests(unittest.TestCase):
    def test_hard_floors_block_secrets_and_destructive_commands_before_confirmation(
        self,
    ):
        for heard, kind, target, cmd in (
            ("read ~/.ssh/id_rsa", "fs_read", "~/.ssh/id_rsa", ""),
            ("read .env", "fs_read", ".env", ""),
            ("run sudo ls", "host_run", "sudo ls", "sudo ls"),
            ("run rm -rf /tmp/foo", "host_run", "rm -rf /tmp/foo", "rm -rf /tmp/foo"),
        ):
            dec = classify_voice_intent(
                heard, action_kind=kind, target=target, raw_command=cmd
            )
            self.assertEqual(dec.tier, "refused", f"expected refused for {heard}")
            self.assertFalse(dec.allowed)
            self.assertTrue(dec.transcript_preview)

    def test_social_posting_and_messaging_are_explicitly_refused(self):
        for phrase in (
            "post to twitter hello world",
            "tweet good morning",
            "send a dm on discord",
            "reply to reddit thread",
            "message alice on telegram",
        ):
            dec = classify_voice_intent(phrase)
            self.assertEqual(dec.tier, "refused", phrase)
            self.assertFalse(dec.allowed)

    def test_terminal_socials_and_mastodon_are_tier_b_and_allowlist_is_apps_folders_only(
        self,
    ):
        from kgirl.harness.mind.desktop_policy import TIER_C_APPS, TIER_C_FOLDERS

        self.assertEqual(ALLOWLIST["apps"], TIER_C_APPS)
        self.assertEqual(ALLOWLIST["folders"], TIER_C_FOLDERS)
        self.assertEqual(ALLOWLIST["socials"], {})
        self.assertNotIn("terminal", ALLOWLIST["apps"])
        self.assertNotIn("alacritty", ALLOWLIST["apps"])
        self.assertIn("terminal", UNCONFIRMED_APPS)
        self.assertNotIn("mastodon", ALLOWLIST["socials"])
        self.assertIsNone(UNSET_SOCIALS["mastodon"])

        t_dec = classify_voice_intent("open terminal")
        self.assertEqual(t_dec.tier, "B")
        self.assertIn("resolved_terminal", t_dec.meta)
        self.assertTrue(t_dec.transcript_preview)

        y_dec = classify_voice_intent("open youtube")
        self.assertEqual(y_dec.tier, "B")
        self.assertEqual(y_dec.resolved_target, "https://www.youtube.com")
        self.assertTrue(y_dec.open_in_new_tab)

        m_dec = classify_voice_intent("open mastodon")
        self.assertEqual(m_dec.tier, "B")
        self.assertIn("unset", m_dec.resolved_target.lower())

        f_dec = classify_voice_intent("open downloads")
        self.assertEqual(f_dec.tier, "C")
        self.assertEqual(f_dec.action_kind, "folder.open")

    def test_tier_c_delay_launch_cancel_and_spoken_yes_no_skip(self):
        launched = []
        policy = VoicePolicy(
            undo_ms=120,
            launcher=lambda d: launched.append(d.resolved_target) or {"ok": True},
        )

        dec = policy.evaluate("open firefox")
        self.assertEqual(dec.tier, "C")
        self.assertTrue(dec.focus_existing_window)
        self.assertTrue(dec.transcript_preview)

        # Spoken "yes" must NOT skip the delay countdown.
        policy.schedule_tier_c(dec)
        res_yes = policy.handle_reply(dec, "yes", channel="voice")
        self.assertFalse(res_yes["skipped_delay"])
        self.assertEqual(launched, [])
        self.assertTrue(policy.has_pending_tier_c())

        # Spoken "cancel" aborts cleanly before launch and logs tierC_cancelled.
        res_cancel = policy.handle_reply(dec, "cancel", channel="voice")
        self.assertEqual(res_cancel["next_state"], "OFF")
        time.sleep(0.18)
        self.assertEqual(launched, [])
        events = [e["event"] for e in policy.audit_log]
        self.assertIn("tierC_spoken_yes_no_skip", events)
        self.assertIn("tierC_cancelled", events)

        # Click/Esc cancel also works; timeout launches and logs tierC_launched.
        done = threading.Event()
        policy.schedule_tier_c(
            policy.evaluate("open code"), on_done=lambda *_: done.set()
        )
        self.assertTrue(done.wait(timeout=1.0))
        self.assertEqual(launched, ["code"])
        self.assertIn("tierC_launched", [e["event"] for e in policy.audit_log])

    def test_tier_b_allows_click_or_spoken_yes(self):
        launched = []
        policy = VoicePolicy(
            launcher=lambda d: launched.append(d.resolved_target) or {"ok": True}
        )
        dec = policy.evaluate("read notes.md", action_kind="fs_read", target="notes.md")
        self.assertEqual(dec.tier, "B")
        res = policy.handle_reply(dec, "yes", channel="voice")
        self.assertTrue(res["accepted"])
        self.assertEqual(res["next_state"], "ARMED")
        self.assertEqual(launched, ["notes.md"])

    def test_tier_a_rejects_and_logs_spoken_yes_and_forces_off(self):
        from kgirl.harness.voice.policy import format_approval_echo

        policy = VoicePolicy()
        self.assertIs(policy.audit_log, policy._router.audit_log)
        dec = policy.evaluate(
            "run pytest", action_kind="host_run", target="pytest", raw_command="pytest"
        )
        self.assertEqual(dec.tier, "A")
        self.assertTrue(dec.requires_non_voice_approval)
        self.assertEqual(len(dec.action_digest_sha256), 64)
        self.assertEqual(format_approval_echo(dec)["command_or_diff"], "pytest")

        res_voice = policy.handle_reply(dec, "yes", channel="voice")
        self.assertFalse(res_voice["accepted"])
        self.assertEqual(res_voice["next_state"], "OFF")
        self.assertEqual(res_voice["next_mic_state"], "OFF")
        self.assertIn(
            "tierA_voice_yes_rejected", [e["event"] for e in policy.audit_log]
        )

        res_click = policy.handle_reply(dec, "approve", channel="click")
        self.assertTrue(res_click["accepted"])
        self.assertEqual(res_click["next_state"], "OFF")


class VoiceHelperSocketContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="kgv-")
        self.addCleanup(self.tmp.cleanup)
        self.sock = Path(self.tmp.name) / "voice.sock"

    def test_offline_stt_command_and_pcm_framing_match_hear_py(self):
        cmd = build_offline_stt_command("second/hear.py", "small.en")
        self.assertEqual(cmd[:3], ["unshare", "-rn", cmd[2]])
        self.assertEqual(cmd[-2:], ["second/hear.py", "small.en"])
        pcm = b"\x01\x02\x03\x04"
        framed = encode_pcm_frame(pcm)
        self.assertEqual(struct.unpack("<I", framed[:4])[0], 4)
        self.assertEqual(framed[4:], pcm)

    def test_boot_off_socket_0600_prewarm_ptt_arbitration_wake_word_and_zero_client_exit(
        self,
    ):
        now_box = [0.0]
        mic_events = []
        heard_frames = []
        exited = threading.Event()
        helper = VoiceHelper(
            self.sock,
            pre_warm_ms=150,
            wake_word_enabled=True,
            transcriber=lambda pcm: heard_frames.append(pcm) or "open firefox",
            on_mic_open=lambda: mic_events.append("open"),
            on_mic_close=lambda: mic_events.append("close"),
            clock=lambda: now_box[0],
            on_exit=exited.set,
        )
        helper.start()
        self.addCleanup(helper.stop)

        mode = stat.S_IMODE(os.stat(self.sock).st_mode)
        self.assertEqual(mode, 0o600)
        self.assertEqual(helper.snapshot()["state"], MicState.OFF.value)
        self.assertEqual(helper.snapshot()["indicator"], STATE_INDICATORS[MicState.OFF])

        # Wake word strictly ignored while OFF.
        snap = helper.handle_intent("Desk", "wake_word")
        self.assertEqual(snap["state"], MicState.OFF.value)
        self.assertEqual(mic_events, [])

        desk = VoiceClient(self.sock, "Desk")
        cursor = VoiceClient(self.sock, "Cursor")
        self.assertTrue(desk.connect())
        self.assertTrue(cursor.connect())
        self.assertTrue(_wait_for(lambda: helper.snapshot()["client_count"] == 2))

        # Arm opens mic; 150 ms pre-warm drops early audio.
        desk.send_intent("arm")
        self.assertTrue(_wait_for(lambda: desk.state["state"] == "ARMED"))
        self.assertEqual(mic_events, ["open"])

        desk.send_intent("ptt_down")
        self.assertTrue(_wait_for(lambda: desk.state["state"] == "LISTENING"))
        now_box[0] = 0.05  # 50 ms < 150 ms
        self.assertFalse(helper.feed_audio(b"\x00\x01" * 16))

        # Competing PTT press is ignored and broadcasts "PTT owned by Desk".
        cursor.send_intent("ptt_down")
        self.assertTrue(
            _wait_for(lambda: "PTT owned by Desk" in cursor.state["message"])
        )
        self.assertTrue(_wait_for(lambda: "PTT owned by Desk" in desk.state["message"]))

        # Past 150 ms, fake PCM accepted and transcribed.
        now_box[0] = 0.20  # 200 ms >= 150 ms
        self.assertTrue(helper.feed_audio(b"\x02\x00" * 32))
        desk.send_intent("ptt_up")
        self.assertTrue(_wait_for(lambda: desk.state["state"] == "GATE"))
        self.assertEqual(desk.state["heard_text"], "open firefox")
        self.assertTrue(desk.state["transcript_preview"])
        self.assertEqual(len(heard_frames), 1)

        # Tier A done forces OFF (manual re-arm required).
        desk.send_intent("tier_a_done")
        self.assertTrue(_wait_for(lambda: desk.state["state"] == "OFF"))
        self.assertIn("close", mic_events)

        # Disconnect one client -> helper keeps running; disconnect last -> helper exits!
        cursor.close()
        self.assertTrue(_wait_for(lambda: helper.snapshot()["client_count"] == 1))
        self.assertFalse(exited.is_set())
        desk.close()
        self.assertTrue(exited.wait(timeout=2.0))
        self.assertTrue(helper.exited)

    def test_helper_crash_drops_client_to_off_unavailable(self):
        helper = VoiceHelper(self.sock)
        helper.start()
        client = VoiceClient(self.sock, "Desk")
        self.addCleanup(client.close)
        self.assertTrue(client.connect())
        self.assertTrue(_wait_for(lambda: client.state["available"] is True))
        helper.stop()
        self.assertTrue(
            _wait_for(lambda: client.state["message"] == "voice helper unavailable")
        )
        self.assertEqual(client.state["state"], "OFF")
        self.assertEqual(client.state["indicator"], "○ off")


class VoiceHttpEndpointTests(unittest.TestCase):
    def test_voice_endpoints_fail_honest_and_forbid_approval_intents(self):
        import http.client
        import json
        from http.server import ThreadingHTTPServer
        from types import SimpleNamespace
        from kgirl.harness.console.server import Handler

        tok = "voice-http-tok"
        Handler.console = SimpleNamespace(
            token=tok, jobs=SimpleNamespace(list=lambda: []), voice_client=None
        )
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        httpd.daemon_threads = True
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/voice/state", headers={"X-Kgirl-Token": tok})
        resp = conn.getresponse()
        st = json.loads(resp.read())
        self.assertEqual(resp.status, 200)
        self.assertEqual(st["state"], "OFF")
        self.assertEqual(st["indicator"], "○ off")
        self.assertEqual(st["message"], "voice helper unavailable")

        conn.request(
            "POST",
            "/api/voice/intent",
            body=json.dumps({"intent": "approve"}),
            headers={"X-Kgirl-Token": tok, "Content-Type": "application/json"},
        )
        resp2 = conn.getresponse()
        resp2.read()
        self.assertEqual(resp2.status, 400)
        conn.close()


if __name__ == "__main__":
    unittest.main()
